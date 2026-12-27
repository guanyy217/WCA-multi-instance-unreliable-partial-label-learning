"""Width-adjusted candidate agreement with four-fold model selection.

The learner receives the training bags, observed candidate sets, and query
features. It never receives true bag labels. Candidate order determines ties.
"""
from dataclasses import dataclass
import itertools

import numpy as np
import torch

import crc_kernel as graph
from encoder import fit as fit_encoder
from frozen_user_io import pad_bags, preprocess_data
from selection import pick


@dataclass(frozen=True)
class GraphSetting:
    k: int
    temperature: float
    depth: int

    @property
    def name(self):
        return f"graph_k{self.k}_T{self.temperature:g}_D{self.depth}"


@dataclass(frozen=True)
class EncoderSetting:
    learning_rate: float = 0.001
    epochs: int = 80
    include_rate: bool = False

    @property
    def name(self):
        if not self.include_rate and self.learning_rate == 0.001 and self.epochs == 80:
            return "encoder_T1_E80"
        return f"encoder_T1_E{self.epochs}_LR{self.learning_rate:g}"


def paper_grid(dataset_family=None, extended_encoder_rates=False):
    """Return the main 380-setting grid or the earlier family-specific grid.

    Call paper_grid() for the main tables. An explicit family name preserves
    the old 13-setting interface and the optional 15-setting extension.
    """
    if dataset_family is None:
        if extended_encoder_rates:
            raise ValueError("The rate extension applies only to the earlier family grids")
        widths = (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)
        temperatures = (0.25, 0.5, 1.0, 2.0, 3.0)
        learning_rates = (0.001, 0.0003, 0.00055, 0.0017, 0.003)
        graphs = [GraphSetting(k, t, d) for k, t, d in
                  itertools.product(widths, temperatures, range(1, 7))]
        encoders = [EncoderSetting(lr, epoch, include_rate=True)
                    for lr in learning_rates for epoch in (20, 40, 60, 80)]
        return graphs + encoders

    axes = {
        "MNIST": ((4, 12), (0.25, 0.5), (2, 4, 6)),
        "FMNIST": ((12, 16), (1.0, 3.0), (2, 4, 6)),
        "Birdsong": ((6, 8, 12), (1.0,), (1, 2, 4, 6)),
        "SIVAL": ((2, 3, 4, 5, 6, 8), (1.0,), (1, 2)),
        "CRC": ((16, 32, 64), (1.0,), (1, 2, 4, 6)),
    }
    graph_configs = [GraphSetting(*args) for args in itertools.product(*axes[dataset_family])]
    rates = (0.001, 0.0003, 0.003) if extended_encoder_rates else (0.001,)
    return [*graph_configs, *(EncoderSetting(lr) for lr in rates)]


def tensors(bags, train, query, normalize, device):
    views = preprocess_data(bags, train, normalize=normalize)
    x, mask = pad_bags([views[i] for i in train])
    q, qm = pad_bags([views[i] for i in query])
    return tuple(z.to(device) for z in (x, mask, q, qm))


@torch.no_grad()
def graph_predict(x, mask, query, query_mask, candidates, settings):
    """Fit propagation on the reference bags and predict without query labels."""
    if not settings:
        return {}
    widths = sorted({c.k for c in settings})
    ranked_reference = graph.rank_bank(x, mask, x, mask, widths, True)
    ranked_query = graph.rank_bank(x, mask, query, query_mask, widths, False)
    predictions = {}
    for k in widths:
        reference_weights = graph.weights(ranked_reference.pop(k), mask, len(x), k, True)
        query_weights = graph.weights(ranked_query.pop(k), query_mask, len(x), k, False)
        temperatures = sorted({c.temperature for c in settings if c.k == k})
        for t in temperatures:
            by_depth = {c.depth: c.name for c in settings if (c.k, c.temperature) == (k, t)}
            path = graph.multi(reference_weights, query_weights, mask, query_mask,
                               candidates[None], t, max(by_depth))
            for d, scores in enumerate(path, 1):
                if d in by_depth:
                    if not bool(torch.isfinite(scores).all()):
                        raise ValueError(f"Nonfinite graph scores in {by_depth[d]}")
                    predictions[by_depth[d]] = scores[0].argmax(dim=1)
        del reference_weights, query_weights
    return predictions


def predict_configs(xs, candidates, fit_ids, settings):
    """Evaluate all depths on one path and all epochs on one run per rate."""
    graphs = [p for p in settings if isinstance(p, GraphSetting)]
    predictions = graph_predict(*xs, candidates, graphs)
    by_rate = {}
    for setting in settings:
        if isinstance(setting, EncoderSetting):
            by_rate.setdefault(setting.learning_rate, []).append(setting)
    for lr, group in by_rate.items():
        epochs = tuple(sorted({item.epochs for item in group}))
        logits, _ = fit_encoder(*xs, candidates, fit_ids, 1.0, epochs, base_lr=lr)
        for setting in group:
            predictions[setting.name] = logits[setting.epochs].argmax(dim=1)
    return torch.stack([predictions[c.name] for c in settings])


def validation_folds(n):
    if n < 4:
        raise ValueError("Four-fold selection requires at least four training bags")
    return np.array_split(np.random.default_rng(0).permutation(n), 4)


def _inputs(candidates, settings):
    marks = np.asarray(candidates)
    if marks.ndim != 2 or not marks.shape[1]:
        raise ValueError("Expected a training bag by class candidate matrix")
    if not np.isin(marks, [0, 1]).all() or (marks.sum(1) < 1).any():
        raise ValueError("Each training bag needs a nonempty binary candidate set")
    names = [item.name for item in settings]
    if not names or len(set(names)) != len(names):
        raise ValueError("Candidate configurations must be distinct")
    return marks, names


def select_oof(predictions, candidates, settings):
    """Select A, B, C and D using predictions in original training-bag order.

    Row j in predictions corresponds to settings[j]. Predictions must be
    zero-based class indices obtained from validation_folds, never in-sample
    predictions. Only the observed training candidate sets are used here.
    """
    marks, names = _inputs(candidates, settings)
    n, classes = marks.shape
    pred = np.asarray(predictions)
    if pred.shape != (len(names), n) or pred.dtype.kind not in "ui":
        raise ValueError("Expected one integer prediction per configuration and bag")
    if pred.min() < 0 or pred.max() >= classes:
        raise ValueError("Predicted class out of range")

    hits = marks[np.arange(n), pred].astype(np.float64)
    centered = np.zeros_like(hits)
    for block in validation_folds(n):
        widths = marks[block].sum(axis=1)
        for width in np.unique(widths):
            rows = block[widths == width]
            size = len(rows)
            if size < 2:
                continue
            # Within a fold, subtract the mean of other bags of this width.
            # Match the original order of floating-point operations.
            mass = marks[rows].astype(np.float64).mean(axis=0)
            centered[:, rows] = (hits[:, rows] - mass[pred[:, rows]]) * (size / (size - 1))

    results = {}
    for score, direct, preferred in ((hits, "coverage", "path"),
                                     (centered, "centered", "full")):
        winner, leader, total, band = pick(score, names)
        for rule, index in ((direct, leader), (preferred, winner)):
            results[rule] = {
                "selected": names[index],
                "leader": names[leader],
                "training_mean_utility": (total / n).tolist(),
                "inside_paired_band": band.tolist(),
            }
    return {rule: results[rule] for rule in ("coverage", "centered", "path", "full")}


def _fit_rules(bags, candidates, query_bags, settings, normalize, device,
               train_ids, rules, expected_selection=None):
    settings = list(settings)
    marks, names = _inputs(candidates, settings)
    n = len(bags)
    if len(marks) != n or not len(query_bags):
        raise ValueError("Expected one candidate row per training bag and nonempty queries")
    ids = np.arange(n) if train_ids is None else np.asarray(train_ids)
    if ids.shape != (n,) or len(np.unique(ids)) != n:
        raise ValueError("Invalid training identifiers")
    folds = validation_folds(n)
    smallest_bank = n - max(map(len, folds)) - 1
    if any(4 * item.k >= smallest_bank for item in settings if isinstance(item, GraphSetting)):
        raise ValueError("Training fold is too small for the requested 4k neighborhood")
    obs = torch.as_tensor(marks, dtype=torch.float32, device=device)
    oof = np.empty((len(names), n), dtype=np.int64)
    for heldout in folds:
        train = np.setdiff1d(np.arange(n), heldout)
        xs = tensors(list(bags), train, heldout, normalize, device)
        pred = predict_configs(xs, obs[train], ids[train], settings)
        oof[:, heldout] = pred.cpu().numpy()
        del xs, pred
    choices = select_oof(oof, marks, settings)
    if expected_selection is not None:
        result = choices["full"]
        if (result["selected"], result["leader"]) != tuple(expected_selection):
            raise ValueError(f"Validation selection disagrees with archive: {result['selected']}, {result['leader']}")

    # Fit each selected setting once. A paired comparison must reuse the same fit.
    chosen = {choices[rule]["selected"] for rule in rules}
    refit = [item for item in settings if item.name in chosen]
    x = [*bags, *query_bags]
    xs = tensors(x, np.arange(n), np.arange(n, len(x)), normalize, device)
    pred = predict_configs(xs, obs, ids, refit).cpu().numpy()
    by_name = dict(zip((item.name for item in refit), pred))
    return {rule: (by_name[choices[rule]["selected"]].copy(), choices[rule]) for rule in rules}


def fit_predict_all(bags, candidates, query_bags, settings=None, *,
                    normalize, device="cuda", train_ids=None):
    """Run all four selection rules on one shared set of four-fold predictions.

    Return a mapping from coverage, centered, path and full to (prediction, details).
    When settings are omitted the current paper's 380 configurations are used.
    """
    if settings is None:
        settings = paper_grid()
    return _fit_rules(bags, candidates, query_bags, settings, normalize, device,
                      train_ids, ("coverage", "centered", "path", "full"))


def fit_predict(bags, candidates, query_bags, settings, *, normalize, device="cuda",
                train_ids=None, expected_selection=None):
    """Return predictions and diagnostics for rule D on the supplied settings.

    expected_selection only checks the selected and leading configuration names.
    """
    return _fit_rules(bags, candidates, query_bags, settings, normalize, device,
                      train_ids, ("full",), expected_selection)["full"]
