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

    @property
    def name(self):
        if self.learning_rate == 0.001:
            return "encoder_T1_E80"
        return f"encoder_T1_E80_LR{self.learning_rate:g}"


def paper_grid(dataset_family, extended_encoder_rates=False):
    """Ordered candidate settings in the manuscript's training-only study."""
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
    predictions = graph_predict(*xs, candidates, [p for p in settings if isinstance(p, GraphSetting)])
    for c in settings:
        if isinstance(c, EncoderSetting):
            predictions[c.name] = fit_encoder(
                *xs, candidates, fit_ids, 1.0, (80,), base_lr=c.learning_rate
            )[0][80].argmax(dim=1)
    return torch.stack([predictions[c.name] for c in settings])


def fit_predict(bags, candidates, query_bags, settings, *, normalize, device="cuda",
                train_ids=None, expected_selection=None):
    """Run the manuscript's four-fold procedure and refit the selected setting.

    expected_selection optionally checks the archived winning and leader names.
    It does not influence the choice. Returned predictions index zero-based classes.
    """
    X = [*bags, *query_bags]
    n = len(bags)
    candidates = np.asarray(candidates, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[0] != n or not len(query_bags):
        raise ValueError("Expected one candidate row per training bag and nonempty queries")
    if not np.isin(candidates, [0, 1]).all() or (candidates.sum(1) < 1).any():
        raise ValueError("Each training bag must have a nonempty binary candidate set")
    names = [p.name for p in settings]
    if not names or len(set(names)) != len(names):
        raise ValueError("Candidate configurations must be distinct")
    ids = np.arange(n) if train_ids is None else np.asarray(train_ids)
    if ids.shape != (n,) or len(np.unique(ids)) != n:
        raise ValueError("Invalid training identifiers")
    obs = torch.as_tensor(candidates, dtype=torch.float32, device=device)
    inner_blocks = np.array_split(np.random.default_rng(0).permutation(n), 4)
    utility = np.empty((len(settings), n), dtype=np.float64)
    for heldout in inner_blocks:
        train = np.setdiff1d(np.arange(n), heldout)
        xs = tensors(list(bags), train, heldout, normalize, device)
        pred = predict_configs(xs, obs[train], ids[train], settings)
        utility[:, heldout] = graph.agreements(pred[None], obs[heldout][None])[0].cpu().numpy()
        del xs, pred
    if not np.isfinite(utility).all():
        raise ValueError("Nonfinite validation utility")
    chosen, leader, total, band = pick(utility, names)
    result = dict(selected=names[chosen], leader=names[leader],
                  training_mean_utility=(total / n).tolist(), inside_paired_band=band.tolist())
    if expected_selection is not None and (result["selected"], result["leader"]) != tuple(expected_selection):
        raise ValueError(f"Validation selection disagrees with archive: {result['selected']}, {result['leader']}")
    xs = tensors(X, np.arange(n), np.arange(n, len(X)), normalize, device)
    pred = predict_configs(xs, obs, ids, [settings[chosen]])[0]
    return pred.cpu().numpy(), result
