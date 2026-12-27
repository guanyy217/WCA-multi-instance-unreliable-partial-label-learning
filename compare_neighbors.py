"""Separate device effects in graph ranking and propagation for the r3 example.

Run this diagnostic after prepare_data.py. Only training candidates are
used. The script never opens the evaluation-label file or selects a model.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import crc_kernel as graph
from digest import sha256_array
from encoder import seed_everything
from wca import GraphSetting, tensors


DATA = Path(__file__).resolve().parent / "data"
DEVICES = ("cpu", "cuda")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ranks(inputs, widths):
    x, mask, query, qm = inputs
    return (graph.rank_bank(x, mask, x, mask, widths, True),
            graph.rank_bank(x, mask, query, qm, widths, False))


def propagate(inputs, candidates, neighbors, settings):
    x, mask, query, qm = inputs
    train_bank, query_bank = neighbors
    predicted = {}
    for cfg in settings:
        w = graph.weights(train_bank[cfg.k].to(x.device), mask, len(x), cfg.k, True)
        v = graph.weights(query_bank[cfg.k].to(x.device), qm, len(x), cfg.k, False)
        path = graph.multi(w, v, mask, qm, candidates[None], cfg.temperature, cfg.depth)
        for depth, score in enumerate(path, 1):
            if depth == cfg.depth:
                require(bool(torch.isfinite(score).all()), "Non-finite graph output")
                predicted[cfg.name] = score[0].argmax(1).cpu().numpy()
        del w, v
    require(len(predicted) == len(settings), "Missing predictions")
    return predicted


@torch.no_grad()
def compare(bags, observed, fold, settings, normalize):
    test = np.asarray(fold["test_ids"], dtype=np.int64)
    train = np.setdiff1d(np.arange(len(bags), dtype=np.int64), test)
    for name, value in (("test", test), ("train", train),
                        ("candidate", observed[train].astype(bool))):
        require(sha256_array(value) == fold[name + "_sha256"], f"Unexpected {name}")
    inputs, banks, marks = {}, {}, {}
    widths = sorted({cfg.k for cfg in settings})
    for dev in DEVICES:
        inputs[dev] = tensors(bags, train, test, normalize, dev)
        marks[dev] = torch.as_tensor(observed[train], dtype=torch.float32, device=dev)
        banks[dev] = ranks(inputs[dev], widths)

    values = {(a, b): propagate(inputs[b], marks[b], banks[a], settings)
              for a in DEVICES for b in DEVICES}

    def changes(first, second):
        return sum(int(np.count_nonzero(values[first][cfg.name] != values[second][cfg.name]))
                   for cfg in settings)

    cc, cg = ("cpu", "cpu"), ("cpu", "cuda")
    gc, gg = ("cuda", "cpu"), ("cuda", "cuda")
    return Counter(comparisons=len(settings)*len(test),
                   native_device=changes(cc, gg),
                   fixed_cpu_neighbors=changes(cc, cg),
                   fixed_cuda_neighbors=changes(gc, gg),
                   fixed_cpu_propagation=changes(cc, gc),
                   fixed_cuda_propagation=changes(cg, gg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 11))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This comparison needs both a CPU and CUDA. Use check_overlap.py for a CPU-only count check.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    plan = json.loads((DATA / "mnist_r3_protocol.json").read_bytes())
    seed_everything(plan["seed"])
    with np.load(DATA / "mnist_r3_features.npz", allow_pickle=False) as bundle:
        features, sizes, observed = bundle["X"], bundle["sizes"], bundle["candidates"]
    require(len(sizes) == plan["bag_count"] and sizes.sum() == len(features) and
            sizes.min() > 0 and sha256_array(features) == plan["features_sha256"],
            "Unexpected bag sizes or features")
    bags = np.split(features, np.cumsum(sizes)[:-1])
    settings = [GraphSetting(*param) for param in plan["parameters"]]
    total = Counter()
    for row in plan["folds"]:
        if args.fold is None or row["fold"] == args.fold:
            result = compare(bags, observed, row, settings, plan["normalize"])
            total.update(result)
            print("Split", row["fold"], dict(result), flush=True)
    print("Prediction comparisons:", total["comparisons"])
    for k in ("native_device", "fixed_cpu_neighbors", "fixed_cuda_neighbors",
              "fixed_cpu_propagation", "fixed_cuda_propagation"):
        print(k, total[k])


if __name__ == "__main__":
    main()
