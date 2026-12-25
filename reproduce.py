"""Recompute the three MNIST-MIPL r3 points in ICME Figure 3."""
import argparse
import csv
from itertools import accumulate
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from digest import sha256_array
from encoder import seed_everything
from wca import GraphSetting, graph_predict, tensors


DATA = Path(__file__).resolve().parent / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--fold", type=int, choices=range(1, 11))
    parser.add_argument("--out", type=Path, default=Path("runs/mnist-r3"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    plan = json.loads((DATA / "mnist_r3_protocol.json").read_text(encoding="utf-8"))
    seed_everything(plan["seed"])
    with np.load(DATA / "mnist_r3_features.npz", allow_pickle=False) as arrays:
        features, sizes, candidates = arrays["X"], arrays["sizes"], arrays["candidates"]
    if sha256_array(features) != plan["features_sha256"]:
        raise ValueError("Unexpected feature representation")
    if (len(sizes) != plan["bag_count"] or not np.all(sizes > 0) or sizes.sum() != len(features)
            or candidates.shape != (plan["bag_count"], plan["classes"])):
        raise ValueError("Unexpected bags or candidate dimensions")
    bags = np.split(features, list(accumulate(sizes[:-1])))
    configs = [GraphSetting(*param) for param in plan["parameters"]]
    folds = [row for row in plan["folds"] if args.fold is None or row["fold"] == args.fold]
    args.out.mkdir(parents=True, exist_ok=False)
    for row in folds:
        i = row["fold"]
        test = np.array(row["test_ids"], dtype=np.int64)
        train = np.setdiff1d(np.arange(len(bags), dtype=np.int64), test)
        for field, a in (("test", test), ("train", train), ("candidate", candidates[train].astype(bool))):
            if sha256_array(a) != row[field + "_sha256"]:
                raise ValueError(f"Fold {i} {field} differs from the paper")
        x, mask, query, query_mask = tensors(bags, train, test, plan["normalize"], args.device)
        observed = torch.as_tensor(candidates[train], dtype=torch.float32, device=args.device)
        predicted = graph_predict(x, mask, query, query_mask, observed, configs)
        results = {name: pred.cpu().numpy() for name, pred in predicted.items()}
        np.savez_compressed(args.out / f"fold{i:02}.npz", test=test, **results)
        print(f"Fold {i}: predictions saved", flush=True)

    # The learner never opens the separate scoring labels.
    labels = np.load(DATA / "mnist_r3_evaluation_labels.npy", allow_pickle=False)
    results = []
    for row in folds:
        i = row["fold"]
        with np.load(args.out / f"fold{i:02}.npz", allow_pickle=False) as archive:
            truth = labels[archive["test"]]
            for config in configs:
                count = int(np.count_nonzero(archive[config.name] == truth))
                reference = plan["reference_correct"][config.name][i-1]
                results.append(dict(fold=i, config=config.name, correct=count, n=len(truth),
                                    reference=reference, match=count == reference))
    with (args.out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    mismatches = [r for r in results if not r["match"]]
    if mismatches:
        raise ValueError(f"{len(mismatches)} results differed from the paper: {mismatches}")
    for c in configs:
        values = [100 * r["correct"] / r["n"] for r in results if r["config"] == c.name]
        print(f"{c.name}: {statistics.mean(values):.2f}% ({len(values)} matched splits)")


if __name__ == "__main__":
    main()
