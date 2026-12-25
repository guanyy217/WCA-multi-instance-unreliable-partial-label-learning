"""Reproduce the three CRC-SIFT sensitivity points from the ICME manuscript."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

import crc_kernel as model
from digest import sha256_array
import frozen_user_io as data_io
from prepare_data import read_prepared_hashes

BASE = Path(__file__).parent
DATA = BASE / "data"


def verify(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Input file mismatch: {path.name}")


@torch.no_grad()
def run(bags, plan, fold, output):
    train, test = data_io.load_fold_indices(str(DATA / f"{fold:02}_index.mat"), len(bags))
    candidates = data_io.load_candidate_labels(str(DATA / f"{fold:02}_00.mat"), train)
    meta = plan["folds"][str(fold)]
    for k, a in (("train", train), ("test", test), ("mask", candidates.astype(bool))):
        if sha256_array(a) != meta[k]:
            raise ValueError(f"Fold {fold} {k} changed")
    views = data_io.preprocess_data(bags, train, normalize=True)
    if sha256_array(torch.cat(views, 0).numpy()) != meta["features"]:
        raise ValueError("Standardized features differ from the archive")
    x, mask = data_io.pad_bags([views[i] for i in train])
    query, query_mask = data_io.pad_bags([views[i] for i in test])
    x, mask, query, query_mask = (z.cuda() for z in (x, mask, query, query_mask))
    observed = torch.tensor(candidates[None], device=x.device, dtype=torch.float32)
    widths = sorted({k for k, _, _ in plan["params"]})
    train_rank = model.rank_bank(x, mask, x, mask, widths, True)
    query_rank = model.rank_bank(x, mask, query, query_mask, widths, False)
    predictions = {}
    for k in widths:
        w = model.weights(train_rank[k], mask, len(x), k, True)
        v = model.weights(query_rank[k], query_mask, len(x), k, False)
        for width, temperature, depth in plan["params"]:
            if width != k:
                continue
            torch.manual_seed(0)
            for scores in model.multi(w, v, mask, query_mask, observed, temperature, depth):
                if not torch.isfinite(scores).all():
                    raise ValueError(f"Nonfinite prediction in fold {fold}")
            key = f"graph_k{k}_T{temperature:g}_D{depth}"
            predictions[key] = scores[0].argmax(dim=1).cpu().numpy()
        del w, v
    np.savez_compressed(output / f"fold{fold:02}.npz", test=test, **predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/crc-sift"))
    parser.add_argument("--fold", type=int, choices=range(1, 11))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    plan = json.loads((DATA / "inputs.json").read_text(encoding="utf8"))
    data_hashes = read_prepared_hashes(DATA, plan)
    for name, digest in plan["code_sha256"].items():
        verify(BASE / name, digest)
    for name, digest in data_hashes.items():
        if name == "evaluation_labels.mat":
            continue
        verify(DATA / name, digest)
    source = DATA / "CRC-SIFT.mat"
    bags = model.load_mipl_data(str(source))
    folds = range(1, 11) if args.fold is None else (args.fold,)
    for fold in folds:
        run(bags, plan, fold, args.out)
    label_file = DATA / "evaluation_labels.mat"
    verify(label_file, data_hashes[label_file.name])
    truth = loadmat(label_file, variable_names=["y"])["y"].ravel()
    with (DATA / "expected.csv").open(encoding="utf-8-sig", newline="") as stream:
        reference = list(csv.DictReader(stream))
    for row in reference:
        for fold in folds:
            with np.load(args.out / f"fold{fold:02}.npz", allow_pickle=False) as result:
                correct = int(np.count_nonzero(truth[result["test"]] == result[row["config"]]))
                if correct != int(row[f"fold{fold}"]):
                    raise ValueError(f"Fold {fold}, {row['config']}, got {correct} correct")
        if args.fold is None:
            print(row["config"], f"{float(row['mean_pct']):.2f}%", "PASS")


if __name__ == "__main__":
    main()
