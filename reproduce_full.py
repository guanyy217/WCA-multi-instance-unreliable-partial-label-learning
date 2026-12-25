"""Train, select and refit WCA on the archived CRC-SIFT zero-omission split."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from scipy.io import loadmat
import torch

from crc_kernel import load_mipl_data
from digest import sha256_array
from encoder import seed_everything
from frozen_user_io import load_candidate_labels, load_fold_indices
from prepare_data import read_prepared_hashes
from wca import fit_predict, paper_grid

DATA = Path(__file__).parent / "data"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_file(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{path.name} differs from archived data")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("runs/crc-sift-full"))
    ap.add_argument("--fold", type=int, choices=range(1, 11))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    seed_everything(0)
    plan = json.loads((DATA / "inputs.json").read_text(encoding="utf8"))
    data_hashes = read_prepared_hashes(DATA, plan)
    p = DATA / "CRC-SIFT.mat"
    check_file(p, data_hashes[p.name])
    bags = load_mipl_data(str(p))
    settings = paper_grid("CRC")
    rows = json.loads((DATA / "selection_reference.json").read_text(encoding="utf8"))
    require([r["fold"] for r in rows] == list(range(1, 11)), "Expected all ten archived outer splits")
    rows = [r for r in rows if a.fold is None or r["fold"] == a.fold]
    for row in rows:
        f = row["fold"]
        require(len(settings) == row["n_candidates"], f"Grid mismatch on fold {f}")
        index = DATA / f"{f:02}_index.mat"
        candidate = DATA / f"{f:02}_00.mat"
        for path in (index, candidate):
            check_file(path, data_hashes[path.name])
        train, test = load_fold_indices(str(index), len(bags))
        labels = load_candidate_labels(str(candidate), train)
        spec = plan["folds"][str(f)]
        require((sha256_array(train), sha256_array(test), sha256_array(labels.astype(bool)))
                == (spec["train"], spec["test"], spec["mask"]), f"Input mismatch on fold {f}")
        pred, chosen = fit_predict([bags[i] for i in train], labels, [bags[i] for i in test],
                                   settings, normalize=True, train_ids=train,
                                   expected_selection=(row["selected"], row["leader"]))
        np.savez_compressed(a.out / f"fold{f:02}.npz", ids=test, prediction=pred)
        (a.out / f"fold{f:02}.json").write_text(json.dumps(chosen,indent=2)+"\n",encoding="utf8")
        print(f"Fold {f} frozen with {chosen['selected']}", flush=True)

    # The evaluator first opens the held-out truth after all predictions are on disk.
    y_file = DATA / "evaluation_labels.mat"
    check_file(y_file, data_hashes[y_file.name])
    y = loadmat(y_file, variable_names=["y"])["y"].ravel()
    outputs = []
    for row in rows:
        f = row["fold"]
        with np.load(a.out / f"fold{f:02}.npz", allow_pickle=False) as arc:
            count = int(np.count_nonzero(y[arc["ids"]] == arc["prediction"]))
        require(count == row["correct"], f"Fold {f} test count {count} != {row['correct']}")
        outputs.append(dict(fold=f, selected=row["selected"], correct=count, n=row["n"]))
    with (a.out / "counts.csv").open("w", encoding="utf8", newline="") as fh:
        csv_writer = csv.DictWriter(fh,fieldnames=list(outputs[0]))
        csv_writer.writeheader()
        csv_writer.writerows(outputs)
    print(f"PASS. {len(outputs)} folds, selections and counts matched. "
          f"Mean accuracy {100*np.mean([r['correct']/r['n'] for r in outputs]):.2f}%.")


if __name__ == "__main__":
    main()
