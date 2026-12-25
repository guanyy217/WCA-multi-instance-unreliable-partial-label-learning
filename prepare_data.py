"""Prepare the original WCA CRC-SIFT folds from the author-provided ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat, savemat

from digest import sha256_array


DATA = Path(__file__).resolve().parent / "data"
SOURCE_MEMBER = "CRC-MIPL-SIFT/CRC-MIPL-SIFT.mat"
AUTHOR_URL = "https://palm.seu.edu.cn/zhangml/files/CRC-MIPL-SIFT.zip"
RECEIPT = "prepared_sha256.json"


def read_prepared_hashes(data, plan):
    path = data / RECEIPT
    if not path.is_file():
        raise FileNotFoundError("Download the author's CRC-MIPL-SIFT ZIP and run prepare_data.py first.")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    names = {"CRC-SIFT.mat", "evaluation_labels.mat"}
    names.update(f"{fold:02d}_{suffix}.mat" for fold in range(1, 11) for suffix in ("00", "index"))
    if receipt["source_data_sha256"] != plan["source_data_sha256"] or set(receipt["hashes"]) != names:
        raise ValueError("Prepared input receipt does not match the frozen protocol")
    return receipt["hashes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"Downloaded ZIP from {AUTHOR_URL}")
    args = parser.parse_args()
    plan = json.loads((DATA / "inputs.json").read_text(encoding="utf-8"))
    splits = json.loads((DATA / "test_splits.json").read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        payload = archive.read(SOURCE_MEMBER)
    source_hash = hashlib.sha256(payload).hexdigest()
    if source_hash != plan["source_data_sha256"]:
        raise ValueError("The author's MAT file does not match the paper's dataset SHA-256")
    original = loadmat(io.BytesIO(payload), variable_names=["data"])["data"]
    if original.shape != (7000, 3):
        raise ValueError("Unexpected CRC-SIFT source layout")
    bag_ids = np.arange(len(original), dtype=np.int64)
    candidates = np.zeros((len(original), 7), dtype=np.uint8)
    for i, bag_candidates in enumerate(original[:, 1]):
        labels = np.asarray(bag_candidates, dtype=np.int64).reshape(-1) - 1
        candidates[i, labels] = 1
    truth = np.array([int(np.asarray(label).item()) - 1 for label in original[:, 2]], dtype=np.int64)

    prepared = {}
    for fold in range(1, 11):
        test = np.array(splits[str(fold)], dtype=np.int64)
        train = np.setdiff1d(bag_ids, test)
        observed = candidates[train]
        actual = {"train": sha256_array(train), "test": sha256_array(test),
                  "mask": sha256_array(observed.astype(bool))}
        if any(digest != plan["folds"][str(fold)][key] for key, digest in actual.items()):
            raise ValueError(f"Fold {fold} differs from the paper's frozen split or candidates")
        prepared[f"{fold:02d}_index.mat"] = {"trainIndex": train + 1, "testIndex": test + 1}
        prepared[f"{fold:02d}_00.mat"] = {"sourceBagIndex": train + 1, "observedCandidateMask": observed}
    # The feature and candidate files omit true labels. The scorer loads them separately.
    prepared["CRC-SIFT.mat"] = {"data": original[:, :1]}
    prepared["evaluation_labels.mat"] = {"y": truth}
    hashes = {}
    for name, values in prepared.items():
        path = DATA / name
        savemat(path, values, do_compression=True)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {"source_data_sha256": source_hash, "hashes": hashes}
    (DATA / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Prepared all ten frozen CRC-SIFT splits and verified their candidate-mask hashes.")


if __name__ == "__main__":
    main()
