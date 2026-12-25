"""Prepare the published MNIST-MIPL r3 example without fitting a model."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from digest import sha256_array


DATA = Path(__file__).resolve().parent / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Author's MNIST-MIPL ZIP or MNIST_MIPL_r3.mat")
    args = parser.parse_args()
    plan = json.loads((DATA / "mnist_r3_protocol.json").read_text(encoding="utf-8"))
    if args.source.suffix.lower() == ".zip":
        with ZipFile(args.source) as archive:
            names = [n for n in archive.namelist() if Path(n).name == "MNIST_MIPL_r3.mat" and not n.startswith("__MACOSX/")]
            if len(names) != 1:
                raise ValueError("Expected one MNIST_MIPL_r3.mat in the author's ZIP")
            payload = archive.read(names[0])
    else:
        payload = args.source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != plan["source_data_sha256"]:
        raise ValueError("The source MAT file differs from the paper's frozen example")
    raw = loadmat(BytesIO(payload), variable_names=["data"])["data"]
    bags = [np.ascontiguousarray(x, dtype=np.float32) for x in raw[:, 0]]
    features = np.concatenate(bags)
    candidates = np.zeros((len(bags), plan["classes"]), dtype=bool)
    for idx, entry in enumerate(raw[:, 1]):
        candidates[idx, np.asarray(entry, dtype=np.int64).ravel()-1] = True
    y = np.array([np.asarray(value).item()-1 for value in raw[:, 2]], dtype=np.int64)
    if sha256_array(features) != plan["features_sha256"]:
        raise ValueError("Unexpected feature representation")
    for fold in plan["folds"]:
        test = np.array(fold["test_ids"], dtype=np.int64)
        train = np.setdiff1d(np.arange(len(bags), dtype=np.int64), test)
        for field, a in (("test", test), ("train", train), ("candidate", candidates[train])):
            if sha256_array(a) != fold[field + "_sha256"]:
                raise ValueError(f"Fold {fold['fold']} {field} differs from the paper")
    np.savez_compressed(DATA / "mnist_r3_features.npz", X=features,
                        sizes=np.array([len(bag) for bag in bags], dtype=np.int64), candidates=candidates)
    np.save(DATA / "mnist_r3_evaluation_labels.npy", y, allow_pickle=False)
    print("Prepared 500 bags and checked all ten splits against the frozen input hashes.")


if __name__ == "__main__":
    main()
