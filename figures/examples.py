"""Public row identities and optional, local-only, source verification."""

import csv
import hashlib
import pickletools
import tarfile
import zipfile
from pathlib import Path

import numpy as np

CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
CIFARN_SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"


def checked(path, digest):
    with Path(path).open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != digest:
        raise ValueError("Input must match the original data distribution: " + Path(path).name)


def load_photos(path, records):
    """Walk the original archive without extracting or executing pickle opcodes."""
    checked(path, CIFAR_SHA256)
    photos = {}
    with tarfile.open(path, "r:gz") as archive:
        for info in archive:
            if info.name not in (
                "cifar-10-batches-py/data_batch_1",
                "cifar-10-batches-py/data_batch_2",
            ):
                continue
            number = int(info.name[-1])
            labels, pixels, on = [], None, False
            for op, arg, _ in pickletools.genops(archive.extractfile(info).read()):
                if op.name == "SHORT_BINSTRING":
                    on = arg == "labels"
                if on and op.name == "BININT1":
                    labels.append(arg)
                if op.name == "BINSTRING" and len(arg) == 30720000:
                    pixels = np.frombuffer(arg.encode("latin1"), dtype=np.uint8)
            if len(labels) != 10000 or pixels is None:
                raise ValueError("Unexpected CIFAR batch encoding")
            for index, item in records.items():
                batch, pos = divmod(index, 10000)
                if batch + 1 != number:
                    continue
                rgb = pixels.reshape(10000, 3, 32, 32)[pos].transpose(1, 2, 0).copy()
                if (
                    CLASSES[labels[pos]] != item["reference"]
                    or hashlib.sha256(rgb.tobytes()).hexdigest() != item["hash"]
                ):
                    raise ValueError(f"Photo mismatch at index {index}")
                photos[str(index)] = rgb
    if len(photos) != len(records):
        raise ValueError("Photos not complete")
    return photos


def verify_labels(path, records, totals):
    """Check the 8 sample rows and the counts behind the example's denominator."""
    checked(path, CIFARN_SHA256)
    names = ("clean_label", "random_label1", "random_label2", "random_label3")
    values, name = {}, None
    with zipfile.ZipFile(path) as z:
        for op, arg, _ in pickletools.genops(z.read("archive/data.pkl")):
            if op.name != "BINUNICODE":
                continue
            if arg.endswith("_label") or arg.startswith("random_label"):
                name = arg
            elif name in names and len(arg) == 400000:
                values[name] = np.frombuffer(arg.encode("latin1"), dtype="<i8")
                name = None
    gold, *responses = [values[n] for n in names]
    for i, row in records.items():
        assert CLASSES[gold[i]] == row["reference"]
        assert [CLASSES[c[i]] for c in responses] == row["human"]
    counts = {n: [0, 0] for n in (1, 2, 3)}
    for label, *answers in zip(gold, *responses):
        counter = counts[len(set(answers))]
        counter[0] += int(label not in answers)
        counter[1] += 1
    assert counts == totals


def read_examples(data, photos, annotations):
    with (data / "examples.csv").open(encoding="utf-8-sig", newline="") as f:
        records = {}
        for r in csv.DictReader(f):
            i = int(r["index"])
            labels = [r[f"response{j}"] for j in range(1, 4)]
            records[i] = dict(
                index=i,
                reference=r["reference"],
                human=labels,
                distinct=sorted(set(labels)),
                hash=r["sha256_rgb"],
            )
    assert set(records) == {7, 40, 91, 363, 431, 543, 575, 18476}
    with (data / "response_totals.csv").open(encoding="utf-8-sig", newline="") as f:
        totals = {
            int(r["candidate_count"]): [int(r["missing"]), int(r["images"])]
            for r in csv.DictReader(f)
        }
    missed, n = [sum(totals[k][j] for k in (2, 3)) for j in range(2)]
    assert (missed, n) == (785, 19822)
    if annotations:
        verify_labels(annotations, records, totals)
    sample = load_photos(photos, records) if photos else {}
    audit = {
        "annotation_archive_checked": bool(annotations),
        "disagreement": {"missing": missed, "images": n, "percent": 100 * missed / n},
    }
    return records, sample, audit
