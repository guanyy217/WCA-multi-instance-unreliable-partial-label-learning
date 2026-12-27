"""Recompute the Section 4.2 sensitivity check from paired aggregate counts.

The optional --mnist check scans the prepared MNIST-MIPL r3 features.
No labels, training, predictions or network access are needed for that check.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

DATA = Path(__file__).resolve().parent / "data"
SOURCES = ("Birdsong", "FMNIST", "MNIST", "SIVAL",
           "CRC-Row", "CRC-SBN", "CRC-SIFT", "CRC-KMeansSeg")


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(overlap, paired):
    splits = {}
    for row in overlap:
        key = row["source"], int(row["split"])
        require(key not in splits, "Duplicate source and split")
        full, part, exact, total = (int(row[c]) for c in
            ("all_seen", "any_seen", "identical_bag", "test_bags"))
        units, shared = int(row["instances"]), int(row["seen_instances"])
        require(0 <= exact <= full <= part <= total <= units and
                part <= shared <= units and total > full, "Invalid overlap count")
        splits[key] = (total, total - full)
    require(set(splits) == {(s, i) for s in SOURCES for i in range(1, 11)},
            "Expected 80 distinct source/view and split pairs")

    scores = {}
    for row in paired:
        source, split = row["source"], int(row["split"])
        key = (source, row["variant"], row["rho"], split)
        require(key not in scores and (source, split) in splits, "Bad score key")
        n, kept = splits[source, split]
        require((n, kept) == (int(row["test_bags"]), int(row["retained_bags"])),
                "Inconsistent denominator")
        a, d, ak, dk = (int(row[c]) for c in
                        ("A_correct", "D_correct", "A_retained", "D_retained"))
        for count, left in ((a, ak), (d, dk)):
            require(0 <= left <= kept and 0 <= count - left <= n - kept,
                    "Invalid paired correct count")
        scores[key] = (100 * (d - a) / n, 100 * (dk - ak) / kept)

    wanted = {(s, v, f"{r / 10:.1f}", i) for s, i in splits
              for v in (("crc",) if s.startswith("CRC-") else ("r1", "r2", "r3"))
              for r in range(5)}
    require(set(scores) == wanted and len(wanted) == 800,
            "Expected the complete 80 conditions by 10 splits")
    # Equal weight per condition within a split, then per split.
    return [[mean(v[j] for k, v in scores.items() if k[-1] == i)
             for i in range(1, 11)] for j in range(2)]


def instance_counts(bags, test):
    """Use byte-identical feature vectors. Bag matches preserve multiplicities."""
    selected = set(test)
    require(len(selected) == len(test) and selected and
            selected < set(range(len(bags))), "Invalid split")
    bank, multisets = set(), set()
    for i, bag in enumerate(bags):
        if i not in selected:
            bank.update(bag)
            multisets.add(tuple(sorted(bag)))
    hits = [sum(x in bank for x in bags[i]) for i in test]
    sizes = [len(bags[i]) for i in test]
    require(min(sizes) > 0, "Empty bag")
    return dict(test_bags=len(test), instances=sum(sizes), seen_instances=sum(hits),
                any_seen=sum(x > 0 for x in hits),
                all_seen=sum(x == y for x, y in zip(hits, sizes)),
                identical_bag=sum(tuple(sorted(bags[i])) in multisets for i in test))


def scan_mnist(overlap):
    import numpy as np
    from digest import sha256_array
    protocol = json.loads((DATA / "mnist_r3_protocol.json").read_bytes())
    with np.load(DATA / "mnist_r3_features.npz", allow_pickle=False) as data:
        x, sizes = data["X"], data["sizes"]
    require(sha256_array(x) == protocol["features_sha256"] and
            len(sizes) == 500 and sum(sizes) == len(x) and min(sizes) > 0,
            "Unexpected features or bag sizes")
    bags = [[row.tobytes() for row in bag] for bag in np.split(x, np.cumsum(sizes)[:-1])]
    source = {int(r["split"]): r for r in overlap if r["source"] == "MNIST"}
    for split in protocol["folds"]:
        idx = split["fold"]
        require(sha256_array(np.array(split["test_ids"], dtype=np.int64)) ==
                split["test_sha256"], "Split changed")
        counts = instance_counts(bags, split["test_ids"])
        require(all(val == int(source[idx][name]) for name, val in counts.items()),
                f"MNIST overlap disagrees at split {idx}")
    print("Verified the MNIST instance counts on the ten prepared splits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist", action="store_true", help="Also check local MNIST features")
    args = parser.parse_args()
    overlap = rows("instance_overlap.csv")
    original, retained = check(overlap, rows("retained_scores.csv"))
    for src in ("Birdsong", "SIVAL"):
        subset = [r for r in overlap if r["source"] == src]
        print(src, "all vectors seen / test bags:",
              sum(int(r["all_seen"]) for r in subset), "/", sum(int(r["test_bags"]) for r in subset))
    for label, gaps in (("all bags", original), ("at least one unseen vector", retained)):
        print(f"{label}: D minus A {mean(gaps):.3f} pp, split SD {pstdev(gaps):.3f} pp")
    require([f"{mean(x):.3f}" for x in (original, retained)] == ["-1.086", "-1.161"],
            "Reported gap differs")
    if args.mnist:
        scan_mnist(overlap)


if __name__ == "__main__":
    main()
