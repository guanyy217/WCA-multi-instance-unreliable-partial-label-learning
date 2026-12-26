"""Regenerate the six panels using integer correct counts, not plotted values."""

import csv
import math
import statistics as st
from collections import defaultdict
from itertools import product

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
from matplotlib.lines import Line2D

SERIES = ("r1", "r2", "r3", "CRC-SIFT")
REF = (64, 1.0, 2)
TICKS = ((2, 16, 32, 64), (0.25, 0.5, 1, 2), (1, 2, 3, 4, 5))


def summarize(data):
    grouped = defaultdict(dict)
    with (data / "sensitivity_splits.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["series"], float(row["rho"]), int(row["k"]), float(row["T"]), int(row["D"]))
            fold = int(row["split"])
            count, size = int(row["correct"]), int(row["test_bags"])
            assert size == (2100 if key[0] == "CRC-SIFT" else 150)
            assert 0 <= count <= size and fold not in grouped[key]
            grouped[key][fold] = (count, size)
    expected = {
        (v, rho, *(REF[:j] + (x,) + REF[j + 1 :]))
        for v, rho in product(SERIES, (0.0, 0.4))
        for j, ticks in enumerate(TICKS)
        for x in ticks
    }
    assert set(grouped) == expected and len(grouped) == 88
    result = {}
    for key, splits in grouped.items():
        assert set(splits) == set(range(1, 11))
        counts = [splits[h][0] for h in range(1, 11)]
        n = splits[1][1]
        # Equal test sizes allow a single division after integer summation.
        mean = 100 * sum(counts) / (len(counts) * n)
        assert math.isclose(mean, st.mean(100 * t / n for t in counts), abs_tol=1e-10)
        result[key] = mean, n, counts, st.pstdev(100 * t / n for t in counts)
    return result


def draw(data, out, family):
    a = summarize(data)
    labels = SERIES
    ref = REF
    names = ("neighbor", "pooling", "depth")
    mpl.rcParams.update(
        {
            "font.family": family,
            "mathtext.fontset": "stix",
            "font.size": 8.3,
            "axes.labelsize": 8.7,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.major.pad": 1.9,
            "ytick.major.pad": 1.9,
            "axes.labelpad": 1.5,
        }
    )
    fig, axs = plt.subplots(2, 3, figsize=(3.49, 3.13))
    fig.subplots_adjust(left=0.124, right=0.987, top=0.831, bottom=0.109, wspace=0.157, hspace=0.739)
    ticks_seen = []
    record = []
    variants = [0.0, 0.4]
    styles2 = [
        ("tab:blue", "o", "-", 4.55, "white"),
        ("tab:orange", "x", "--", 3.8, "none"),
        ("tab:green", "^", "-.", 3.05, "tab:green"),
        ("tab:red", "D", ":", 3.45, "white"),
    ]
    for i, rr in enumerate(variants):
        for j, ticks in enumerate(TICKS):
            ax = axs[i, j]
            positions = np.arange(len(ticks))
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d3d3d3", linewidth=0.38)
            ax.set_ylim(0, 107)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.tick_params(axis="both", labelsize=7.45, length=1.65, width=0.48, pad=1.5)
            if j > 0:
                ax.tick_params(axis="y", labelleft=False)
            tag = "(" + chr(97 + i * 3 + j) + ")"
            title = [r"$k$ level", r"Temperature $T$", r"Depth $D$"][j]
            ax.set_xlabel(r"$\mathbf{" + tag + r"}$ " + title, fontsize=8.0, labelpad=1.7)
            ax.set_xticks(positions, [f"{v:g}" for v in ticks])
            ax.set_xlim(-0.38, len(ticks) - 0.62)
            ax.xaxis.set_minor_locator(mt.NullLocator())
            for idx, v in enumerate(labels):
                ys = []
                for x in ticks:
                    par = ref[:j] + (x,) + ref[j + 1 :]
                    y, n, counts, sd = a[(v, rr, *par)]
                    ys.append(y)
                    record.append([tag, names[j], v, x, *par, rr, y, n, *counts, sd])
                col, mark, ls, ms, face = styles2[idx]
                lab = "MNIST " + v if v != "CRC-SIFT" else "CRC-SIFT"
                ax.plot(
                    positions,
                    ys,
                    color=col,
                    linewidth=1.04,
                    linestyle=ls,
                    marker=mark,
                    markersize=ms,
                    markeredgewidth=0.89,
                    markeredgecolor=col,
                    markerfacecolor=face,
                    label=lab,
                    zorder=3 + idx,
                )
                # Only label endpoint changes discussed in the text. Use unrounded measurements.
                changes = {
                    ("(b)", "r3"): (64, "r3"),
                    ("(b)", "CRC-SIFT"): (17, "SIFT"),
                    ("(c)", "r3"): (57, "r3"),
                    ("(f)", "r3"): (49, "r3"),
                }
                if (tag, v) in changes:
                    vertical, short = changes[tag, v]
                    delta = ys[-1] - ys[0]
                    note = f"{short} {delta:+.2f}".replace("-", "−")
                    ax.text((len(ticks) - 1) / 2, vertical, note,
                            ha="center", va="center", fontsize=7.35, color="black",
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.2), zorder=8)
            assert len(ax.lines) == 4 and all(
                np.array_equal(line.get_xdata(), positions) for line in ax.lines
            )
            assert [sum(np.isfinite(line.get_ydata())) for line in ax.lines] == [len(ticks)] * 4
            ticks_seen.append((tag, ticks))
    handles, lns = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        lns,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.994),
        borderaxespad=0,
        borderpad=0.15,
        fontsize=7.85,
        ncol=4,
        columnspacing=1.0,
        handlelength=1.53,
        handletextpad=0.36,
        markerscale=1.05,
    )
    for i, rate in enumerate(("0%", "40%")):
        yc = axs[i, 1].get_position().y1 + 0.041
        name = f"{rate} true-label omission in training"
        fig.text(0.545, yc, name, fontsize=8.95, fontweight="bold", ha="center", va="center")
        for x1, x2 in ((0.113, 0.267), (0.822, 0.987)):
            fig.add_artist(
                Line2D([x1, x2], [yc, yc], transform=fig.transFigure, color="#737373", lw=0.55)
            )
    fig.text(
        0.017, 0.466, "Test accuracy (%)", rotation=90, fontsize=8.05, ha="center", va="center"
    )
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for ax in axs.flat:
        xx = [ax.transData.transform((x, 0))[0] for x in ax.get_xticks()]
        assert np.ptp(np.diff(xx)) < 1e-8
        labs = [t.get_window_extent(ren) for t in ax.get_xticklabels()]
        assert all(q.x1 < u.x0 for q, u in zip(labs, labs[1:]))
    assert np.ptp([ax.bbox.width for ax in axs.flat]) < 1e-7
    for c in range(3):
        up, down = axs[0, c], axs[1, c]
        assert [x.get_text() for x in up.get_xticklabels()] == [
            x.get_text() for x in down.get_xticklabels()
        ]
        assert np.allclose(
            [up.transData.transform((x, 0))[0] for x in up.get_xticks()],
            [down.transData.transform((x, 0))[0] for x in down.get_xticks()],
            rtol=0,
            atol=1e-8,
        )
    fig.savefig(
        out / "parameter_study.pdf",
        metadata={
            "Title": "Parameter sensitivity at omission rates 0.0 and 0.4",
            "CreationDate": None,
            "ModDate": None,
        },
    )

    fig.savefig(out / "parameter_study.png", dpi=360)
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "wca-parameters"}):
        fig.savefig(out / "parameter_study.svg", metadata={"Date": None})
    plt.close(fig)
    columns = [
        "panel",
        "parameter",
        "series",
        "x",
        "k",
        "T",
        "D",
        "rho",
        "accuracy_pct",
        "test_bags_per_split",
    ]
    columns += ["correct_split_" + str(i + 1) for i in range(10)] + ["population_sd_pct"]
    with (out / "points.csv").open("w", encoding="utf-8-sig", newline="") as ff:
        writer = csv.writer(ff)
        writer.writerow(columns)
        writer.writerows(record)
    assert len(record) == 104 and len(set((t[0], t[2], t[3]) for t in record)) == 104
    return dict(settings=len(a), split_counts=len(a) * 10, positions=len(record), axes=ticks_seen)
