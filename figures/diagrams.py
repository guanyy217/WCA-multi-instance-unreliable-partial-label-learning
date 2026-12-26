"""Editable diagrams. Geometry is in PDF points, measured from upper left."""

import math
import re
from fractions import Fraction

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as col
from matplotlib import patches as pat


def C(name, idx):
    return col.to_hex(mpl.colormaps[name](idx))


# Named Matplotlib swatches. Change a color here to update every panel.
red = C("coolwarm", 255)
blue = C("RdYlBu", 230)
green = C("Set1", 2)
gold = C("inferno", 229)
peach = C("RdBu", 76)
sky = C("Blues", 104)
lilac = C("Purples", 68)
navy = C("Blues", 226)
leaf = C("Greens", 209)
ochre = C("YlOrBr", 177)
amber = C("YlOrBr", 51)
ink = C("Greys", 255)
sub = C("Greys", 198)
rule = C("Greys", 145)
grid = C("Greys", 65)
light = C("Greys", 12)
white = C("Greys", 0)
lav = C("Purples", 25)
ice = C("Blues", 15)
warm = C("YlOrBr", 19)
lime = C("Greens", 22)
rose = C("Reds", 17)
steel = C("Blues", 175)
sage = C("Greens", 110)
violet = C("Purples", 179)
W = 251.05


def sheet(h, w=W):
    fig = plt.figure(figsize=(w / 72, h / 72))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    a.set_axis_off()
    return a


def txt(a, x, y, s, size=9, c=ink, ha="center", bold=False, ital=False, **kw):
    return a.text(
        x,
        y,
        s,
        color=c,
        ha=ha,
        va="center",
        fontsize=size,
        weight="bold" if bold else "normal",
        style="italic" if ital else "normal",
        **kw,
    )


def box(a, x, y, w, h, color, ec="none", **kw):
    return a.add_patch(pat.Rectangle((x, y), w, h, fc=color, ec=ec, **kw))


def export(ax, path):
    fig = ax.figure
    fig.savefig(
        path.with_suffix(".pdf"), metadata={"CreationDate": None, "Creator": "Matplotlib / MIUPLL"}
    )
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(
            path.with_suffix(".svg"), metadata={"Date": None, "Creator": "Matplotlib / MIUPLL"}
        )
    fig.savefig(path.with_suffix(".png"), dpi=360)
    plt.close(fig)


def index_card(ax, key, x, y, w, border, tiles, rank):
    # These vector cards encode row identity only. Colors are independent of class.
    for r in range(tiles):
        for c in range(tiles):
            gap = w * 0.023 if tiles > 1 else 0
            size = (w - gap * (tiles - 1)) / tiles
            color = [sky, ice, light, lav][(r * tiles + c) % 4]
            box(
                ax,
                x + c * (size + gap),
                y + r * (size + gap),
                size,
                size,
                color,
                border,
                lw=0.38,
                zorder=rank,
            )
    pad = w * 0.04
    box(ax, x + pad, y + w * 0.35, w - 2 * pad, w * 0.30, white, "none", zorder=rank + 0.15)
    label(
        ax, x + w / 2, y + w * 0.495, str(key), min(10.5, w * 0.262), True, ink, zorder=rank + 0.25
    )


def label(a, x, y, s, fs=9, b=False, c=ink, **kw):
    return txt(a, x, y, s, fs, c, bold=b, **kw)


def face(a, x, y, w, h, fill, edge=ink, lw=0.7, rad=3, dash=None, z=1):
    q = pat.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=" + str(rad),
        edgecolor=edge,
        facecolor=fill,
        lw=lw,
        zorder=z,
        ls=(0, dash) if dash else "-",
    )
    a.add_patch(q)
    return q


def poly(a, xy, fill, edge=ink, lw=0.6, z=3):
    return a.add_patch(
        pat.Polygon(
            xy, closed=True, facecolor=fill, edgecolor=edge, lw=lw, zorder=z, joinstyle="round"
        )
    )


def path(a, xy, c=ink, lw=0.85, ls="-", z=4):
    x, y = zip(*xy)
    a.plot(x, y, color=c, lw=lw, ls=ls, solid_joinstyle="round", solid_capstyle="round", zorder=z)


def arr(a, xy, c=ink, lw=0.92, size=4, ls="-", z=4):
    u, v = xy[-2:]
    d = math.dist(u, v)
    dx = (v[0] - u[0]) / d
    dy = (v[1] - u[1]) / d
    q = (v[0] - size * dx, v[1] - size * dy)
    path(a, [*xy[:-1], q], c, lw, ls, z)
    poly(
        a,
        [
            v,
            (q[0] - dy * size * 0.46, q[1] + dx * size * 0.46),
            (q[0] + dy * size * 0.46, q[1] - dx * size * 0.46),
        ],
        c,
        c,
        0.24,
        z + 0.1,
    )


def circ(a, x, y, r, fc, ec=ink, lw=0.64, ls="-", z=4):
    a.add_patch(pat.Circle((x, y), r, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def prism(a, x, y, w, h, d, front, top, side, ec=ink, lw=0.46, z=2):
    poly(a, [(x, y), (x + d, y - d * 0.72), (x + d + w, y - d * 0.72), (x + w, y)], top, ec, lw, z)
    poly(
        a,
        [(x + w, y), (x + w + d, y - d * 0.72), (x + w + d, y + h - d * 0.72), (x + w, y + h)],
        side,
        ec,
        lw,
        z + 0.05,
    )
    box(a, x, y, w, h, front, ec, lw=lw, zorder=z + 0.1)


def draw(out, family, desc, samples, audit):
    mpl.rcParams.update(
        {
            "font.family": family,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.linewidth": 0.6,
            "hatch.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "savefig.pad_inches": 0,
            "svg.fonttype": "path",
            "axes.unicode_minus": False,
            "pdf.compression": 8,
            "svg.hashsalt": "miupll_wca_figs",
        }
    )
    # Figure 1. A record can be drawn whole or as four local instances.
    an = [desc[543], desc[18476]]
    # Contrast the unit of input and the inclusion assumption independently.
    # Reuse each raw image and its observed answers. Only the unit of representation changes.
    fig1_colors = {"deer": (sage, leaf), "horse": (lilac, violet), "dog": (peach, red)}
    assert [v["reference"] for v in an] == ["deer", "deer"]
    assert [v["distinct"] for v in an] == [["deer", "horse"], ["dog", "horse"]]

    def example(ax, record, x, y, as_bag):
        rgb = samples.get(str(record["index"]))
        n = 2 if as_bag else 1
        gap = 2.0
        span = 48
        step = (span + gap) / n
        if "placements" in samples:
            from paper_photos import place
            place(samples,ax,"exchange",record["index"],x,y,3)
            for i in range(n):
                for j in range(n):
                    box(ax, x+j*step, y+i*step, step-gap, step-gap, "none", sub, lw=0.42, zorder=4)
        elif rgb is None:
            index_card(ax, record["index"], x, y, span, sub, n, 3)
        for i in range(n if rgb is not None else 0):
            for j in range(n):
                u = x + j * step
                v = y + i * step
                tile = rgb[i * 32 // n : (i + 1) * 32 // n, j * 32 // n : (j + 1) * 32 // n]
                ax.imshow(
                    tile,
                    extent=(u, u + step - gap, v + step - gap, v),
                    aspect="auto",
                    interpolation="bilinear",
                    origin="upper",
                    zorder=3,
                )
                box(ax, u, v, step - gap, step - gap, "none", sub, lw=0.42, zorder=4)
        for i, v in enumerate(record["distinct"]):
            fc, edge = fig1_colors[v]
            cx = x + 82.5
            cy = y + 12.75 + i * 22.5
            face(ax, cx - 24, cy - 8.55, 48, 17.1, fc, edge, 0.72, 8.5)
            label(ax, cx, cy - 0.15, v, 10.6, True)

    a = sheet(241)
    label(
        a,
        W / 2,
        6.8,
        "Both images have the true label deer"
        if samples
        else "Both records have the true label deer",
        11.05,
        True,
    )
    for i, (short, full, ec, fc, unit, ruletext) in enumerate(
        [
            ("MIPL", "Multi-instance", navy, ice, "Bag of patches", "True label always included"),
            ("UPLL", "Unreliable", red, rose, "Single instance", "True label may be missing"),
        ]
    ):
        x = 1 + 127 * i
        face(a, x, 15.2, 122, 114.2, white, ec, 0.86, 4, (3.55, 1.85))
        label(a, x + 61, 24, short, 11.45, True, ec)
        label(a, x + 61, 35, full, 9.7, True)
        label(a, x + 61, 45.1, "partial-label learning", 9.7, True)
        label(a, x + 31.6, 57.2, unit, 8.35, True, navy if not i else sub)
        label(a, x + 91.2, 57.2, "Candidates", 8.8, True, sub)
        example(a, an[i], x + 7.6, 64, i == 0)
        face(a, x + 2.2, 114.45, 117.6, 12.65, fc, fc, 0.2, 2)
        label(a, x + 61, 120.75, ruletext, 9, True, ec)
    face(a, 1, 135, 249, 105, white, violet, 0.94, 4, (3.5, 1.85))
    label(a, W / 2, 144.3, "MIUPLL", 11.65, True, violet)
    label(a, W / 2, 156.4, "Multi-instance unreliable partial-label learning", 10.25, True)
    label(a, W / 2, 169.1, "Each bag has a candidate set that may omit its true label", 9.1)
    for i in range(2):
        x = 1 + 127 * i
        example(a, an[i], x + 7.6, 177, True)
        label(
            a,
            x + 61,
            232.1,
            "True label included" if not i else "True label missing",
            9.35,
            True,
            navy if not i else red,
        )
    assert all(
        re.fullmatch(r"[A-Za-z -]+" if samples else r"[A-Za-z0-9 -]+", t.get_text())
        for t in a.texts
    )
    audit["fig1"] = {
        "source": "CIFAR-10 and CIFAR-10N",
        "samples": an,
        "patches_per_bag": 4,
        "MIPL": {"unit": "bag", "inclusion": "guaranteed", "example": [543]},
        "UPLL": {"unit": "instance", "inclusion": "not guaranteed", "example": [18476]},
        "MIUPLL": {"unit": "bag", "inclusion": "not guaranteed", "example": [543, 18476]},
    }
    export(a, out / "exchange")

    # Figure 2. All icons and connections are Matplotlib vector primitives.
    def graph(a, x, y):
        # Query instance (star) attends to nearest instances from separate reference bags.
        sites = [(x + 5, y + 6), (x + 30, y + 6), (x + 21, y + 26)]
        pts = [(-4.1, 0.6), (1, -3.8), (3.4, 2.4)]
        q = (x + 16, y + 14.8)
        for j, (cx, cy) in enumerate(sites):
            ec, fc = [(navy, sky), (leaf, sage), (ochre, amber)][j]
            a.add_patch(
                pat.Ellipse(
                    (cx, cy),
                    16.1,
                    14.6,
                    angle=[18, -25, 8][j],
                    facecolor=white,
                    edgecolor=ec,
                    ls=(0, (1.6, 1.15)),
                    lw=0.63,
                    zorder=2.3,
                )
            )
            p = [(cx + dx, cy + dy) for dx, dy in pts]
            path(a, p + [p[0]], rule, 0.58, z=2.5)
            for u, v in p:
                circ(a, u, v, 1.82, fc, ec, 0.51, z=3.1)
            path(a, [q, p[[2, 0, 1][j]]], navy, [1.3, 0.7, 1.06][j], z=3.2)
        a.plot(*q, marker="*", markersize=8, markeredgewidth=0.52, mec=ink, mfc=gold, zorder=3.8)

    def featurebank(a, x, y):
        # Label information at successive propagation depths.
        for j in range(3):
            xx = x + 5.25 * j
            yy = y - 3.2 * j
            face(a, xx, yy, 19.7, 23, white, sub, 0.42, 0.7, z=3 + j)
            for r in range(5):
                for k in range(4):
                    colr = [sky, amber, sage, lilac, peach][r]
                    if (k + r + j) % 4 == 0:
                        colr = [steel, gold, green, violet, red][r]
                    box(
                        a,
                        xx + 1.1 + 4.49 * k,
                        yy + 1.1 + 4.21 * r,
                        4.15,
                        3.87,
                        colr,
                        zorder=3.1 + j,
                    )

    def conv(a, x, y):
        # Image feature maps. Layer sizes are schematic.
        for j, (dx, w, h, d, front, side) in enumerate(
            [
                (0, 8, 23, 5, sky, blue),
                (5, 8, 23, 5, sky, blue),
                (16, 7, 18, 4.4, sage, leaf),
                (20, 7, 18, 4.4, sage, leaf),
                (29, 5, 13, 4, amber, ochre),
                (32, 5, 13, 4, amber, ochre),
            ]
        ):
            prism(a, x + dx, y - h / 2, w, h, d, front, white, side, sub, 0.56, 2 + j * 0.22)
        box(a, x + 8, y - 5, 4.6, 5.2, white, navy, lw=0.54, zorder=5)
        path(
            a,
            [(x + 12.6, y - 5), (x + 23, y - 2.4), (x + 12.6, y + 0.2)],
            navy,
            0.5,
            (0, (1.05, 0.75)),
            5.2,
        )

    def network(a, x, y):
        layers = [
            [(x, y + 9.1 * j) for j in range(4)],
            [(x + 12, y + 4.55 + 9.1 * j) for j in range(3)],
            [(x + 24, y + 9.1 * j) for j in range(4)],
        ]
        for f, g in zip(layers, layers[1:]):
            for u in f:
                for v in g:
                    path(a, [u, v], sub, 0.42, z=2.2)
        for j, layer in enumerate(layers):
            for u, v in layer:
                circ(a, u, v, 3.05, [sky, amber, peach][j], sub, 0.55)

    def pool(a, x, y, c):
        for i in range(3):
            prism(
                a,
                x + 3 * i,
                y - 12 + i * 2,
                3.45,
                24 - i * 4,
                2,
                white if i == 0 else c,
                white,
                c,
                sub,
                0.46,
                3 + 0.5 * i,
            )
        poly(
            a,
            [(x + 14, y - 14), (x + 26, y - 6.7), (x + 26, y + 6.7), (x + 14, y + 14)],
            c,
            sub,
            0.6,
        )
        for j in [-1, 0, 1]:
            path(a, [(x + 16, y + 7 * j), (x + 23, y + 2 * j)], ink, 0.55)

    def scores(a, x, y, idx):
        # Illustrative heights only. They are NOT recorded network scores.
        h = ([2, 4, 1, 3, 20, 8, 1, 12, 5, 1], [1, 3, 2, 5, 10, 7, 3, 20, 1, 2])[idx]
        for j, t in enumerate(h):
            box(
                a,
                x + 1.75 * j,
                y - t,
                1.29,
                t,
                ([blue, red][idx] if j == [4, 7][idx] else grid),
                sub,
                lw=0.28,
                zorder=4,
            )
        path(a, [(x - 0.74, y - 22), (x - 0.74, y), (x + 17.7, y)], ink, 0.55)

    def bag(a, k, x, y, w, border, rank=3):
        if not samples:
            index_card(a, k, x, y, w, border, 2, rank)
            return
        if "placements" in samples:
            from paper_photos import place
            place(samples,a,"selection",k,x,y,rank)
        else:
            raw = samples[str(k)]
            a.imshow(
                raw,
                extent=(x, x + w, y + w, y),
                origin="upper",
                aspect="auto",
                interpolation="bilinear",
                zorder=rank,
            )
        for xx, yy in [(1, 0), (0, 1)]:
            path(
                a,
                [
                    (x + w / 2 - xx * w / 2, y + w / 2 - yy * w / 2),
                    (x + w / 2 + xx * w / 2, y + w / 2 + yy * w / 2),
                ],
                white,
                0.49,
                z=rank + 0.24,
            )
        box(a, x, y, w, w, "none", border, lw=0.66, zorder=rank + 0.25)

    def lane(a, x, y, w, v, c, fc, fs=8.4):
        face(a, x - w / 2, y - 5.48, w, 10.96, fc, c, 0.56, 5.3)
        label(a, x, y - 0.15, v, fs, True)

    # Only the supplied candidate sets are observations. The two predictions are examples.
    pred = ["deer", "horse"]
    ks = [18476, 575, 40]
    own = desc[543]["distinct"]
    peers = [desc[k]["distinct"] for k in ks]
    assert pred == own and peers == [["dog", "horse"], ["cat", "horse"], ["cat", "dog"]]
    assert len(set([7, 91, 431, 543, *ks, 363])) == 8 and all(
        len(e["distinct"]) == 2 for e in desc.values()
    )
    hit = [int(v in own) for v in pred]
    counts = [sum(v in s for s in peers) for v in pred]
    freq = [n / len(peers) for n in counts]
    assert hit == [1, 1] and freq == [0, 2 / 3]
    exact = [Fraction(h) - Fraction(n, len(peers)) for h, n in zip(hit, counts)]
    adjusted = [float(z) for z in exact]
    assert np.allclose(adjusted, np.subtract(hit, freq))
    assert exact == [Fraction(1), Fraction(1, 3)]
    TW = 514.07
    a = sheet(225, TW)
    for xx, ww, ec in [(1, 258, navy), (264, 249, leaf)]:
        face(a, xx, 1, ww, 156, white, ec, 0.92, 5, (3.5, 2), 0.35)
    label(a, 130, 10, "(a) Predict the class of the same held-out bag", 10.5, True)
    label(a, 388, 10, "(b) Discount matches to frequent candidates", 10.5, True)
    label(a, 33.5, 25, "Training bags", 9.3, True)
    label(a, 33.5, 35.6, "with candidate sets", 8.1)
    for j, (k, e) in enumerate([(7, ochre), (91, green), (431, blue)]):
        bag(a, k, 13 + 4 * j, 43 + 3 * j, 31, e, rank=2 + j)
    for j, v in enumerate(desc[431]["distinct"]):
        lane(a, 19 + j * 28, 88, 25, v, sub, ice)
    bag(a, 543, 16, 103, 35, sub)
    label(a, 33.5, 147.5, "Held-out bag", 9.1, True)
    for i, (name, color, fc, fc2, mark) in enumerate(
        [
            ("Graph propagation", navy, ice, sky, pred[0]),
            ("Instance encoder", red, warm, peach, pred[1]),
        ]
    ):
        y = 20 + 69 * i
        face(a, 76, y, 178.8, 64, fc, color, 0.65, 3)
        label(a, 165, y + 8, name, 9.9, True, color)
        if i == 0:
            graph(a, 83, y + 16)
            featurebank(a, 128, y + 23)
        else:
            conv(a, 79, y + 33.8)
            network(a, 131, y + 18.4)
        pool(a, 165, y + 32, fc2)
        scores(a, 198, y + 43, i)
        for x1, x2 in [(120, 126), (159, 164), (192, 196.6), (216, 222)]:
            arr(a, [(x1, y + 32), (x2, y + 32)], ink, 0.72, 2.8)
        for x0, t in zip(
            [99, 143, 178, 206.7, 237.7],
            [
                "Neighbors" if not i else "Features",
                "Transfer" if not i else "Logits",
                "Pool",
                "Scores",
                "Class",
            ],
        ):
            label(a, x0, y + 55, t, 8.4)
        lane(a, 237.7, y + 32, 29.8, mark, color, fc2, 9.45)
        arr(a, [(253, y + 32), (269.6, y + 32)], color, 1.1, 4)
        arr(a, [(53, 64), (62, 64), (62, y + 26), (75, y + 26)], ink, 0.74, 3.3)
        arr(a, [(52, 120), (69, 120), (69, y + 39), (75, y + 39)], sub, 0.82, 3.3, (0, (2.4, 1.55)))
        face(a, 271, y, 47, 64, fc, color, 0.62, 3)
        face(a, 322, y, 109, 64, light, rule, 0.52, 3)
        label(a, 294.5, y + 7, "Own set", 8.8, True)
        label(a, 376.5, y + 7, "Other sets of size two", 8.8, True)
        for k, xx in zip([543, *ks], [294.5, 341.7, 376.5, 411.3]):
            bag(a, k, xx - 9.3, y + 13, 18.6, rule)
            for u, v in enumerate(desc[k]["distinct"]):
                yy = y + 37.7 + 10 * u
                if v == mark:
                    face(a, xx - 13.1, yy - 4.65, 26.2, 9.3, fc2, color, 0.45, 2.7)
                label(a, xx, yy - 0.1, v, 8.55, v == mark, ink if v == mark else sub)
        label(a, 294.5, y + 58.1, "Match", 8.55, True, color)
        label(
            a, 376.5, y + 58.1, "In none of three" if not i else "In two of three", 8.7, True, color
        )
        arr(a, [(431.9, y + 32), (439.7, y + 32)], color, 0.93, 3.65)
        label(a, 474, y + 12, "Bag score", 9.35, True)
        label(a, 474, y + 26, f"{hit[i]} − {counts[i]}/{len(peers)}", 10.85, True, color)
        arr(a, [(474, y + 32), (474, y + 39)], color, 0.88, 3.3)
        face(a, 456, y + 40, 36, 17, fc2, color, 0.66, 8.5)
        label(a, 474, y + 48.3, str(exact[i]), 10.75, True)
    face(a, 1, 163, 512, 61, white, violet, 0.92, 5, (3.5, 2), 0.35)
    label(a, 257, 171, "(c) Choose one configuration from the training folds and refit it", 10.2, True)
    for j in range(4):
        for i in range(4):
            box(a, 7 + 5.5 * i, 189 + 5.5 * j, 4.6, 4.6,
                amber if i == j else sky, ochre if i == j else navy, lw=0.39)
    label(a, 48, 194, "Four", 8.75, True)
    label(a, 48, 205, "folds", 8.75, True)
    arr(a, [(62, 200), (72, 200)], ink, 0.9, 3.5)
    face(a, 73, 181, 83, 37, lime, leaf, 0.73, 3)
    label(a, 114.5, 189, "Sum bag scores", 9.15, True, leaf)
    label(a, 114.5, 200, "A, C: Coverage", 8.7)
    label(a, 114.5, 211, "B, D: WCA", 8.7)
    # The upper and lower branches are alternatives. Both reuse the same scores.
    path(a, [(156.8, 200), (163, 200)], ink, 0.8)
    for y in (187, 209):
        arr(a, [(163, 200), (163, y), (170, y)], ink, 0.83, 3.3)
    face(a, 171, 179.8, 144, 14.2, ice, navy, 0.73, 2.7)
    label(a, 243, 187, "A, B   First maximum", 9.3, True, navy)
    face(a, 171, 196.8, 144, 24, warm, ochre, 0.73, 2.7)
    label(a, 243, 203.7, "C, D   Within tolerance", 9.0, True)
    label(a, 243, 214.2, "Graph first, then depth, then index", 8.45)
    path(a, [(316, 187), (323, 187), (323, 209), (316, 209)], ink, 0.83)
    arr(a, [(323, 200), (331, 200)], ink, 0.86, 3.55)
    face(a, 332, 182, 79, 36, lav, violet, 0.7, 3)
    label(a, 371.5, 190, "Refit on all", 8.9, True)
    label(a, 371.5, 201, "training bags", 8.9, True)
    label(a, 371.5, 211, "and their sets", 8.6)
    arr(a, [(412, 200), (417, 200), (417, 180), (465, 180), (465, 187)], violet, 0.86, 3.65)
    bag(a, 363, 425, 185, 20, rule)
    arr(a, [(446, 195), (454, 195)], ink, 0.81, 3.2)
    poly(a, [(455, 187), (475, 190), (475, 200), (455, 203)], sage, leaf, 0.72)
    for j in [-1, 0, 1]:
        path(a, [(458, 195 + 4 * j), (471, 195 + 2 * j)], sub, 0.58)
    arr(a, [(476, 195), (483.5, 195)], ink, 0.86, 3.1)
    lane(a, 497, 195, 25, "deer", leaf, lime, 9.5)
    label(a, 435, 213, "New bag", 8.25)
    label(a, 497, 213, "Class", 8.25)
    audit["fig2"] = {
        "width_pt": TW,
        "validation_bag": 543,
        "selection": {"A": "coverage max", "B": "WCA max", "C": "coverage + priority", "D": "WCA + priority"},
        "peers": ks,
        "illustrative_predictions": pred,
        "sets": [own, *peers],
        "hits": hit,
        "frequency": freq,
        "contributions": adjusted,
        "note": "Annotations are observed. Models, fold assignments, bar heights and the new-bag prediction are schematic. Bag scores are calculated from the example.",
    }
    export(a, out / "selection")
