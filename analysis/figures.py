"""Recreate all five figures from the manuscript equations and archived measurements.

Run from any directory. Size and positions are in final print points. The artwork uses
the installed regular Times New Roman face, embedded in the PDF and live in the SVG.
"""

import csv
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
from contrasts import contrasts
RESULTS = Path(os.environ.get("SER_RESULTS", HERE.parent / "results"))
SOURCE = Path(os.environ.get("SER_ARTWORK", HERE.parent / "rendered"))
EDITABLE = SOURCE / "editable"
SOURCE.mkdir(exist_ok=True)
EDITABLE.mkdir(exist_ok=True)
WIDTH = 160 / 25.4 * 72  # Original drawing width in points.
BLUE = "#104FDB"
RED = "#EB430D"
TEAL = "#009E77"
INK = "#000000"
FONT = "Times New Roman"
candidate = Path(
    os.environ.get("TIMES_TTF", "/System/Library/Fonts/Supplemental/Times New Roman.ttf")
)
if candidate.is_file():
    font_manager.fontManager.addfont(str(candidate))
path = font_manager.findfont(
    font_manager.FontProperties(family=FONT, weight="normal", style="normal"),
    fallback_to_default=False,
)
if FT2Font(path).postscript_name != "TimesNewRomanPSMT":
    raise RuntimeError(
        "Install the regular Times New Roman font or set TIMES_TTF to its .ttf file."
    )

mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 9.6,
        "font.weight": "normal",
        "font.style": "normal",
        "axes.titlesize": 10,
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.67,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "dlf-ser-journal-v1",
        "text.parse_math": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "lines.solid_capstyle": "butt",
        "lines.solid_joinstyle": "round",
    }
)


def read(table):
    src = RESULTS / (table + ".csv")
    with src.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def canvas(h, w=WIDTH):
    f = plt.figure(figsize=(w / 72, h / 72), dpi=144)
    return f


def axes(f, x, y, w, h):
    """x and y are distances from the lower left paper corner."""
    fw, fh = f.get_size_inches() * 72
    return f.add_axes([x / fw, y / fh, w / fw, h / fh])


def sheet(f):
    w, h = f.get_size_inches() * 72
    a = axes(f, 0, 0, w, h)
    a.set(xlim=(0, w), ylim=(h, 0))
    a.axis("off")
    return a


def text(ax, x, y, s, size=9.6, ha="center", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va="center", color=INK, **kw)


def subtitle(f, x, s):
    w, h = f.get_size_inches() * 72
    return f.text(x / w, 7.4 / h, s, fontsize=10.5, va="center", ha="center", color=INK)


def save(f, name):
    # Validate text in the drawing before serializing. This includes tick/legend entries.
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    for artist in f.findobj(match=Text):
        if not (artist.get_visible() and artist.get_text()):
            continue
        assert artist.get_fontfamily() == [FONT] and artist.get_fontweight() == "normal"
        assert artist.get_fontstyle() == "normal" and mpl.colors.to_hex(artist.get_color()) == INK
        if not artist.axes or artist.axes.axison or artist in artist.axes.texts:
            box = artist.get_window_extent(renderer)
            assert (
                box.x0 >= -1
                and box.y0 >= -1
                and box.x1 <= f.bbox.x1 + 1
                and box.y1 <= f.bbox.y1 + 1
            ), (name, artist, box)
    for ax in f.axes:
        assert not any(line.get_visible() for line in [*ax.get_xgridlines(), *ax.get_ygridlines()])
        assert ax.get_facecolor() == (1.0, 1.0, 1.0, 1.0)
    f.savefig(
        SOURCE / (name + ".pdf"), metadata={"CreationDate": None, "Creator": "DLF-SER figures"}
    )
    f.savefig(EDITABLE / (name + ".svg"), metadata={"Date": None, "Creator": "DLF-SER figures"})
    plt.close(f)
    print("Wrote", name)


def stroke(ax, pts, width=0.7, c=INK):
    x, y = zip(*pts)
    ax.plot(x, y, color=c, lw=width, solid_joinstyle="miter", clip_on=False)


def design():
    """Show acoustic scoring and the two nested class-count constraints."""
    u = WIDTH / 1400
    top, bottom = 16, 666
    f = canvas((bottom - top) * u)
    a = sheet(f)
    a.set(xlim=(0, 1400), ylim=(bottom, top))
    palette = {
        "violet": ("#DCD6EB", "#ECE8F4", "#77708E"),
        "gold": ("#FFECB0", "#FFF5D5", "#948768"),
        "gray": ("#F2F2F3", "#FAFAFA", "#646467"),
    }
    flow = "#24242A"
    border = "#595564"

    def label(x, y, s, sz=23.5, **kw):
        return text(a, x, y, s, sz * u, **kw)

    def line(pts, sw=1.5, color=flow, **kw):
        x, y = zip(*pts)
        a.plot(x, y, lw=sw * u, c=color, **kw)

    def wire(*pts):
        end = np.array(pts[-1], float)
        direction = end - pts[-2]
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        b = end - 8.0 * direction
        line([*pts[:-1], b], 1.7)
        a.add_patch(
            Polygon([end, b - 3.9 * normal, b + 3.9 * normal], color=flow, lw=0, zorder=2.1)
        )

    def box(x, y, w, h, fc="white", ec=border, sw=1.1, r=0, **kw):
        if r:
            patch = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=fc,
                ec=ec,
                lw=sw * u,
                **kw,
            )
        else:
            patch = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=sw * u, **kw)
        a.add_patch(patch)
        return patch

    def dot(x, y, r, fc="white", ec=flow, sw=1.05):
        a.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=sw * u, zorder=2.4))

    def curve(vertices, codes, col=flow, sw=1.0):
        a.add_patch(PathPatch(MplPath(vertices, codes), fc="none", ec=col, lw=u * sw, zorder=2))

    def tile(x, y, w, h, family, d=2.5):
        fc, light, edge = palette[family]
        if d:
            a.add_patch(
                Polygon(
                    [
                        (x, y),
                        (x + d, y - d),
                        (x + w + d, y - d),
                        (x + w + d, y + h - d),
                        (x + w, y + h),
                    ],
                    fc=light,
                    ec=edge,
                    lw=1.0 * u,
                )
            )
            line([(x + w, y), (x + w + d, y - d)], 0.9, edge)
        box(x, y, w, h, fc, edge, 1.2)

    def padlock(x, y):
        pts = [
            (x + 2, y + 8),
            (x + 2, y + 4),
            (x + 2, y - 1),
            (x + 9, y - 1),
            (x + 9, y + 4),
            (x + 9, y + 8),
        ]
        curve(pts, [1, 2, 4, 4, 4, 2], sw=1.9)
        box(x, y + 7, 11, 11, flow, flow, 0.8, 1)
        dot(x + 5.5, y + 11, 1.35, "white", "none", 0)
        line([(x + 5.5, y + 11), (x + 5.5, y + 15)], 1.25, "white")

    def block(x, y, family, kind="linear"):
        _, lt, edge = palette[family]
        tile(x, y - 32, 40, 64, family)
        if kind == "gate":
            label(x + 20, y, "α", 32)
        elif kind == "attention":
            for l, r in [(8, 20), (20, 32), (8, 32)]:
                curve(
                    [(x + l, y - 16), (x + (l + r) / 2, y - 28), (x + r, y - 16)],
                    [1, 3, 3],
                    edge,
                    1.0,
                )
            for j in [8, 20, 32]:
                dot(x + j, y - 14, 2.4, lt, edge, 0.95)
            for dy in [-1, 14]:
                box(x + 7, y + dy, 26, 7, lt, edge, 0.94)
        else:
            for dy in [-14, 0, 14]:
                line([(x + 8, y + dy), (x + 32, y + dy)], 1.1, edge)

    def tensor(x, y, w):
        for i in range(8):
            fc = palette["violet" if i < 4 else "gold"][0]
            box(x + w * i / 8, y - 32, w / 8, 64, fc, border, 0.86)
        box(x, y - 32, w, 64, "none", border, 1.2)

    def wordbox(x, y, w, s, fill="white"):
        box(x, y - 23, w, 46, fill, "#646467", 1.3, 3)
        label(x + w / 2, y, s, 23)

    # Preserve the pair of equal branch envelopes.
    for y, title in [(31, "Temporal branch"), (237, "Statistical branch")]:
        box(422, y, 548, 187, "white", "#AAA7B7", 1.15, 6, ls=(0, (4.6, 3.2)))
        label(696, y + 20, title, 27)
    # Schematic input and the two stacks of four tapped layers.
    waveform = [
        2,
        6,
        10,
        5,
        12,
        17,
        9,
        21,
        28,
        18,
        34,
        39,
        30,
        20,
        15,
        25,
        32,
        20,
        13,
        10,
        15,
        23,
        18,
        12,
        7,
        15,
        19,
        12,
        6,
        9,
        12,
        8,
        5,
        8,
        6,
        3,
        5,
        4,
        2,
        1,
    ]
    for x, amp in zip(np.linspace(16, 91, len(waveform)), waveform):
        line([(x, 239 - 0.75 * amp), (x, 239 + 0.75 * amp)], 1.02, INK)
    label(54, 287, "Speech")
    line([(92, 239), (114, 239)], 1.7)
    dot(114, 239, 2.05, flow, flow, 0)
    for y, model, family, ids in [
        (92, "Whisper-large-v3", "violet", [8, 16, 24, 32]),
        (286, "WavLM-large", "gold", [6, 12, 18, 24]),
    ]:
        mid = y + 50
        wire((114, 239), (114, mid), (133, mid))
        fc, light, edge = palette[family]
        for off in [15, 10, 5, 0]:
            box(134 + off, y - off, 196, 100, light if off else fc, edge, 1.08 if off else 1.44, 3)
        label(232, y + 35, model, 23.5)
        padlock(313, y + 2)
        for i, layer in enumerate(ids):
            x = 168 + i * 43
            box(x - 16, y + 53, 32, 12, light, edge, 1.05)
            label(x, y + 83, str(layer), 22.8)
        wire((347, mid), (377, mid), (377, 202 if y == 92 else 276))
    padlock(145, 403)
    label(165, 413, "Frozen encoders", 22.7, ha="left")
    for j in range(8):
        col = "violet" if j < 4 else "gold"
        tile(361, 204 + 9 * j, 32, 6, col, 0)
    line([(394, 239), (408, 239)], 1.7)
    dot(408, 239, 2.1, flow, flow, 0)
    wire((408, 239), (408, 142), (444, 142))
    wire((408, 239), (408, 336), (441, 336))
    # Independent temporal projections and the shared projection of unpooled moments.
    for i in range(8):
        family = "violet" if i < 4 else "gold"
        fc, _, edge = palette[family]
        y = 111 + i * 8.3
        for j in range(4):
            box(446 + 11 * j, y, 9, 6, fc, edge, 0.86)
        line([(488, y + 3), (506, y + 3)], 1.0, border)
        box(506, y, 10, 6, fc, edge, 0.9)
        line([(516, y + 3), (528, y + 3), (543, 142)], 1.0, border)
        for x in [446, 480]:
            box(x, 305 + i * 8.2, 20, 5.6, fc, edge, 0.92)
    tensor(544, 142, 56)
    label(525, 85, "Layer fusion")
    label(490, 196, "32 tokens")
    wire((602, 142), (658, 142))
    block(660, 142, "gray", "gate")
    label(680, 196, "Partial norm.")
    wire((704, 142), (768, 142))
    label(830, 85, "Transformer × 2")
    label(943, 196, "CLS", 22.6)
    label(477, 286, "Mean, SD", 22.3)
    label(624, 286, "Shared projection", 22.3)
    for x, sgn, symbol in [(442, 1, "μ"), (505, -1, "σ")]:
        line([(x + 4 * sgn, 302), (x, 302), (x, 370), (x + 4 * sgn, 370)], 1.05)
        label(x + 14 * sgn, 398, symbol, 24)
    wire((507, 336), (584, 336))
    block(586, 336, "gray")
    wire((630, 336), (658, 336))
    tensor(660, 336, 40)
    wire((702, 336), (768, 336))
    label(830, 286, "MLP")
    for y, c, kind, out in [(142, "violet", "attention", 221), (336, "gold", "linear", 257)]:
        block(770, y, c, kind)
        block(850, y, c, kind)
        tile(936, y - 16, 16, 32, c)
        wire((814, y), (848, y))
        wire((894, y), (934, y))
        wire((956, y), (988, y), (988, out), (1012, out))
    for i, c in enumerate(("violet", "gold")):
        tile(1014, 203 + 36 * i, 24, 36, c, 0)
    # Independent decision from the normalized scores.
    wire((1040, 239), (1060, 239))
    block(1062, 239, "gray")
    label(1082, 188, "Fusion")
    wire((1106, 239), (1123, 239))
    wordbox(1125, 239, 107, "Classifier", palette["gray"][0])
    wire((1233, 239), (1250, 239))
    tile(1252, 223, 16, 32, "gray")
    label(1260, 283, "Scores", 22)
    wire((1272, 239), (1296, 239))
    label(1284, 188, "argmax", 22)
    wordbox(1298, 239, 84, "Label")
    label(700, 458, "(a) Dual-encoder acoustic model", 31)

    # The left group has 300 rows and six possible labels with 50 slots each.
    label(96, 502, "300 takes", 23.6)
    label(350, 502, "50 slots per class", 23.6)
    label(602, 502, "Labels", 23.6)
    box(223, 524, 254, 83, palette["gray"][0], palette["gray"][2], 1.2, 3)
    for i in range(6):
        yy = 533 + 13*i
        box(58, yy - 4, 76, 8, palette["gray"][0], palette["gray"][2], 1)
        for j in range(10):
            fc, _, edge = palette["violet" if j % 2 == 0 else "gold"]
            box(233 + j*24, yy-4, 18, 8, fc, edge, 1.0)
        box(573, yy-4, 58, 8, palette["gray"][0], palette["gray"][2], 1)
    wire((136, 565.5), (221, 565.5))
    wire((479, 565.5), (571, 565.5))
    label(350, 642, "(b) Speaker-level assignment", 31)
    label(812, 502, "Six takes", 23.6)
    label(1064, 502, "One-to-one assignment", 23.6)
    label(1324, 502, "Labels", 23.6)
    order = [2, 0, 5, 3, 1, 4]  # Schematic permutation.
    assert sorted(order) == list(range(6))
    box(951, 524, 226, 83, palette["gray"][0], palette["gray"][2], 1.2, 3)
    for i, j in enumerate(order):
        yy = 533 + i * 13
        box(774, yy - 4, 76, 8, palette["gray"][0], palette["gray"][2], 1.0)
        line([(980, yy), (1148, 533 + j * 13)], 1.1, border)
        dot(974, yy, 5.2, palette["violet"][0])
        dot(1154, yy, 5.2, palette["gold"][0])
        box(1295, yy - 4, 58, 8, palette["gray"][0], palette["gray"][2], 1.0)
    wire((852, 565.5), (949, 565.5))
    wire((1179, 565.5), (1293, 565.5))
    label(1050, 642, "(c) Prompt-level assignment", 31)
    save(f, "design")


def layers():
    # A zero baseline makes bar lengths proportional to recall.
    rows = read("layer_probe")
    assert [r["variant"] for r in rows] == ["L8", "L16", "L24", "L32", "all"]
    means = [float(r["uar_mean"]) * 100 for r in rows]
    f = canvas(128, WIDTH * 0.54)
    a = axes(f, 35, 28, 206, 97)
    a.set(xlim=(-0.55, 4.55), ylim=(0, 111), yticks=[0, 20, 40, 60, 80, 100])
    a.set_xticks(range(5), ["8", "16", "24", "32", "All"])
    a.set_ylabel("UAR (%)", labelpad=2.9)
    a.set_xlabel("Whisper layer", labelpad=2.35)
    a.tick_params(axis="x", length=0, pad=3.2)
    a.spines["left"].set_bounds(0, 100)
    a.bar(range(5), means, width=0.61, color=[BLUE] * 4 + [RED], linewidth=0)
    for i, val in enumerate(means):
        text(a, i, val + 7.0, f"{val:.2f}", 9.7)
    save(f, "layers")


def symbol(marker, col, ms):
    return {
        "marker": marker,
        "markersize": ms,
        "markeredgecolor": col,
        "markerfacecolor": col,
        "markeredgewidth": 0.48,
    }


METHODS = [
    ("independent", "Independent", symbol("o", BLUE, 5.5)),
    ("counts", "Speaker counts", symbol("D", TEAL, 5.4)),
    ("prompt", "Prompt counts", symbol("^", RED, 6.6)),
]


def speakers():
    rows = [r for r in read("decoding") if r["run"] == "fused_all_warp"]
    f = canvas(217)
    f.legend(
        handles=[Line2D([], [], ls="none", label=title, **sym) for _, title, sym in METHODS],
        loc="upper center",
        bbox_to_anchor=(0.50, 1.0),
        ncol=3,
        columnspacing=2.45,
        handletextpad=0.55,
        handlelength=0.82,
        borderaxespad=0.05,
    )
    for j, (x, w, d, ticks, lim, sub) in enumerate(
        [
            (35.5, 196, "BodEMODB", range(75, 101, 5), (72.5, 104.5), "(a) BodEMODB"),
            (266, 184, "CASIA", range(40, 101, 10), (35, 107), "(b) CASIA"),
        ]
    ):
        data = sorted((v for v in rows if v["corpus"] == d), key=lambda v: int(v["fold"]))
        n = len(data)
        assert n == [10, 4][j]
        a = axes(f, x, 43, w, 148)
        a.set(
            xlim=lim,
            ylim=(n - 0.15, -0.7),
            xticks=list(ticks),
            yticks=range(n),
            yticklabels=[f"{int(v['fold']) + 1:02}" for v in data],
        )
        a.set_xlabel("UAR (%)", labelpad=2.0)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0, pad=2.3)
        if j == 0:
            a.set_ylabel("Held-out speaker", labelpad=3)
        for i, row in enumerate(data):
            vals = [float(row[k]) for k, _, _ in METHODS]
            v0, v1, v2 = vals
            # Offset values less than one percentage point apart.
            close = abs(v1 - v0) < 1
            shift = [-0.29, 0.29, 0] if close else [0, 0, 0]
            if close:
                a.plot([v0, v1], [i + shift[0], i + shift[1]], color=INK, lw=0.6, zorder=1)
            a.plot([(v0 + v1) / 2 if close else min(vals), v2], [i, i], color=INK, lw=0.6, zorder=1)
            for v, dy, (_, _, sym) in zip(vals, shift, METHODS):
                a.plot(v, i + dy, ls="none", **sym, zorder=2)
            for v, pos, delta, ha in [(v0, min(v0, v1), -5.25, "right"), (v2, v2, 5.05, "left")]:
                a.annotate(
                    f"{v:.1f}",
                    (pos, i),
                    xytext=(delta, 0),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=8.8,
                )
        subtitle(f, x + w / 2, sub)
    save(f, "speakers")


def stress():
    sub, pen = read("subsets"), read("relax")
    corpora = [("BodEMODB", BLUE, "o", 5.45), ("CASIA", RED, "^", 6.4)]
    f = canvas(181)
    f.legend(
        handles=[
            Line2D([], [], lw=1.6, color=c, **symbol(m, c, ms), label=d) for d, c, m, ms in corpora
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 1.01),
        ncol=2,
        columnspacing=2.8,
        handletextpad=0.55,
        handlelength=2.0,
        borderaxespad=0.0,
    )
    for j, (left, title) in enumerate(
        [(35, "(a) Missing takes"), (178.5, "(b) Intact groups"), (322, "(c) Shuffled groups")]
    ):
        w = 128
        a = axes(f, left, 43, w, 112)
        a.set(xlim=(0.74, 7.66), ylim=(45, 102), yticks=range(50, 101, 10))
        a.set_xticks(range(1, 7), list("123456") if j == 0 else ["1", "2", "4", "8", "16", "∞"])
        if j:
            # Keep the infinity glyph legible at the size of numerals.
            a.get_xticklabels()[-1].set_fontsize(11.2)
        a.set_xlabel("Takes retained" if not j else "Penalty factor r")
        a.xaxis.set_label_coords(0.5, -0.15)
        if not j:
            a.set_ylabel("UAR (%)", labelpad=2.7)
        else:
            a.tick_params(axis="y", labelleft=False)
        for d, c, m, ms in corpora:
            if j == 0:
                scores = [
                    mean(float(r["uar"]) for r in sub if r["corpus"] == d and int(r["m"]) == k)
                    for k in range(1, 7)
                ]
            else:
                scores = [
                    mean(
                        float(r["uar"])
                        for r in pen
                        if r["corpus"] == d
                        and (r["grouping"] == "intact") == (j == 1)
                        and r["factor"] == k
                    )
                    for k in ("1", "2", "4", "8", "16", "hard")
                ]
            n = 5 if j else 6
            a.plot(range(1, n + 1), scores[:n], lw=1.55, color=c, **symbol(m, c, ms))
            if j:
                a.plot(6, scores[-1], ls="none", **symbol(m, c, ms))
            val = Decimal(str(round(scores[-1], 6))).quantize(
                Decimal(".01"), rounding=ROUND_HALF_UP
            )
            a.annotate(
                str(val),
                (6, scores[-1]),
                xytext=(5.1, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9.0,
            )
        subtitle(f, left + w / 2, title)
    save(f, "stress")


def scale():
    """Compare paired feature effects in the same sets of held-out recordings."""
    series = list(contrasts("CASIA", RESULTS))
    f = canvas(190)
    left = axes(f, 34, 45, 183, 117)
    right = axes(f, 270, 45, 179, 117)
    xx = np.arange(7)
    left.set(ylim=(49, 88), yticks=[50, 60, 70, 80])
    right.set(ylim=(-13, 13), yticks=[-12, -6, 0, 6, 12])
    for ax in (left, right):
        ax.set_xticks(xx, ["Ind.", "50", "25", "10", "5", "2", "1"])
        ax.set_xlim(-.48, 6.48)
        ax.set_xlabel("Prompts per block")
        ax.xaxis.set_label_coords(.5, -.155)
    left.set_ylabel("UAR (%)", labelpad=1.9)
    right.set_ylabel("Change in UAR (pp)", labelpad=1.9)
    for name, title, color, marker in [("temporal", "Without moments", BLUE, "o"),
                                       ("dual", "With moments", RED, "^")]:
        y = [s[name] for s in series]
        left.plot(xx[1:], y[1:], lw=1.55, color=color)
        left.plot(xx, y, ls="none", **symbol(marker, color, 6.0))
    handles = [Line2D([], [], color=c, lw=1.5, **symbol(m,c,6), label=label)
               for m,c,label in [("o",BLUE,"Without moments"),("^",RED,"With moments")]]
    left.legend(handles=handles, ncols=2, loc="lower center", bbox_to_anchor=(.49,1.025),
                handletextpad=.34, columnspacing=.9, handlelength=1.25, borderaxespad=0, fontsize=9.15)
    for i, r in enumerate(series):
        for v in [r["low"], r["high"]]:
            right.plot([i-.115, i+.115], [v, v], lw=1.0, color=INK)
        right.plot([i,i], [r["low"],r["high"]], color=INK, lw=1)
    right.plot(xx, [r["effect"] for r in series], ls="none", **symbol("D",TEAL,6.3))
    right.legend(handles=[Line2D([], [], ls="none", **symbol("D", TEAL,6.3), label="Mean"),
                          Line2D([], [], lw=1, color=INK, marker="|", markersize=6,
                                 markevery=[0,2], label="Speaker range")],
                 loc="lower center", bbox_to_anchor=(.49,1.025), ncols=2, handlelength=1.55,
                 handletextpad=.4, columnspacing=1.2, borderaxespad=0, fontsize=9.15)
    subtitle(f, 125.5, "(a) CASIA model scores")
    subtitle(f, 359.5, "(b) Effect of adding moments")
    save(f, "scale")


if __name__ == "__main__":
    design()
    layers()
    speakers()
    scale()
    stress()
