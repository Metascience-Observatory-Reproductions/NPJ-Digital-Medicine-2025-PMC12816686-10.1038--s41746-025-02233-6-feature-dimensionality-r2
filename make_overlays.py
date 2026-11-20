"""Draw, on Figure 3 of the article PDF, which plotted points the replay reproduces.

Needs sources/10.1038--s41746-025-02233-6.pdf, the points CSV (extract_figure_points.py), axes.csv and
compare.csv (replay.py). Writes overlays/figure_3_overlay.png: left, the figure as published; right,
the same crop with a red ring on every point that replay.py reproduces, a black + at each generated
value (at the point's own x position, at the generated value's height) and a grey ring on every
point that is not reproduced.

Run:  python replay.py && python make_overlays.py
"""

import csv
from pathlib import Path

import fitz  # PyMuPDF
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41746-025-02233-6.pdf"
POINTS = HERE / "NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv"
TOL = 1e-4                       # same tolerance as replay.py (R^2 units)
CLIP = (40, 404, 296, 558)       # x0, y0, x1, y1 of the figure on page 4 (pt)
SCALE = 6                        # pixels per point

pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
cmp = {int(r["Feature Dimension"]): r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
ax_rows = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
yt = [(float(r["tick_pt"]), float(r["tick_label"])) for r in ax_rows if r["axis"] == "y"]
slope, icpt = np.polyfit([v for _, v in yt], [t for t, _ in yt], 1)      # y_pt = icpt + slope * R^2


def y_of(r2):
    return icpt + slope * r2


page = fitz.open(str(PDF))[3]
clip = fitz.Rect(*CLIP)
pix = page.get_pixmap(matrix=fitz.Matrix(SCALE, SCALE), clip=clip)
img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)


def px(x, y):
    return (x - CLIP[0]) * SCALE, (y - CLIP[1]) * SCALE


repro, other = [], []
for r in pts:
    d = int(r["Feature Dimension"])
    x, y = float(r["x_pt"]), float(r["y_pt"])
    c = cmp.get(d)
    if c is not None and abs(float(c["published"]) - float(c["generated"])) <= TOL:
        repro.append((d, x, y, float(c["generated"]), float(c["published"])))
    else:
        other.append((d, x, y))

fig, axs = plt.subplots(1, 2, figsize=(pix.width * 2 / 200 + 0.4, pix.height / 200 + 0.7), dpi=200)
for a in axs:
    a.imshow(img, interpolation="lanczos")
    a.axis("off")
axs[0].set_title("Figure 3 as published", fontsize=9)
axs[1].set_title(f"Figure 3: {len(repro)} of {len(pts)} points reproduced by NumPy seed(42), 0.87 + 0.127 u", fontsize=9)
b = axs[1]
for d, x, y in other:
    X, Y = px(x, y)
    b.add_patch(plt.Circle((X, Y), 4.6 * SCALE, fill=False, ec="#888888", lw=1.6))
for d, x, y, g, p in repro:
    X, Y = px(x, y)
    b.add_patch(plt.Circle((X, Y), 4.6 * SCALE, fill=False, ec="red", lw=1.6))
    gx, gy = px(x, y_of(g))
    b.plot([gx], [gy], marker="+", color="black", ms=11, mew=1.4)
if repro:
    xs = [px(x, 0)[0] for _, x, _, _, _ in repro]
    lab_x = np.mean(xs)
    b.text(lab_x, px(0, 462)[1], f"draws 0-{len(repro) - 1}\n(dimensions {repro[0][0]}-{repro[-1][0]})\n0.87 + 0.127 u",
           ha="center", va="top", fontsize=8, color="red",
           bbox=dict(fc="white", ec="red", lw=0.6, boxstyle="round,pad=0.3"))
worst = max(abs(p - g) for _, _, _, g, p in repro) if repro else 0
handles = [Line2D([], [], marker="o", mfc="none", mec="red", ls="", ms=9, label="published point reproduced"),
           Line2D([], [], marker="+", color="black", ls="", ms=9, label="generated value"),
           Line2D([], [], marker="o", mfc="none", mec="#888888", ls="", ms=9, label="not reproduced")]
b.legend(handles=handles, loc="upper center", bbox_to_anchor=(px(235, 0)[0], px(0, 492)[1]), bbox_transform=b.transData,
         fontsize=7, framealpha=0.95,
         title=f"largest |published - generated| = {worst:.1e} (R$^2$)", title_fontsize=7)
fig.tight_layout()
out = HERE / "overlays"
out.mkdir(exist_ok=True)
fig.savefig(out / "figure_3_overlay.png")
print(f"wrote overlays/figure_3_overlay.png: {len(repro)} of {len(pts)} points reproduced, largest difference {worst:.2e}")
