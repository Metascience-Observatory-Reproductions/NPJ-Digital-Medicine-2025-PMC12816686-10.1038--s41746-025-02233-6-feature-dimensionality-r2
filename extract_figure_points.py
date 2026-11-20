"""Read the plotted points of Figure 3 (page 4) out of the article PDF.

Needs PyMuPDF and the article PDF saved as sources/10.1038--s41746-025-02233-6.pdf
(open access, not redistributed with this repository). Writes

  axes.csv   the tick marks used for the calibration: axis, PDF coordinate (pt), tick label
  NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv
             one row per plotted marker: feature dimension, PDF x and y (pt) and the R^2 read off the y axis

How it works: each marker of the line plot is a stroked circle (eight Bezier curves, about 4.9 pt
wide); its centre is the centre of its bounding box. The tick marks are the short black lines of
the frame (length about 4.3 pt) on the left edge and the bottom edge. The tick labels are drawn as
glyph outlines (there is no text layer), so their values were read from the figure: the y ticks,
from the top, are 1.0, 0.5, 0.0, -0.5; the x ticks, from the left, are 5, 10, 15, 20. A straight
line through the ticks converts PDF coordinates to axis units.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41746-025-02233-6.pdf"
OUT = HERE / "NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv"
AXES = HERE / "axes.csv"
PAGE = 4
Y_LABELS = [1.0, 0.5, 0.0, -0.5]      # y tick labels, top to bottom (read from the figure)
X_LABELS = [5, 10, 15, 20]            # x tick labels, left to right (read from the figure)
BOX = (84.0, 412.0, 287.5, 530.5)     # the plot frame on the page (x0, y0, x1, y1)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    markers, yticks, xticks = [], [], []
    for d in page.get_drawings(extended=True):
        r = d.get("rect")
        if r is None or d.get("type") not in ("s", "fs"):
            continue
        ops = [it[0] for it in d["items"]]
        inside = BOX[0] - 1 < r.x0 and r.x1 < BOX[2] + 1 and BOX[1] - 1 < r.y0 and r.y1 < BOX[3] + 1
        if not inside:
            continue
        if d["type"] == "s" and ops == ["c"] * 8 and 4 < r.width < 6:
            markers.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d["type"] == "fs" and ops == ["l"]:
            # major ticks are 4.27 pt long, minor ticks 2.44 pt
            if r.height == 0 and 4.2 < r.width < 4.3 and r.x0 < BOX[0] + 1:
                yticks.append(r.y0)
            if r.width == 0 and 4.2 < r.height < 4.3 and r.y1 > BOX[3] - 1:
                xticks.append(r.x0)
    yticks, xticks = sorted(yticks), sorted(xticks)
    if len(yticks) != 4 or len(xticks) != 4 or len(markers) != 20:
        sys.exit(f"unexpected page content: {len(yticks)} y ticks, {len(xticks)} x ticks, {len(markers)} markers")
    markers.sort()
    by, ay = np.polyfit(yticks, Y_LABELS, 1)
    bx, ax = np.polyfit(xticks, X_LABELS, 1)
    print(f"y: R2 = {ay:.6f} + {by:.8f} * y_pt (largest tick residual {np.abs(ay + by * np.array(yticks) - Y_LABELS).max():.1e})")
    print(f"x: dimension = {ax:.6f} + {bx:.8f} * x_pt (largest tick residual {np.abs(ax + bx * np.array(xticks) - X_LABELS).max():.1e})")
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "tick_pt", "tick_label"])
        for t, v in zip(yticks, Y_LABELS):
            w.writerow(["y", f"{t:.3f}", f"{v:g}"])
        for t, v in zip(xticks, X_LABELS):
            w.writerow(["x", f"{t:.3f}", f"{v:g}"])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Figure", "Feature Dimension", "x_pt", "y_pt", "10-Fold CV R2"])
        for x, y in markers:
            w.writerow(["Figure 3", int(round(ax + bx * x)), f"{x:.4f}", f"{y:.4f}", f"{ay + by * y:.6f}"])
    print(f"wrote {OUT.name}: {len(markers)} markers; wrote {AXES.name}")


if __name__ == "__main__":
    main()
