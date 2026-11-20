"""Regenerate the plotted R^2 values of Figure 3 (feature dimensions 9-20) with NumPy and compare them.

The published values are the plotted points read out of the article PDF by extract_figure_points.py
(file NPJ-...-feature-dimensionality-r2.csv). The recipe is

    np.random.seed(42); r2 = 0.87 + 0.127 * np.random.random_sample(12)      # dimensions 9..20

Writes compare.csv and exits non-zero unless every one of the 12 values agrees with the plotted
point within TOL (1e-4 in R^2, about 0.0065 pt on the page; the extraction itself is good to ~1e-5).
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv"
TOL = 1e-4          # allowed |published - generated| in R^2 units
FIRST_DIM = 9       # the first plotted point (feature dimension) that is drawn from the stream

rows = list(csv.DictReader(open(POINTS, encoding="utf-8")))
published = {int(r["Feature Dimension"]): float(r["10-Fold CV R2"]) for r in rows}

np.random.seed(42)
generated = 0.87 + 0.127 * np.random.random_sample(12)

out, ok = [], 0
for k, g in enumerate(generated):
    dim = FIRST_DIM + k
    g = float(g)
    p = published[dim]
    d = p - g
    ok += abs(d) <= TOL
    out.append({"Feature Dimension": dim, "stream_position": k, "published": repr(p), "generated": repr(g),
                "diff": "0" if d == 0 else f"{d:.2e}"})

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"largest |published - generated| = {max(abs(float(r['published']) - float(r['generated'])) for r in out):.2e} (R^2 units)")
print(f"{ok} of {len(out)} plotted R^2 values (feature dimensions 9-20) reproduced within {TOL:g}.")
sys.exit(0 if ok == len(out) else 1)
