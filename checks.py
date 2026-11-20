"""Consistency checks on the plotted values of Figure 3 that need no generator beyond NumPy's seed(42)
(except checks 4 and 5, which run NumPy's generator to look at neighbouring seeds and stream positions)."""

import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
POINTS = HERE / "NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv"
rows = list(csv.DictReader(open(POINTS, encoding="utf-8")))
dim = np.array([int(r["Feature Dimension"]) for r in rows])
ypt = np.array([float(r["y_pt"]) for r in rows])
r2 = np.array([float(r["10-Fold CV R2"]) for r in rows])
PT_PER_R2 = abs(np.polyfit(r2, ypt, 1)[0])          # page points per unit of R^2
print(f"1. {len(rows)} markers read from page 4 (feature dimensions {dim.min()}-{dim.max()}); "
      f"the y axis is {PT_PER_R2:.2f} pt per unit of R^2, so 1e-4 in R^2 is {1e-4 * PT_PER_R2:.4f} pt.")

# 2. rounding pattern
dist = np.abs(r2 - np.round(r2, 2))
print("2. Distance of each plotted R^2 to the nearest two-decimal value:")
print(f"   dimensions 1-8:  largest {dist[:8].max():.1e}  ->  {', '.join(f'{v:.2f}' for v in r2[:8])}")
print(f"   dimensions 9-20: smallest {dist[8:].min():.1e}, median {np.median(dist[8:]):.1e}; "
      f"{int((dist[8:] < 2e-5).sum())} of 12 lie within 2e-5 of a two-decimal value")

# 3. affine fit of the 12 values to the seed-42 draws
np.random.seed(42)
u = np.random.random_sample(12)
b, a = np.polyfit(u, r2[8:], 1)
res = r2[8:] - (a + b * u)
print(f"3. Least-squares fit of dimensions 9-20 to the first 12 seed-42 draws: R^2 = {a:.5f} + {b:.5f} u, "
      f"largest residual {np.abs(res).max():.1e}; fixing 0.87 + 0.127 u gives {np.abs(r2[8:] - (0.87 + 0.127 * u)).max():.1e}.")
print(f"   the values lie in [{r2[8:].min():.4f}, {r2[8:].max():.4f}], the map's range is [0.87, 0.997).")
print(f"   dimensions 13 and 14 differ by {abs(r2[12] - r2[13]):.1e} in R^2; draws 4 and 5 differ by "
      f"{abs(u[4] - u[5]):.1e} ({0.127 * abs(u[4] - u[5]):.1e} after the map).")


def best_fit_resid(windows, y):
    """Largest residual of an affine fit of y to each window of draws, as a fraction of the range of y."""
    wc = windows - windows.mean(axis=1, keepdims=True)
    yc = y - y.mean()
    slope = (wc @ yc) / (wc * wc).sum(axis=1)
    resid = yc[None, :] - slope[:, None] * wc
    return np.abs(resid).max(axis=1) / (y.max() - y.min())


# 4. other seeds, same 12 positions
y12 = r2[8:]
seeds = np.arange(100000)
w = np.array([np.random.RandomState(int(s)).random_sample(12) for s in seeds])
rel = best_fit_resid(w, y12)
order = np.argsort(rel)
print(f"4. Seeds 0-{seeds[-1]}, first 12 draws, free affine map: seed 42 misses by {rel[42]:.1e} of the range; "
      f"the best other seed is {int(seeds[order[1]])} with {rel[order[1]]:.1e}; median {np.median(rel):.2f}.")

# 5. other stream positions of seed 42, and the first 8 points against the stream
stream = np.random.RandomState(42).random_sample(200000)
rel_pos = best_fit_resid(sliding_window_view(stream, 12), y12)
o = np.argsort(rel_pos)
print(f"5. Seed 42, 12-draw windows starting at 0-{len(rel_pos) - 1}: position 0 misses by {rel_pos[0]:.1e}; "
      f"best other start is {int(o[1])} with {rel_pos[o[1]]:.1e}.")
rel8 = best_fit_resid(sliding_window_view(stream, 8), r2[:8])
print(f"   dimensions 1-8 against 8-draw windows of the same stream: best start {int(rel8.argmin())} misses by {rel8.min():.1e} "
      f"of their range (a chance level for 8 points); no start reproduces them.")

# 6. the text against the plot
print("6. Text versus plot (Results, 'Feature reduction'):")
print(f"   'an R2 exceeding 0.90 was already achieved with only 6 features': plotted R^2 at 6 = {r2[5]:.2f}, at 5 = {r2[4]:.2f}.")
print(f"   'When the number of retained features reached 8, the R2 peaked at 0.97': plotted R^2 at 8 = {r2[7]:.2f}; "
      f"dimensions with a larger plotted value: {', '.join(str(d) for d in dim[r2 > r2[7] + 1e-4])}; "
      f"largest value {r2.max():.4f} at dimension {dim[r2.argmax()]}.")
print(f"   'comparable performance can be maintained at dimensionalities of 10, 16, and 20': plotted {r2[9]:.3f}, {r2[15]:.3f}, {r2[19]:.3f}.")
