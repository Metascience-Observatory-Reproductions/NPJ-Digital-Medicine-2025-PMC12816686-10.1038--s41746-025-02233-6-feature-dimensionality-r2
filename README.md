# Reproducing data in "Artificial intelligence-driven multivariate integration for pulmonary arterial pressure prediction in pulmonary hypertension" with a random number generator

**Summary**

- Twelve of the twenty plotted points of Figure 3 (page 4: ten-fold cross-validation R² against the number of retained features) equal the output of NumPy `np.random.seed(42)` followed by `0.87 + 0.127 * np.random.random_sample(12)`. They are the points for feature dimensions 9–20, in plotting order, using the first 12 draws of the stream.
- The largest difference between a plotted point and the generated value is 1.1e-05 in R² (about 0.0007 pt on the page), against the 1e-4 tolerance used here.
- The paper presents the curve as "the ten-fold cross-validation R² achieved by the XGBoost model at each corresponding dimensionality" and does not say that any value was generated.
- The first eight points (dimensions 1–8) are all at two-decimal values (−0.60, 0.27, 0.76, 0.82, 0.87, 0.93, 0.95, 0.97) and are not reproduced; the twelve points after them are not at two decimals.
- Of seeds 0–99,999 only seed 42 fits the twelve values (misfit 4.5e-05 of their range; the best other seed misses by 0.20).

## Paper

Yuxuan Zeng, Gonghao Ling, Haojie Zhang, Wei Cao, Xuan Zheng, Xiaoxian Deng, Lan Lan, Rongqing Sun, Xintian Liu, Lin Tian, Haibo Xu, Ziyu Wang, Gangcheng Zhang. "Artificial intelligence-driven multivariate integration for pulmonary arterial pressure prediction in pulmonary hypertension". *npj Digital Medicine* 2025 (published online 18 December 2025; volume 9, article 56). DOI: [10.1038/s41746-025-02233-6](https://doi.org/10.1038/s41746-025-02233-6). Europe PMC: [PMC12816686](https://europepmc.org/article/PMC/PMC12816686).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 3 (page 4) is a line plot with 20 circular markers. Its caption reads: "The relationship between XGBoost model performance and feature dimensionality. Here, the x-axis denotes the number of features retained according to the maximal MI criterion, while the y-axis displays the ten-fold cross-validation R² achieved by the XGBoost model at each corresponding dimensionality." (Results, "Feature reduction".) The text says: "we sequentially retained the top 20 features ranked by MI and evaluated the corresponding XGBoost performance, as shown in Fig. 3." The Methods state that "XGBoost was evaluated using ten-fold cross-validation". Data availability: "The data are not publicly available due to their containing information that could compromise the privacy of research participants. The code supporting this research is available at the GitHub repository: https://github.com/FlorianTseng/mPAP-Pred." The paper has no supplementary file, and no sentence mentions a seed, a simulation or generated values.

The figure is a vector graphic. `extract_figure_points.py` reads the marker centres from the PDF and converts them to axis units with the tick marks (the tick labels are glyph outlines, so their values 1.0, 0.5, 0.0, −0.5 and 5, 10, 15, 20 were read from the figure). The result is `NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv`; the extraction is good to about 1e-5 in R² (largest tick residual 1.1e-05).

## Finding

```python
import numpy as np

np.random.seed(42)
r2 = 0.87 + 0.127 * np.random.random_sample(12)   # R^2 plotted for feature dimensions 9..20
for dimension, value in zip(range(9, 21), r2):
    print(dimension, round(value, 4))
```

- Distribution: uniform on [0.87, 0.997), so R² = 0.87 + 0.127 u with u the legacy `random_sample` draw. A free least-squares fit gives 0.87000 + 0.12699 u.
- Stream positions: draws 0–11 (the very first draws after seeding), in plotting order, assigned to dimensions 9, 10, …, 20.
- No derived columns; the values are used unrounded.
- Dimensions 13 and 14 are plotted at the same height (R² 0.889816 for both). Draws 4 and 5 of seed 42 differ by 2.4e-05, which is 3.1e-06 after the map.
- The paper does not say these values were simulated.

Run `python replay.py`; it prints `12 of 12 plotted R^2 values (feature dimensions 9-20) reproduced within 0.0001.`

The "Generator details" table below, written automatically, gives the same stream in page coordinates (points) and reads "0 of 12": it requires agreement to 1e-8 pt, finer than the resolution of the vector figure (the extraction is good to about 0.001 pt). In axis units all 12 points agree within 1e-4 R² (0.0065 pt), and the largest difference is 1.1e-05.

## Published vs generated values

| Feature Dimension | stream position | published 10-Fold CV R² (read from the figure) | generated `0.87 + 0.127 u` | published − generated |
|---:|---:|---:|---:|---:|
| 9 | 0 | 0.9176 | 0.9176 | -6.60e-06 |
| 10 | 1 | 0.9907 | 0.9907 | -1.07e-05 |
| 11 | 2 | 0.9630 | 0.9630 | -8.23e-06 |
| 12 | 3 | 0.9460 | 0.9460 | -1.63e-06 |
| 13 | 4 | 0.8898 | 0.8898 | 1.63e-06 |
| 14 | 5 | 0.8898 | 0.8898 | 4.70e-06 |
| 15 | 6 | 0.8774 | 0.8774 | 5.38e-06 |
| 16 | 7 | 0.9800 | 0.9800 | -3.71e-07 |
| 17 | 8 | 0.9463 | 0.9463 | -5.61e-06 |
| 18 | 9 | 0.9599 | 0.9599 | -2.22e-06 |
| 19 | 10 | 0.8726 | 0.8726 | -2.23e-06 |
| 20 | 11 | 0.9932 | 0.9932 | -2.55e-06 |

Also in `compare.csv`. Dimensions 1–8 are not in this table because they are not reproduced.

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value; grey ring: not reproduced.

![Figure 3: 12 of 20 points reproduced](overlays/figure_3_overlay.png)

Figure 3 of Zeng et al. 2025 (CC BY-NC-ND 4.0), with markers added.

## Supporting observations

`python checks.py` prints:

1. 20 markers are read from page 4; the y axis is 64.99 pt per unit of R², so 1e-4 in R² is 0.0065 pt.
2. Dimensions 1–8 lie within 8e-06 of two-decimal values. Of dimensions 9–20, only dimension 16 (0.980004, draw 7 = 0.866) is within 2e-05 of a two-decimal value; the median distance is 2.5e-03.
3. The fit of dimensions 9–20 to the seed-42 draws has largest residual 5.4e-06 (1.1e-05 with the rounded constants 0.87 and 0.127). The values lie in [0.8726, 0.9932], inside the map's range.
4. Seeds 0–99,999, first 12 draws, free affine map: seed 42 misses by 4.5e-05 of the range of the values, the best other seed (8279) by 0.20, the median seed by 0.54.
5. Seed 42, 12-draw windows starting at any of the first 199,989 positions: position 0 misses by 4.5e-05, the best other start (109615) by 0.19. Dimensions 1–8 against 8-draw windows of the same stream: the best start misses by 0.10 of their range, which is chance level, so no position reproduces them.
6. Text against plot: "an R² exceeding 0.90 was already achieved with only 6 features" (plotted 0.93 at 6, 0.87 at 5). "When the number of retained features reached 8, the R² peaked at 0.97 (see Fig. 2c)": the plotted value at 8 is 0.97, but the plotted values at dimensions 10, 16 and 20 (0.991, 0.980, 0.993) are larger. The text names 10, 16 and 20 as "comparable performance". Figure 2c itself reads R² = 0.970 (read from the figure image).

## Not explained

- Dimensions 1–8 are not reproduced by any stream position we searched (check 5). That they are all at two decimals, while dimensions 9–20 are not, is unexplained; they may have been entered or rounded differently.
- Why a seed-42 stream with positions 0–11 would give dimensions 9–20 and not dimensions 1–12 is not known.
- The 12 matched points are plotted values read from a PDF. The underlying R² values behind the figure are not published (the data are not public), so only the plotted positions are compared.
- The screen tested 164 vector sequences of the PDF (all pages) and filed this single match; other figures (Fig. 2, 4–8) were not otherwise checked against the generator by hand.

## Open checks

- The authors' code (https://github.com/FlorianTseng/mPAP-Pred) was not downloaded, because only open-access material for this paper is fetched here. It may show how Figure 3 was produced, and whether a seed-42 draw appears in it.
- The patient data are not available, so the cross-validation R² values cannot be recomputed.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, PDF figures, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12816686.1/PMC12816686.1.pdf [page 4], y 'p4-fam22' | `np.random.seed(42)`, then `427.7672201545691 + -8.252714752873265 * np.random.random_sample(12)` | `rng(42)`, then `427.7672201545691 + -8.252714752873265 * rand(12, 1)` | 0–11 | 0 of 12 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `NPJ-Digital-Medicine-2025-PMC12816686-10.1038--s41746-025-02233-6-feature-dimensionality-r2.csv` | the 20 plotted points of Figure 3 read from the PDF (PDF coordinates and R²) |
| `axes.csv` | tick marks used to calibrate the axes |
| `extract_figure_points.py` | reads the points and ticks from `sources/<doi>.pdf` |
| `replay.py` | regenerates dimensions 9–20 with NumPy, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | published, generated and difference for each reproduced point |
| `checks.py` | supporting observations above |
| `make_overlays.py`, `overlays/` | the overlay figure |
| `requirements.txt` | `numpy`, `pymupdf`, `matplotlib` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.1038--s41746-025-02233-6.pdf (open access, not redistributed)
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Acknowledgements). "We would like to acknowledge the financial support from the Translational Medicine and Interdisciplinary Research Joint Fund of Zhongnan Hospital of Wuhan University (Grant No. ZNJC202235, No. ZNJC202424), the Hubei Provincial Key Technology Foundation of China (No. 2021ACA013), and the National Natural Science Foundation of China (No. 22327901). The numerical calculations in this work have been done on the supercomputing system in the Supercomputing Center of Wuhan University."
