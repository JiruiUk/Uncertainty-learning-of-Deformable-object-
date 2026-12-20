# How much inclusion-volume information survives 16D compression?

20 December 2026 · [Registered design](volume-protocol.md) · [Tables and per-object predictions](../results/volume/) · [Independent verification](../results/volume/verification.json)

**The original surface measurements carry a deep volume signal. The frozen readout retains much of the signal usable by a linear decoder, but loses a measurable part.** At 20 mm top clearance after 12 presses, the dense decoder correctly ordered volumes in **76.15%** of comparisons versus **73.50%** for the frozen 16D decoder. The paired gain was **2.66 percentage points [1.55, 4.10]**. This satisfies both registered criteria for a positive compression loss and a difference inside ±5 points. Restoring every measured coordinate improved volume RMSE by just **0.054 cm³**. Neither readout recovered absolute size accurately across the full range.

The distinction is important for the [earlier background experiment](spatial.md#what-happens-if-the-true-background-is-known). That study asked an inverse model to infer both extent and contrast for a small hard inclusion versus a large softer one. Here the two specimens being scored share the same stiffness multiplier. Success on this easier question does not resolve that earlier ambiguity.

![Four displacement representations compared by depth, contact count, pair and fitting method](../results/volume/volume.png)

## What was measured

The [factorial archive](spatial.md) contains 384 positive objects on independent smooth backgrounds. At each of four lateral positions, three depths and four stiffness multipliers, the nominal inclusion occupies 1, 5 or 9 cm³ in one layer. Every position × depth × multiplier combination defines a cell with eight objects and all three sizes. Each size has two or three independently drawn backgrounds. We held out complete cells and used **only the displacement of one object at a time** to predict volume. A comparison is correct when the object with larger true volume has a larger predicted volume. Each of the three size pairs receives equal weight within a cell, and each cell receives equal weight. Chance is 50%. This measures relative ordering, not exact classification, localization or posterior calibration.

The test uses a common sequence of nominal 5 mm presses. IG and deployed inference remained frozen. The diagnostic decoders were fitted locally on existing Newton records. No new simulator runs, cluster access, model updates or action selection occurred. This is an archive reanalysis with the previous studies already exposed.

### Same cameras, same visible points, same noise

The [sensor audit](../results/volume/sensor.json) verified all 4,608 contact records. Recomputing the original clean 16D coefficients on each object's own mask gave zero maximum difference. For the comparison we retained only tracks visible on all positive objects for each action. This label-blind use of held-out visibility defines a shared sensor and excludes occlusion patterns as predictors. It retains 9,195 of 9,399 track observations (97.83%) across 12 presses, giving 18,390 displacement scalars versus 192 coefficients. “Dense” here covers these common points in the two views. No measurement of the hidden interior is available.

We used the archived 0.35 px Gaussian camera model, independent across views, axes and actions, with 20% spatial correlation and 10 mm correlation length. Let L be the Cholesky factor of the pixel covariance and W the original least-squares readout restricted to the common points. The readout in whitened coordinates is T = chol(WLLᵀWᵀ)⁻¹ WL. Its rows were orthonormal to 1.78 × 10⁻¹⁵ and its largest discrepancy from directly whitening the 16 coefficients was 8.53 × 10⁻¹⁴. The four probes use full whitened displacements, the T row space, its orthogonal complement and one seeded random 16D subspace per press. Orthogonality applies to sensor noise. The object signals in the two subspaces can be redundant.

### Decoder and uncertainty

We used four folds over complete cells. Each primary fit used 288 training objects across all depths. The predictors received no realized depth, position, contrast, background, force, probe travel, object ID or previous split. Ridge regression minimizes expected squared error including unit sensor noise after whitening. Its clean held-out scalar prediction has additive camera variance equal to the squared norm of the fitted coefficients. We integrated the independent test noises analytically when computing ordering probabilities and expected squared errors. This avoids treating camera samples as independent specimens.

Intervals are 95% paired percentile intervals from 10,000 resamples of entire cells within depth, conditional on the fitted models. The deep comparison has **16 cells and 128 independent backgrounds**. An alternative bootstrap resampling backgrounds within size and cell gave +2.66 pp [1.55, 3.87]. Neither interval includes retraining variability. For the association check, 1,999 synchronized within-cell permutations across all depths each refit the four decoders. The statistic is evaluated at 20 mm. This tests exchangeability throughout the factorial grid, not a null restricted to deep training data. The four individual p values were Holm-adjusted. The tests do not replace the paired comparison.

## How much is lost at depth?

[Summary](../results/volume/summary.csv) · [Paired intervals](../results/volume/paired.csv) · [Permutation checks](../results/volume/permutation.csv) · [Background resampling](../results/volume/within_background_boot.csv)

| At 20 mm, 12 presses | Correct order, % [95% CI] | Volume RMSE, cm³ | Holm p |
|---|---:|---:|---:|
| Dense | 76.15 [69.68, 82.49] | 3.002 | 0.002 |
| Frozen 16D | 73.50 [67.04, 79.89] | 3.056 | 0.002 |
| Discarded directions alone | 73.68 [68.07, 79.10] | 3.005 | 0.002 |
| Random 16D | 53.05 [49.54, 56.80] | 3.370 | 0.1755 |

The discarded directions beat the random projection by 20.63 pp [16.28, 24.80]. The frozen basis also beats it by 20.45 pp [15.34, 25.41]. Combining all coordinates improves over the discarded directions by 2.48 pp [0.26, 4.54]. Both components carry volume-related signal. Their individual scores cannot be added or converted to percentages of mutual information. A single random projection is a diagnostic control.

| Top clearance, 12 presses | Dense, % | Frozen 16D, % | Discarded, % | Dense − 16D, pp [95% CI] |
|---|---:|---:|---:|---:|
| 0 mm | 78.67 | 76.52 | 80.15 | +2.15 [0.77, 3.58] |
| 10 mm | 76.99 | 75.05 | 77.54 | +1.94 [0.70, 3.30] |
| 20 mm | 76.15 | 73.50 | 73.68 | +2.66 [1.55, 4.10] |
| All | 77.27 | 75.02 | 77.12 | +2.25 [1.50, 3.05] |

**The gap is larger early in the sequence.** At 20 mm the advantage is about six points after one or three presses. By the twelfth press the 16D readout has narrowed the gap. Each prefix shares a fixed action history, so this trend does not test an IG benefit.

| Presses at 20 mm | Dense, % | 16D, % | Discarded, % | Dense − 16D, pp [95% CI] | Dense / 16D RMSE, cm³ |
|---:|---:|---:|---:|---:|---:|
| 1 | 66.62 | 60.84 | 67.60 | +5.78 [3.99, 7.84] | 3.152 / 3.278 |
| 3 | 71.33 | 65.55 | 68.67 | +5.79 [3.56, 8.48] | 3.101 / 3.227 |
| 6 | 73.19 | 68.57 | 69.96 | +4.62 [3.14, 6.66] | 3.052 / 3.164 |
| 12 | 76.15 | 73.50 | 73.68 | +2.66 [1.55, 4.10] | 3.002 / 3.056 |

### A correct order can still hide large volume errors

| True volumes, 20 mm, 12 presses | Dense order, % | Frozen order, % | Dense − 16D, pp [95% CI] |
|---|---:|---:|---:|
| 1 versus 5 cm³ | 66.67 | 64.45 | +2.22 [1.29, 3.06] |
| 5 versus 9 cm³ | 77.48 | 74.29 | +3.19 [1.09, 5.45] |
| 1 versus 9 cm³ | 84.31 | 81.75 | +2.56 [0.91, 5.13] |

For true volumes of 1, 5 and 9 cm³, cell-balanced mean predictions from [the object scores](../results/volume/scores.csv) were **4.07, 4.90, 6.51 cm³** for dense and **4.20, 4.87, 6.25 cm³** for 16D. Both shrink the range toward the middle. A constant 5 cm³ predictor has balanced RMSE 3.266 cm³. The paired dense-minus-16D RMSE change was −0.054 cm³ [−0.114, −0.007]. The mean predictions are descriptive checks added after scoring.

### How sensitive is the conclusion to the test?

* **No additional camera noise at test time.** Scoring the same trained predictors on clean archived displacements gives 82.99% dense versus 77.89% compressed, a gap of 5.09 pp [3.12, 7.18]. This removes modeled camera noise only. Newton variation and background heterogeneity remain.
* **Matched model complexity.** At 12 presses the primary dense and 16D fits average 57.22 and 47.73 [effective degrees of freedom](../results/volume/degrees.csv). Matching both at 12 produces much lower absolute scores of 56.66% and 54.60%, with a gap of 2.06 pp [1.25, 3.09]. The discarded-only control scores 68.47%. A constrained fit can prioritize high-variance background modes and need not improve when given more coordinates.
* **Separate fit by depth.** Giving the depth group to select a specialized decoder trained on 96 other objects at that depth yields 79.32% versus 78.91%, a gap of 0.41 pp [−0.19, 0.99]. This changes the task and the training count. The estimated loss depends on decoding and how depth is handled.
* **Decoder-free check.** For 9 versus 1 cm³ we estimated the squared mean gap with off-diagonal cross-background dot products in each cell. At 20 mm the dense estimate is 255 [−951, 1,575], and the discarded component is 28 [−32, 96] in squared camera-noise units. With only two to three backgrounds per size these signed estimates are noisy. The discarded component is clearer at 0 mm (411 [158, 682]) and 10 mm (167 [43, 301]). The deep estimate cannot give a stable proportion of pure volume energy lost.

## Independent measurement check on the earlier trade-off

[Cross-repeat energies and repeat floors](../results/volume/repeat_control.csv) · [Archived size study](size.md)

Same-background pairs compare A, 4 cm³ at 16×, with B, 16 cm³ at 2×, at matched grid mean log modulus. For each background the two independent repeats give two A-minus-B displacements. Their whitened dot product estimates reproducible energy. Both readouts share the archived intersection of visible tracks per action and background. The dense and projected energies, raw values and repeat floors reproduce the archived results exactly.

| Top clearance, 12 presses | Dense cross energy | 16D cross energy | Discarded [95% CI] | 16D retained, % [95% CI] |
|---|---:|---:|---:|---:|
| 0 mm | 7,059.77 | 6,500.22 | 559.55 [500.50, 619.72] | 92.07 [91.74, 92.40] |
| 10 mm | 683.91 | 621.26 | 62.64 [57.57, 67.82] | 90.84 [90.15, 91.39] |
| 20 mm | 197.03 | 169.70 | 27.33 [22.23, 35.89] | 86.13 [82.84, 87.85] |

At depth the dense raw energy was 393.46 and the repeat floor was 196.43. After accounting for repeat variation, 27.33 units of the reproducible difference lie outside the 16D projection. **The 86.13% retention applies to the joint size–contrast change.** It cannot establish a retention percentage for volume alone. Shared simulator bias can survive cross-repeat differencing.

## Limits and decision

These comparisons reject a complete absence of volume signal in the measured surface displacements at the tested depths. They support a small, recoverable loss under the frozen projection. The remaining absolute error could arise from background or contrast ambiguity, finite training data, sensor noise or limitations of the decoder. The archive does not identify an irreducible physical observation limit. The nominal depths are top clearances, with some side clearances as small as 10 mm. Changing size also changes discrete geometry and integrated stiffness. The original archive split gives one size two replicates per cell and the other sizes three. Equal scoring weights and new folds address imbalance but cannot exclude acquisition-batch effects.

For the next decision, **keep the frozen readout as the baseline**. A more informative follow-up would vary volume alone on the same background with independent repeats, then vary contrast at matched volume. Compare noise-corrected volume directions inside and outside the existing basis at 1–3 and 12 contacts. This would test whether a compact basis targeted to volume is justified before retraining the inverse model. The [matched factorial study](factorial.md) now tests those directions.

## Recompute the comparison

```sh
python -m research.geometry volume
```

The CPU command reads [sensor.npz](../results/volume/sensor.npz), with the factorial labels and 384 × 384 inner-product matrices for four readouts at each of four press budgets. It refits the decoder on held-out cells, repeats the paired bootstrap and all 1,999 label permutations, and checks seven published tables. The independent [original audit](../results/volume/verification.json) used another ridge formulation and matched the paired interval within 1e-12.

The release includes the [projection](../research/geometry/volume_sensor.py), [decoder](../research/geometry/volume_decode.py) and [bootstrap](../research/geometry/volume_score.py) code. The stored inner products are sufficient for these fits. The full 4,608-contact pixel archive for this particular study is excluded. The [separate size study](size.md) includes its own 5,184 camera holds.
