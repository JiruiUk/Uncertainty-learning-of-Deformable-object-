# What can reaction force tell us about an inclusion?

20 December 2026 · [Overview and reproduction](../../../docs/elasticity.md)

**Force carries some local signal after controlling for true overall stiffness. Much of that signal overlaps with the existing displacement and indentation measurements.** After 12 common contacts, adding force reduced held-out squared error by 13.38% for volume, 8.88% for regional contrast and 3.32% for 3D centroid. With overall stiffness, projected displacement and measured travel already available, none of those three gains met the registered criteria. Without true stiffness, adding force to the two measured inputs also produced no clear improvement.

This result supports using force primarily for the **overall scale** in the current pipeline. The scalar measurement helps predict local attributes under a restricted comparison. It does not establish unique reconstruction of a hard region.

![Held-out error reduction from adding force at four matched contact budgets](figure.png)

## What the comparison holds fixed

All 512 archived gravity-bonded Newton objects followed the same common schedule of 12 different 5 mm commands. No action was reselected. H, IG, SMC, the prior, likelihood, and thresholds were unchanged. There were no new physics runs. The [previous Bayesian study](../scale/README.md) used these materials and sensors, so this is a retrospective diagnostic. It does not reassess the calibration of that posterior. Its cross-device AP reproduction failure remains recorded.

* **S** is true mean log stiffness over the 216 cells. With x = log(E / 10 kPa), the target scale is the spatial average of x. Both sides of every S comparison know that same value. In each fitting split we subtract a cubic trend in S from both the force vector and target, and restore the target trend for evaluation. The baseline can also learn from S. This is an oracle test. Partialing out S statistically cannot simulate a controlled change of material scale.
* **Z** is the stored 16D displacement at each contact. **P** is realized indentation relative to the settled surface. **F** is the world-frame three-axis reaction averaged over four hold frames. We used the same 0.02 N per-axis and 0.05 mm readout draws as in the joint study. The values describe a noise scenario. The hardware has not been characterized.
* **SP** controls scale and indentation. **SZP** additionally controls projected displacement. **ZP** uses sensor inputs only, adding raw force without access to true scale. Travel responds to material properties, so these comparisons hold different amounts of mechanical information fixed.
* Centroid is the mean nominal XYZ of occupied cells, including disconnected regions. Volume counts 1 cm³ reference cells. Contrast is mean log E inside the mask minus mean log E outside it. The continuous-label models are trained and evaluated on all 356 positives, including detection misses. This explicitly assumes presence for those tasks. Only nine inclusions avoid all external faces. Presence AUC uses all 512 objects.

We used eight outer folds and four inner folds with all 256 original object pairs intact. A separate kernel ridge choice was made per target, with a single joint XYZ loss. The force models could choose zero weight, preserving the no-force option. Model selection, detrending and normalization were restricted to training observations. Predictions were [sealed](seal.json) before aggregate evaluation. We resampled intact pairs 10,000 times, recomputing the denominators. Intervals condition on the fitted folds and omit refitting variation.

## Six registered comparisons at 12 contacts

Gain is 100 × (1 − SSE with force / SSE without force). Percentages refer to **squared error**, not to RMSE reduction, variance explained in the full population, or mutual information. The intervals below are Bonferroni-adjusted 99.167% percentile intervals for each gain, targeting 95% simultaneous coverage over six comparisons. For support we also required a point gain of at least 1% and a positive paired 95% lower bound against the refitted placebo.

| Inputs held fixed | Target | RMSE without → with force | Gain [adjusted interval] | Shuffled gain | Supported |
|---|---|---:|---:|---:|---|
| S | Centroid, mm | 18.700 → 18.387 | +3.32% [+0.73, +6.06] | −0.21% | Yes |
| S | Volume, cm³ | 5.886 → 5.478 | +13.38% [+3.93, +21.45] | −0.10% | Yes |
| S | Regional contrast, log E | 0.721 → 0.688 | +8.88% [+0.24, +17.25] | −0.33% | Yes |
| SZP | Centroid, mm | 18.260 → 18.287 | −0.29% [−0.69, +0.07] | 0.00% | No |
| SZP | Volume, cm³ | 5.485 → 5.438 | +1.70% [−3.35, +5.71] | 0.00% | No |
| SZP | Regional contrast, log E | 0.687 → 0.689 | −0.68% [−5.60, +4.22] | 0.00% | No |

For the negative control we shifted complete force residual histories within groups of roughly eight similar-scale objects, separately in each fit and evaluation split. The S gains above the placebo were +3.53 [1.48, 5.60], +13.48 [6.62, 19.49] and +9.20 [2.77, 15.33] percentage points in table order. The SZP placebo selected zero force weight in all eight folds for all three endpoints. This control can break force correlations with travel and displacement. The control cannot establish exact conditional independence.

### How benefit changes with contact budget

| Fixed inputs | Contacts | Centroid gain | Volume gain | Contrast gain |
|---|---:|---:|---:|---:|
| S | 1 | +0.38% | +0.13% | −1.69% |
| S | 3 | +1.51% | +3.31% | +1.65% |
| S | 6 | +2.63% | +10.28% | +2.15% |
| S | 12 | +3.32% | +13.38% | +8.88% |
| SZP | 1 | +0.84% | −3.72% | −0.41% |
| SZP | 3 | +0.03% | −0.34% | 0.00% |
| SZP | 6 | −0.16% | +2.36% | 0.00% |
| SZP | 12 | −0.29% | +1.70% | −0.68% |

The data support a gain from repeated forces when only scale is known. The gain under SZP does not grow consistently. These are nested prefixes of one schedule, so the curves mix contact count with the placement of each additional action.

## What accounts for the differences?

The following secondary intervals are pointwise 95% paired intervals.

**Location.** Under S, vertical centroid RMSE fell from 10.782 to 10.375 mm, a squared-error gain of 7.40% [3.06, 11.76]. Lateral RMSE fell from 15.279 to 15.180 mm, +1.29% [−0.55, 3.15]. A change of 0.313 mm in total centroid RMSE leaves a typical error of roughly two grid spacings. Vertical centroid and minimum distance to an accessible face are distinct targets.

**Size and contrast.** With true centroid and contrast given to both sides, the volume gain changed to −1.57% [−7.13, +3.63]. The main volume result is compatible with correlated attributes and does not demonstrate independent size recovery. When the other two attributes were supplied, position gained 2.67% [0.36, 4.96] and regional contrast gained 13.93% [7.67, 19.99]. These controls require unavailable object truth. The imposed generator jump was recovered as an evaluation label after exactly reproducing the 512 masks. Its gain under S was only +3.94% [−1.15, 8.83], compared with +8.88% for the realized inside–outside difference. Predicting regional contrast can use background variation. An independent measurement of the imposed stiffening factor has not been established.

**Scale removal.** A richer trend on S with five extra radial functions yielded S gains of 2.90%, 11.03% and 22.90%. The contrast change is sensitive to model choice. In particular, its no-force RMSE rose from 0.721 to 0.833 and its force RMSE from 0.688 to 0.732. The larger relative gain therefore does not mean better absolute estimation. With SZP, the richer trend gave −0.17%, −0.65% and +0.32%.

**Information already in the other sensors.** Conditioning on SP gave gains of +1.20% [−0.01, 2.41], +5.77% [0.55, 10.47] and +8.35% [2.47, 14.00]. Once Z was included, none met the main criterion. This pattern is consistent with shared information and limited sample efficiency. It cannot rule out additional nonlinear information.

**Observable inputs only.** Adding raw force to ZP gave 0.00%, +0.15% [−2.08, 2.34] and −0.26% [−0.57, 0.04]. The centroid decoder selected zero force weight in all folds, so its equal predictions give a mechanically zero interval. This is a decision of this estimator. It does not imply exact equality of the physical information in these sensors.

### Presence and spatial checks

| Inputs | Presence AUC without → with F | Paired AUC change [95% CI] | Mask AP without → with F | Paired AP change [95% CI] |
|---|---:|---:|---:|---:|
| S | 0.472 → 0.649 | +0.178 [0.112, 0.242] | 0.062 → 0.100 | +0.038 [0.029, 0.047] |
| SP | 0.567 → 0.653 | +0.086 [0.041, 0.129] | — | — |
| SZP | 0.670 → 0.682 | +0.012 [−0.007, 0.031] | 0.207 → 0.186 | −0.021 [−0.028, −0.015] |
| ZP | 0.680 → 0.673 | −0.008 [−0.015, −0.0003] | — | — |

Mask AP ranks directly regressed cell scores on positive objects. This metric does not describe SMC posterior performance. Inner validation selected by squared loss, which need not optimize ranking. The SZP mask probe selected nonzero force in only two folds. The AP drop cautions against simply adding raw features to a localization model.

## Does moving a block at fixed scale change physical forces?

The separate [archived pair panel](panel_objects.csv) held the smooth background, nominal volume, sixfold imposed multiplier, object-wide mean log stiffness and 12 commands fixed within each of 24 backgrounds. It used raw Newton hold forces without added readout noise. The 20 mm lateral shifts and depth changes compare different placements. The reference is the same material simulated twice at 10 mm top depth. That repeat had a mean RMS vector difference of 0.05688 N [0.04958, 0.06453].

| Placement change | Mean RMS difference, N | Paired excess over repeat, N [95% CI] |
|---|---:|---:|
| Lateral, top depth 0 mm | 0.08831 | +0.03143 [0.01942, 0.04417] |
| Lateral, top depth 10 mm | 0.07086 | +0.01398 [0.00415, 0.02307] |
| Lateral, top depth 20 mm | 0.06394 | +0.00705 [−0.00284, 0.01679] |
| Depth 0 → 10 mm | 0.09225 | +0.03537 [0.01991, 0.05088] |
| Depth 10 → 20 mm | 0.05908 | +0.00220 [−0.00766, 0.01198] |
| Depth 0 → 20 mm | 0.07897 | +0.02209 [0.00993, 0.03416] |

A shallow relocation can change the force beyond repeat variation. Distinguishing the deeper placements was inconclusive. Top depth does not measure minimum distance to all surfaces. A single repeat depth does not characterize numerical variation at every placement. This test covers position only. There is no scale-matched causal size or contrast intervention in the panel.
