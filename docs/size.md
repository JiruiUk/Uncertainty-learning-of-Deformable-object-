# Can the surface distinguish a small hard inclusion from a larger, less stiff one?

20 December 2026 · [Locked design](size-protocol.md) · [All 816 estimates and intervals](../results/size/metrics.csv) · [Background-level results](../results/size/backgrounds.csv) · [Verification](../results/size/verification.json)

**Yes, for this controlled pair in Newton.** After 12 presses, a classifier given one previously unseen object's 16 displacement coefficients per press achieved **90.94% balanced accuracy** (95% interval 88.21–93.41%) and AUC 0.959 (0.927–0.981). Both registered conditions were satisfied. The lower limit exceeded 50% and the point estimate exceeded 80%. Full surface displacement reached **96.57%** (94.53–98.21%). The paired gain over 16D was **5.63 percentage points** (4.28–7.11).

**The frozen forward model often misread compact inclusions at depth.** At 20 mm top clearance it recognized only 8.11% of compact hard cases and 99.18% of wide cases. A classifier trained on the same 16D readout from other backgrounds reached 85.34% balanced accuracy there. The comparison points to a depth-dependent error in the forward response. It does not establish unique recovery of volume and contrast from an arbitrary unknown field.

![Surface readout, top clearance and forward-model comparison](../results/size/size.png)

## What was held fixed

Here H denotes the full deployed sensitivity matrix, including the learned correction in `weights/delta_h.npz`. Z denotes the 16 compressed displacement coefficients per press.

The study separated repeatable physical signal, the direction predicted by the frozen sensitivity matrix H, and single-object decoding on new backgrounds. The previous [force diagnostic](elasticity.md) lacked size controls at fixed scale. This experiment generated the missing pairs. IG, the deployed displacement basis, H, SMC, sensor noise, prior and simulator settings were unchanged. No adaptive actions were selected. This experiment measures information available on a common path and says nothing directly about policy ranking.

Each of 72 new smooth backgrounds generated three fields in a gravity-loaded, fully bonded 60 mm cube. The small inclusion A occupied 20 × 20 × 10 mm and multiplied each local modulus by 16. The wide inclusion B occupied 40 × 40 × 10 mm and multiplied it by 2. Both were stiffer than their respective local backgrounds. M was the pointwise midpoint in log modulus. Each field was independently simulated twice in randomized order with the same 12 nominal 5 mm presses, hard resets and gravity equilibration. The probes referenced the settled surface. Gravity-induced pose, realized travel and contact can therefore differ. The classifier received displacement only.

As in the [scale study](elasticity.md), the global parameter was the mean of log(E / 10 kPa) over 216 equal material voxels. The same background, center and log increment sum were used within each pair because 4 log(16) equals 16 log(2). The largest observed nominal scale mismatch was 1.11 × 10⁻¹⁶. Arithmetic mean modulus and effective indentation stiffness need not agree. There were 24 independent backgrounds per top clearance. Both shapes have the same vertical extent. Their lateral clearances are 20 and 10 mm, respectively. A top clearance of 20 mm consequently does not imply that both shapes are 20 mm from every accessible face.

## How many presses help?

The held-out classifier uses regularized linear discriminant analysis (LDA). Z denotes the 16D coefficients per action. Dense uses the two native views. Both decoders were fitted independently with the same six background folds. They received one endpoint at a time, with no matched counterpart, true background, depth, force, probe motion or midpoint. The training data include examples of both shape families.

| Presses | Z accuracy, 95% interval | Dense accuracy, 95% interval | Dense − Z, points | AUC Z / dense |
|---:|---:|---:|---:|---:|
| 1 | 64.73% [63.15, 66.27] | 76.01% [74.97, 76.98] | +11.28 [10.17, 12.44] | 0.698 / 0.841 |
| 3 | 79.74% [77.81, 81.49] | 90.51% [89.30, 91.60] | +10.78 [9.63, 12.01] | 0.880 / 0.968 |
| 6 | 87.61% [85.68, 89.33] | 94.98% [93.47, 96.19] | +7.37 [6.33, 8.52] | 0.949 / 0.988 |
| 12 | 90.94% [88.21, 93.41] | 96.57% [94.53, 98.21] | +5.63 [4.28, 7.11] | 0.959 / 0.992 |

The first measured prefix exceeding 80% was three presses for dense and six for Z. Intermediate budgets were not evaluated. The benefit of dense readout was largest early. At 12 presses the 16D classifier's recall was 89.25% on A and 92.63% on B.

## Where H loses the distinction

The frozen H column evaluates a two-hypothesis Bayesian likelihood with depth marginalized. It is a controlled use of the frozen forward law, distinct from scoring the deployed unrestricted SMC reconstruction. All entries below are balanced accuracy at 12 presses unless noted. Depth strata were used only to evaluate held-out predictions.

| Top clearance | Frozen H | Z classifier | Dense classifier | Z − frozen H, points | H recall A / B |
|---:|---:|---:|---:|---:|---:|
| 0 mm | ≈100% | 96.27% | 97.75% | −3.73 [−8.36, −0.89] | 100.00% / 99.99% |
| 10 mm | 79.78% | 91.21% | 97.88% | +11.43 [5.07, 17.71] | 60.17% / 99.38% |
| 20 mm | 53.65% | 85.34% | 94.07% | +31.69 [26.49, 36.49] | 8.11% / 99.18% |
| All | 77.81% | 90.94% | 96.57% | +13.13 [10.12, 15.99] | 56.10% / 99.52% |

At 20 mm, the frozen rule's 53.65% interval was [51.77, 55.87]%. This is slightly above chance and heavily skewed toward B. Z achieved [80.21, 89.99]% and dense [89.64, 97.43]%. Dense exceeded Z by 8.73 points [6.54, 11.17]. The surface stratum showed the reverse ranking for H versus Z. Pooling all depths conceals the failure.

### Does a nonlinear term fix this?

Four diagnostic forward laws use the same frozen covariance and integrate over the same background Gaussian mixture and three possible depths. Let q = H(A − B) and let the training endpoint difference be d̄. The frozen law uses its original mean. Centered H uses the training response to M plus or minus q/2. The secant replaces q with d̄. The quadratic interpolant passes through the mean responses to A, M and B. At the two endpoints, the quadratic term shifts the midpoint but preserves the learned difference d̄. Training statistics are specific to each possible depth and exclude all members of the test background.

| Forward law | 1 press | 3 | 6 | 12 | Paired gain at 12 vs previous row, points |
|---|---:|---:|---:|---:|---:|
| Frozen H | 60.98% | 71.61% | 77.86% | 77.81% | — |
| H centered on M | 60.27% | 71.11% | 84.38% | 84.95% | +7.14 [4.80, 9.35] |
| Learned secant centered on M | 64.16% | 80.25% | 88.76% | 91.70% | +6.76 [4.38, 9.08] |
| Quadratic through A, M, B | 64.37% | 82.16% | 89.13% | 91.91% | +0.21 [−0.29, 0.83] |

At 20 mm the four accuracies were 53.65%, 68.24%, 85.93% and 86.37%. Learning the secant after centering added 17.69 points [12.92, 22.28] there. The final quadratic correction added 0.44 [−1.02, 2.25]. The quadratic term did help overall at three presses, +1.91 [0.76, 3.14] points, a secondary comparison. Most of the final gain came from correcting the center and the direction and magnitude of the predicted difference. A flexible nonlinear model has not yet been tested on unseen geometries.

## Repeatability, projection and curvature

For each background, use only pixels common to the six recordings of each action. Whiten with the specified camera covariance. In each replicate r compute dᵣ = yᵣ(A) − yᵣ(B) and cᵣ = yᵣ(M) − [yᵣ(A) + yᵣ(B)]/2. Report the cross-repeat dot products. Each equals average raw energy minus half the squared repeat difference. Independent zero-mean simulator variation cancels in expectation. Shared bias and correlated repeat errors can survive. These energies measure reproducible differences in camera-noise units and are not classification accuracy.

| 12 presses | Raw energy | Repeat floor | Cross-repeat energy [95% interval] |
|---|---:|---:|---:|
| Dense endpoint difference | 2,808.2 | 161.3 | 2,646.9 [2,375.1, 2,931.8] |
| Z endpoint difference | 2,582.2 | 151.9 | 2,430.4 [2,177.6, 2,696.5] |
| Dense midpoint departure | 361.1 | 122.4 | 238.7 [201.4, 282.7] |
| Z midpoint departure | 340.4 | 115.5 | 224.9 [189.2, 266.9] |

Z retains 91.82% [91.51, 92.13]% of dense endpoint energy. Classification still improves with dense readout because pooled energy includes strong near-surface responses. The endpoint energy in Z falls from 6,500.2 at 0 mm to 621.3 at 10 mm and 169.7 [106.3, 252.7] at 20 mm. At 20 mm the repeat floor is 185.1. Using only raw distances would overstate the signal.

| Top clearance | Signed alignment of H with Newton [95% interval] | H directional energy fraction | Z midpoint departure [95% interval] |
|---|---:|---:|---:|
| 0 mm | +0.760 [0.692, 0.819] | 62.60% | 584.1 [482.5, 708.9] |
| 10 mm | +0.211 [0.166, 0.255] | 5.25% | 68.4 [46.8, 89.0] |
| 20 mm | −0.157 [−0.255, −0.047] | 9.36% | 22.2 [−3.0, 47.3] |
| All | +0.676 [0.615, 0.730] | 56.47% | 224.9 [189.2, 266.9] |

Signed alignment divides the pooled mean dot product with q by the geometric mean of the pooled q energy and the cross-repeat Z energy. The directional fraction projects both repeats onto the unit q direction before taking the cross-product, so it loses sign. The energy-weighted slope along H is 0.705 [0.626, 0.786] overall and −0.098 [−0.177, −0.027] at 20 mm. The negative alignment concerns this specific trade-off in the camera metric. The classification rule additionally integrates nuisance parameters and uses a different covariance. Collectively these diagnostics locate a response mismatch at depth. They do not imply a sign flip for every object.

The measured Z midpoint departure amounts to **9.25%** [7.40, 11.46]% of the endpoint energy. The overall log-field-to-observation map is measurably non-affine along this direction. At 20 mm alone, the midpoint interval includes zero. The measured curvature can include gravity equilibration, changing contact geometry, projection, and the exponential conversion from log E. The data cannot isolate a constitutive cause or show that curvature alone explains the internal failure.

## Discretization and a scale sensitivity check

A [supplementary audit](size-protocol.md#additional-discretization-check) was recorded during acquisition, before observing scores. The Newton mesh uses tetrahedron centroids to assign voxels. Its [actual volumes](../results/size/mesh.csv) differ slightly from nominal ones. The largest difference in volume-weighted geometric mean modulus is 0.578% and the largest centroid discrepancy is 0.1655 mm when rounded up. The intended match is exact on the prescribed voxel grid.

Deleting the frozen response to uniform log-stiffness changes independently per press leaves 15 whitened coordinates. With the same held-out classifier these give **90.86%** [88.47, 92.91]% overall, a paired change of **−0.08** [−1.61, +1.65] points. At 20 mm the accuracy is 86.79% [82.83, 89.84]%. [Full sensitivity results](../results/size/sensitivity.csv). This makes the single linear scale direction an unlikely explanation for the separation. The test cannot eliminate all mesh and nonlinear scale effects.

## Validation and limits

* **Uncertainty.** A background, including every arm and replicate, is one sampling unit. The 10,000 paired resamples are stratified by top clearance. Intervals condition on fitted cross-validation models and leave training-set variation unquantified. AUC uses different backgrounds within a fold. Only the 12-press Z classification was primary. All other comparisons are descriptive. Six auxiliary ratios at three presses and 20 mm lack intervals because some resampled energy denominators were nonpositive. The valid counts are in [metrics.csv](../results/size/metrics.csv).
* **Sensors.** The nominal 0.35 px camera model assumes independent axes and views and 20% spatial correlation with 10 mm length. LDA integrates projected test noise analytically. The four likelihood comparisons use 256 antithetic camera draws per readout, shared across models. Dense missing entries use only training-fold means. Z uses each recording's own mask for classification. Paired energy diagnostics use common masks, so H mismatch can include projection changes. No real camera was evaluated.
* **Scope.** These are deliberately separated endpoints of a known size–contrast trade-off. All examples contain an inclusion. The study cannot estimate false alarms, continuous parameter recovery, free-shape localization, posterior coverage or IG gain. Exact depth and background were hidden at prediction time, but the distribution of alternatives is known. The widest shape approaches the side faces more closely. Coverage of much smaller, irregular and off-center inclusions remains open.
* **Acquisition.** All 5,184 recorded contacts passed the [integrity checks](../results/size/verification.json). The minimum common visibility was 98.49%. Mean settling time was 1.404 s and the maximum was 2.833 s.

## Recompute the results

Run these commands from the repository root after installing the [CPU dependencies](../requirements.txt).

```sh
python -m research.geometry size
python -m research.geometry size --pixels
```

The first command uses the archived cross-fitted margins and the released model. It regenerates the fields, computes the response diagnostics and four sets of forward odds, and checks all 816 estimates and intervals against the table. The second also refits both classifiers directly from the original camera holds. The [analysis code](../research/geometry/) uses the same nominal action sequence for every background.

The [two hold files](../results/size/) contain backgrounds 0–35 and 36–71. Arrays are ordered by background, recorded slot and contact. Use `specimens.npz` and its `slot_order` to recover A, B and the midpoint for each of the two repeats. Each hold includes the displacement and visibility of 720 points per camera, four probe samples, four force vectors and settling diagnostics. Positions are in metres and displacement is in pixels. The individual press trajectories before and after the hold are outside this archive.

For the harder question of unknown extent and contrast, see the [background intervention and continuous reconstruction results](spatial.md).
