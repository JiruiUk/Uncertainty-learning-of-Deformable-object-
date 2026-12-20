# Does a spatially nonlinear forward model improve elasticity reconstruction?

20 December 2026 · [All estimates](../results/spatial/summary.csv) · [Paired intervals](../results/spatial/paired.csv) · [Decision and ranks](../results/spatial/ranks.json) · [Independent verification](../results/spatial/verification.json)

[Run the analysis](#run-the-analysis) · [Background intervention](#what-happens-if-the-true-background-is-known) · [Fitted coefficients](../results/spatial/fit.npz)

This study changes the response model on a fixed sequence of presses. The deployed planner and its ΔH coefficients stay frozen. **H in this report is the deployed, corrected matrix** loaded from `weights/delta_h.npz`. The linear and nonlinear refits are experimental additions for this schedule only.

**The joint criterion failed.** On 48 previously unseen combinations of inclusion properties, the nonlinear model lowered full-field RMSE from 0.3875 with frozen H to 0.3628 after 12 presses. Refitting a linear model on the same materials already reached 0.3681. The additional nonlinear improvement in the centered field was 0.00211 log units, with a paired 95% interval spanning zero. Nonlinearity did improve several secondary endpoints, including inclusion RMSE, contrast error and centroid error.

**The uncertainty result is mixed.** The nonlinear model had the best 90% interval score, but fixed-grid coverage moved farther above the 90% target, from 91.72% with H and 92.37% with the fitted linear model to 93.05%. In the true inclusion, coverage was only 43.45% and fell to 26.53% in the deepest stratum. This conditional quantity is descriptive. The fixed-grid and rank checks provide very little information about inclusion sites.

![Trends, paired subgroup results and rank histograms](../results/spatial/spatial_nl.png)

## What was tested

The [previous study](size.md) showed that surface measurements could distinguish two known alternatives. Here the inverse problem is harder. Estimate a continuous log modulus on a 6 × 6 × 6 grid with a smooth background and a latent, shape-free sparse positive increment. The inference algorithm receives no inclusion labels, locations, sizes, depths or lists of test candidates.

The design holds out **entire combinations** and includes a linear control fitted to the same training data. Newton simulated a fully bonded 60 mm cube under gravity without a ground plane. Each press used a hard reset and equilibrium under gravity. The same 12 nominal 5 mm commands and the same noisy 16 displacement coefficients per press were used for all three inversions. The 16 coefficients come from the frozen projection of the visible two-view surface. IG, the response basis, measurement noise, cross-contact covariance, prior, null odds and SMC settings stayed frozen. Neither force nor realized travel entered the likelihood. This fixed-path comparison cannot establish a change in active sensing performance.

| Independent design variable | Levels |
|---|---|
| Nominal inclusion volume | 1, 5, 9 cm³ in a single horizontal layer |
| Horizontal center (x, y) | All four pairs of −5 and +5 mm |
| Clearance from the top | 0, 10, 20 mm |
| Local multiplier of E | 2, 4, 8, 16 |

The full grid contains 144 combinations. The held-out combinations have zero-based index sum divisible by three. For each of 96 training combinations there were three new smooth backgrounds. Each of the other 48 combinations had two different fresh backgrounds. The positive test cohort therefore has 96 objects. A further 32 new smooth objects serve as negative controls. Effects by stratum are descriptive, since the held-out grid is a fraction of the factorial and does not independently match all other properties within a cell. The experiment tests interpolation across combinations of known levels. It does not test arbitrary shapes, arbitrary lateral positions or unseen multiplier ranges.

Volumes refer to the inference grid. Assignment of tetrahedra by centroid yields actual material volumes of 0.93–1.14, 5.08–5.63 and 9.18–9.77 cm³ respectively. Top clearance is a nominal distance from the top surface before settling. An inclusion with 20 mm top clearance may be closer to a side. [Design and hashes](../results/spatial/spatial_nl.json) · [Fields and split](../results/spatial/fields.npz) · [Mesh audit](../results/spatial/verification.json)

### Forward and inverse models

Write x = log(E / 10 kPa) = b + s. Each model predicts μ + H b + g(s). The original uses g(s) = Hs. Both learned laws fit the clean residual relative to μ + Hx. One adds a correction linear in s. The other also uses a saturating transform of s and pairwise spatial interactions, giving a derivative that changes with the candidate increment. The [spatial kernel](../research/spatial/fit.py) uses 10 mm spatial smoothing alongside voxel identity. Both laws are zero at s = 0. Both selected a ridge multiplier of 1.0 by six-fold training-only cross-validation grouped by the complete combination. Kernel centers come from the training disks, so the response correction has a restricted spatial support in feature space even though the inverse prior is shape-free.

For each candidate s, the smooth background is integrated analytically over all three Gaussian components with covariance C + HΣHᵀ, including determinants. C retains the original correlated residual law and one sensor term. The two 2,048-particle chains use the archived sparse transform, adaptive temperatures and six pCN sweeps. For interval estimates, conditional background samples are pooled with the sparse and null draws. No posterior width scaling was applied. Only g(s) changes across arms. Its correction does not model interactions with b. Consequently, decompositions of the same total field into different b and s can have different predictions. Fitted coefficients and C are treated as fixed.

### Test design and uncertainty in the comparison

All error metrics on modulus use natural log units. Full RMSE pools all 216 sites. Centered RMSE subtracts the object's spatial mean from both the reconstruction and truth. Scale RMSE measures that mean alone. Their squared errors add exactly. Regional RMSE pools the corresponding voxels, while regional coverage averages the fraction covered within each object. Contrast is the mean log modulus inside minus outside the true region. Volume is the sum of posterior inclusion probabilities in cm³, and the centroid is probability-weighted over the entire cube. AP ranks the 216 sites within each object by inclusion probability. All positives enter the regional and localization metrics, including misses.

The 95% intervals below use 10,000 paired bootstrap samples of **48 combination clusters**, stratified by top clearance and retaining the two backgrounds together. They condition on the training set. Nulls use a separate object bootstrap. Unadjusted secondary and subgroup comparisons are descriptive. [Object records](../results/spatial/objects.csv) · [Scoring code](../research/spatial/score.py)

## Forward prediction on unseen materials

| Metric | Frozen H | Refit linear | Spatial nonlinear | Nonlinear − linear, paired 95% CI |
|---|---:|---:|---:|---:|
| Training cohort, out-of-fold clean RMSE | 2.9320 | 2.4706 | 2.4614 | Training only |
| Test, clean coefficient RMSE | 2.8815 | 2.3532 | 2.3346 | −0.01861 [−0.04040, +0.00413] |
| Test, noisy residual χ² per dimension | 0.8105 | 0.7228 | 0.7181 | −0.00476 [−0.00797, −0.00184] |

The H column uses an external frozen model, with no training fold fits. Forward test diagnostics use known x and s **after** posterior scoring. RMSE is in coefficient units. The 192-dimensional joint residual is whitened with the frozen likelihood covariance. All three noisy χ² ratios are below unity. This is consistent with conservatism on average in observation space, and cannot validate calibration of individual material parameters. The nonlinear and linear corrections give identical true-input predictions to H on all 32 nulls, as required. Their posteriors can still differ because nonzero increments remain possible.

Sources · [Training folds and ridge selection](../results/spatial/training.json) · [Forward errors and intervals](../results/spatial/forward.json) · [Fitted coefficients](../results/spatial/fit.npz)

## Reconstruction after 12 presses

| Metric | Frozen H | Refit linear | Spatial nonlinear | Nonlinear − linear, paired 95% CI | Nonlinear − H, paired 95% CI |
|---|---:|---:|---:|---:|---:|
| **Full RMSE** | 0.38753 | 0.36808 | 0.36283 | −0.00525 [−0.00949, −0.00116] | −0.02470 [−0.03235, −0.01694] |
| **Centered RMSE** | 0.29292 | 0.26815 | 0.26605 | −0.00211 [−0.00497, +0.00050] | −0.02688 [−0.03588, −0.01783] |
| Scale RMSE | 0.25373 | 0.25214 | 0.24671 | −0.00543 [−0.01122, +0.00021] | −0.00702 [−0.01657, +0.00248] |
| Inclusion RMSE | 1.4361 | 1.2813 | 1.2438 | −0.03749 [−0.05872, −0.01438] | −0.19229 [−0.25673, −0.12913] |
| Background RMSE | 0.3238 | 0.3159 | 0.3132 | −0.00268 [−0.00722, +0.00181] | −0.01062 [−0.01780, −0.00382] |
| Contrast MAE | 1.1325 | 1.0189 | 0.9913 | −0.02761 [−0.04660, −0.01043] | −0.14120 [−0.19507, −0.09214] |
| Volume MAE, cm³ | 3.544 | 2.989 | 2.990 | +0.001 [−0.351, +0.354] | −0.554 [−1.121, −0.016] |
| Centroid error, mm | 13.216 | 12.206 | 10.962 | −1.245 [−1.724, −0.783] | −2.254 [−2.764, −1.759] |
| Mask AP | 0.4735 | 0.6142 | 0.6151 | +0.00083 [−0.01928, +0.01916] | +0.14156 [+0.10941, +0.17559] |

**Three of four primary RMSE contrasts passed.** Refitting the linear model accounts for 92.2% of the point reduction in centered RMSE from H to nonlinear. In squared-error units, the additional full-field gain over refit linear is 0.00384, of which 0.00271 (70.6%) comes from the global mean and 0.00113 from the centered field. This decomposition describes point estimates. Neither individual component has a paired interval excluding zero against refit linear. The full-field improvement alone therefore gives insufficient evidence for a nonlinear spatial reconstruction advantage.

The nonlinear model's 90% fixed-grid coverage was 93.05% [91.08%, 94.88%]. Its interval score improved despite slightly wider intervals. Calibration did not improve under the specified criterion.

| Uncertainty metric | Frozen H | Refit linear | Spatial nonlinear |
|---|---:|---:|---:|
| Mean posterior variance | 0.1424 | 0.1443 | 0.1467 |
| Fixed-grid 50% coverage / width | 56.11% / 0.473 | 56.39% / 0.471 | 56.98% / 0.473 |
| Fixed-grid 90% coverage / width | 91.72% / 1.181 | 92.37% / 1.182 | 93.05% / 1.190 |
| 90% interval score, smaller is better | 1.6142 | 1.4964 | 1.4722 |
| Background 90% coverage | 93.28% | 93.58% | 94.25% |
| True inclusion 90% coverage, descriptive | 30.90% | 42.13% | 43.45% |
| Centered field 90% coverage | 83.52% | 84.76% | 85.41% |
| Global mean 90% coverage | 93.75% | 92.71% | 95.83% |
| External fixed-site KS p | 0.483 | 0.503 | 0.547 |
| Mean distinct ancestors at update 12, out of 2,048 | 1,520 | 1,474 | 1,470 |
| Between-chain mean-field RMSE | 0.0757 | 0.0630 | 0.0710 |

The 90% interval score equals width plus 20 times the distance outside the interval. Its paired differences were −0.02414 [−0.04666, −0.00476] against linear and −0.14199 [−0.18693, −0.09836] against H. The band and final rank requirements passed. Absolute deviation from 90% was 3.05 percentage points, exceeding both references (2.37 and 1.72). The two coverage-distance requirements failed. The joint claim fails even if one focuses on the better interval score.

Only 480 of 20,736 positive-cohort sites were inside an inclusion, including **2 of 96** randomly preselected rank sites. The KS test is an external rank check on designed truths, not prior-sampled SBC. All three first-press KS tests rejected at the unadjusted 5% level (p = 0.029, 0.026, 0.032 respectively). The final tests did not reject. Conditioning on the true inclusion selects high-stiffness sites. Their coverage should not be interpreted as an unconditional 90% target. The nonlinear minus linear conditional coverage difference was +1.32 percentage points [−2.80, +5.51]. These results cannot certify reliable uncertainty at an unknown hard inclusion. Chain differences also caution against interpreting tiny changes as exact recovery.

For the 32 nulls, the descriptive rule of any voxel reaching 0.5 inclusion probability flagged 0, 1 and 1 objects respectively at 12 contacts. Corresponding fixed-grid coverage was 93.48%, 93.42% and 93.68%. This rule is separate from earlier operational detection thresholds and has a small denominator.

Sources · [All endpoint estimates and uncertainty](../results/spatial/summary.csv) · [Paired differences](../results/spatial/paired.csv) · [Decision, KS and histograms](../results/spatial/ranks.json)

## What the contacts resolved

| Presses, nonlinear | Variance (drop from prior) | Full RMSE | Centered RMSE | Inclusion RMSE | Contrast MAE | Volume MAE, cm³ | Centroid, mm | Grid 90% / width | Inclusion 90% | Interval score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.3646 (0%) | 0.5678 | 0.4270 | 2.0337 | 1.7492 | 2.898 | 17.11 | 92.68% / 1.815 | 19.70% | 2.505 |
| 1 | 0.2430 (33.3%) | 0.4561 | 0.3588 | 1.8664 | 1.6551 | 2.847 | 16.09 | 93.58% / 1.489 | 17.75% | 2.017 |
| 3 | 0.2050 (43.8%) | 0.4371 | 0.3250 | 1.6279 | 1.3673 | 3.006 | 14.41 | 91.84% / 1.373 | 34.56% | 1.818 |
| 6 | 0.1721 (52.8%) | 0.4072 | 0.2947 | 1.4309 | 1.1265 | 3.212 | 13.43 | 92.12% / 1.274 | 38.01% | 1.646 |
| 12 | 0.1467 (59.8%) | 0.3628 | 0.2660 | 1.2438 | 0.9913 | 2.990 | 10.96 | 93.05% / 1.190 | 43.45% | 1.472 |

The 12 contacts reduced inclusion RMSE by 38.8% and average posterior variance by 59.8%. Volume error ended 3.2% above its prior value. The nominal 1 cm³ targets were estimated at 4.25 cm³ on average. Across all sizes the nonlinear volume bias was +1.35 cm³ [0.53, 2.20] while the signed log contrast error was −0.91 [−1.05, −0.77]. These errors are consistent with a tendency to spread a weak estimate across too much material. They do not establish the unique cause of the bias.

### Across the four design axes

Each row reports the nonlinear model after 12 presses. The last column compares centered RMSE with the matched linear fit within each subgroup. Full estimates and paired intervals for every factor level, model and step are in [summary.csv](../results/spatial/summary.csv) and [paired.csv](../results/spatial/paired.csv).

| Property | n | Centered RMSE | Inclusion RMSE | Contrast MAE | Volume MAE, cm³ | Mask AP | Grid 90% | Inclusion 90% | Centered Δ vs linear, 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Top 0 mm | 32 | 0.226 | 0.897 | 0.418 | 3.165 | 0.894 | 92.4% | 66.7% | +0.0032 [−0.0020, +0.0073] |
| Top 10 mm | 32 | 0.274 | 1.338 | 1.178 | 3.550 | 0.483 | 92.3% | 37.1% | −0.0085 [−0.0144, −0.0028] |
| Top 20 mm | 32 | 0.294 | 1.414 | 1.378 | 2.255 | 0.468 | 94.5% | 26.5% | −0.0002 [−0.0023, +0.0021] |
| 1 cm³ | 32 | 0.214 | 1.381 | 1.060 | 3.256 | 0.562 | 93.4% | 43.8% | −0.0014 [−0.0044, +0.0006] |
| 5 cm³ | 32 | 0.238 | 1.172 | 0.934 | 2.251 | 0.665 | 94.0% | 45.6% | −0.0040 [−0.0101, +0.0013] |
| 9 cm³ | 32 | 0.332 | 1.266 | 0.979 | 3.463 | 0.618 | 91.8% | 41.0% | −0.0013 [−0.0053, +0.0027] |
| Center (−5, −5) mm | 24 | 0.267 | 1.298 | 0.938 | 3.138 | 0.634 | 93.7% | 38.0% | −0.0026 [−0.0071, +0.0022] |
| Center (−5, +5) mm | 24 | 0.272 | 1.212 | 1.047 | 2.942 | 0.586 | 94.9% | 42.3% | −0.0032 [−0.0109, +0.0031] |
| Center (+5, −5) mm | 24 | 0.249 | 1.118 | 0.927 | 2.273 | 0.618 | 89.6% | 47.2% | +0.0016 [−0.0020, +0.0052] |
| Center (+5, +5) mm | 24 | 0.275 | 1.337 | 1.053 | 3.608 | 0.621 | 93.9% | 46.3% | −0.0040 [−0.0080, +0.0002] |
| 2× | 24 | 0.199 | 0.731 | 0.534 | 3.778 | 0.371 | 93.7% | 48.1% | +0.0005 [−0.0010, +0.0022] |
| 4× | 24 | 0.235 | 1.019 | 0.903 | 3.313 | 0.549 | 94.0% | 42.2% | −0.0027 [−0.0061, +0.0006] |
| 8× | 24 | 0.279 | 1.323 | 1.137 | 2.528 | 0.708 | 95.2% | 51.2% | −0.0011 [−0.0053, +0.0028] |
| 16× | 24 | 0.332 | 1.693 | 1.391 | 2.341 | 0.833 | 89.2% | 32.3% | −0.0042 [−0.0096, +0.0011] |

The largest point advantage in centered RMSE over refitting was at intermediate depth. At 20 mm, mask AP was 0.250 with H, 0.489 with linear and 0.468 with nonlinear. At high contrast, locating the region by rank became easier even as the absolute error in its log stiffness grew. A low centroid distance at 20 mm can reflect proximity to the cube center, where a diffuse prior also places its centroid. AP and contrast error give necessary context.

![Preselected horizontal sections of the true fields, posterior means and standard deviations](../results/spatial/spatial_slices.png)

The slices use objects 309, 337 and 321 from the [factorial panel](../results/spatial/fields.npz), selected before training. Rows share nominal size and contrast. Their backgrounds and horizontal centers differ. The plane uses the true inclusion height for display only. All mean maps use one color scale and all standard deviations another. The images illustrate individual reconstructions and cannot isolate a causal effect of depth.

## What happens if the true background is known?

**Knowing the pre-inclusion background helped, but the deepest pair remained difficult.** With the frozen nonlinear model, 12 presses and 20 mm top clearance, balanced accuracy (BA) on Newton rose from **68.43% to 71.74%**. The paired change was **+3.31 percentage points [0.19, 6.67]**. This supports the registered background penalty. The interval barely excludes zero and the result falls short of practical separation. Even with the background supplied, the model predicted a much larger difference between the two inclusions than the Newton observations showed along the model's discriminating direction.

**Without templates, the principal difficulty was recovering volume.** At 20 mm the correct ordering of peak contrast rose from 66.67% to 85.42% when the true background was provided. Only 18.75% of the paired reconstructions with that information simultaneously placed the compact inclusion below the wide one in volume and above it in contrast.

![Size and contrast comparison by depth, press count and background information](../results/spatial/background/background.png)

### What the comparison establishes

Each of 72 archived smooth backgrounds carried two possible inclusions, A (4 cm³ at 16 times local modulus) and B (16 cm³ at twice local modulus). They have matched mean log modulus on the 216-cell grid and matched increment centroid. Their arithmetic mean moduli differ and mesh-weighted log means match only approximately. The square inclusions were centered in the same lateral position. The **20 mm** group measures clearance from the **top**. B can lie just 10 mm from a side. There were 24 independent backgrounds per depth. The two alternatives and two Newton repeats per alternative give 288 archived paths. All use the same sequence of 12 nominal 5 mm presses and the same 16 displacement coefficients per press. [Archive and design](size.md)

The binary task gives the classifier both candidate shapes and contrasts. It scores a single specimen, averaging over three equiprobable depths. The unknown condition analytically integrates the Gaussian mixture over smooth background fields. The known condition supplies the exact field before adding the inclusion, through the same frozen linear background response. The wrong control supplies another field from the same depth group. No arm receives the paired measurement. A separate shape-free reconstruction removes the two templates and depth list.

All reported intervals are percentile 95% intervals from 10,000 resamples of whole backgrounds within depth, retaining both endpoints, both repetitions and all noise draws together. The 256 camera draws per endpoint and repeat in the binary test improve noise integration. They do not increase the number of independent backgrounds. A practically separable arm requires BA ≥80%, a BA lower bound above 50% and each recall ≥70%. Only the 20 mm, 12-press, depth-hidden nonlinear Newton difference was primary. Secondary intervals are descriptive and unadjusted. This study reuses exposed archives and cannot serve as independent confirmation.

### Binary decisions at 12 presses

[Estimates and intervals](../results/spatial/background/summary.csv) · [Paired differences](../results/spatial/background/paired.csv) · [Per-background values](../results/spatial/background/backgrounds.csv)

| Data | Top clearance | Unknown BA, % | Known BA, % | Known − unknown, pp [95% CI] | Wrong BA, % |
|---|---:|---:|---:|---:|---:|
| Newton | 0 mm | 99.96 | 100.00 | +0.04 [0.00, 0.08] | 99.93 |
| Newton | 10 mm | 79.49 | 85.37 | +5.88 [1.19, 10.51] | 76.07 |
| Newton | **20 mm** | **68.43** | **71.74** | **+3.31 [0.19, 6.67]** | 57.73 |
| Newton | All | 82.63 | 85.70 | +3.07 [1.19, 4.96] | 77.91 |
| Model-generated | 0 mm | 99.97 | 100.00 | +0.03 [0.00, 0.07] | 99.67 |
| Model-generated | 10 mm | 98.93 | 99.83 | +0.89 [0.35, 1.58] | 92.57 |
| Model-generated | 20 mm | 97.44 | 99.28 | +1.84 [1.11, 2.70] | 83.39 |
| Model-generated | All | 98.78 | 99.70 | +0.92 [0.61, 1.28] | 91.88 |

The pooled Newton average hides the deep failure. At 0 mm both treatments pass the practical criterion. At 10 mm the known arm passes, mainly through better B recall (+10.87 pp [4.59, 18.09], versus +0.88 [−6.72, 8.57] for A). At 20 mm the unknown and known BA intervals are [64.76, 72.28]% and [67.73, 75.72]%. The known arm's A recall is 69.71%. Revealing depth as well brings BA to 71.50%, a change of −0.24 pp [−0.78, 0.27]. An incorrect background costs 14.01 pp relative to the correct one. Donor reuse limits inference for this negative control.

For the nonlinear model at 20 mm, the **difference of gains** between Newton and matched synthetic observations is +1.47 pp [−1.29, 4.22]. The data do not establish that mismatch erased the benefit of background knowledge. The **difference in absolute performance** is much larger. With background supplied, the model-generated reference exceeds Newton by 27.54 pp [23.59, 31.53]. This reference uses the model's own signal and joint Gaussian noise, so it cannot establish what a different measurement or model could achieve.

#### Where the deep signal is lost

[Projections and conditional residuals](../results/spatial/background/geometry.csv) · [Confidence bins](../results/spatial/background/reliability.csv)

For a given true depth and background, project the two Newton means onto the predicted A-minus-B direction after whitening with the frozen joint residual covariance. Distances are in model residual standard deviations. A midpoint shift can favor one class, while a small projected gap makes the two classes harder to separate.

| Top clearance | Predicted gap | Newton projected gap [95% CI] | Midpoint shift [95% CI] | Reversed pairs |
|---|---:|---:|---:|---:|
| 0 mm | 19.47 | 18.61 [17.06, 20.10] | −0.56 [−0.98, −0.07] | 0/24 |
| 10 mm | 7.14 | 3.92 [3.57, 4.24] | −0.40 [−1.00, 0.20] | 0/24 |
| 20 mm | 4.94 | 1.05 [0.84, 1.23] | −0.06 [−0.46, 0.29] | 1/24 |

At 20 mm the measured gap along this axis is about 21% of the prediction. The mean shift is small and only one background reverses direction. This points to an exaggerated discriminating signal, with possible contributions from amplitude and directional error. The projection alone cannot separate them. The broad residual statistic, χ² per coordinate given the true endpoint and depth, averages 0.736 [0.658, 0.833] for known background on Newton and 1.000 [0.999, 1.002] in the matched reference. An aggregate residual norm can miss the error in this particular direction.

| Presses, 20 mm | Newton unknown BA, % | Newton known BA, % | Paired gain, pp [95% CI] | Model-generated known BA, % | Predicted / projected gap |
|---:|---:|---:|---:|---:|---:|
| 1 | 57.31 | 60.58 | +3.27 [1.07, 5.71] | 67.77 | 1.08 / 0.58 |
| 3 | 66.41 | 70.20 | +3.80 [2.32, 5.32] | 82.28 | 1.98 / 0.90 |
| 6 | 73.82 | 76.17 | +2.34 [−0.20, 5.01] | 93.70 | 3.15 / 1.32 |
| 12 | 68.43 | 71.74 | +3.31 [0.19, 6.67] | 99.28 | 4.94 / 1.05 |

Between presses 6 and 12, Newton BA falls in both conditions while the matched model improves. This is descriptive for one frozen sequence. There was no predeclared test for a stopping time or alternative policy.

### Confidence and dependence on the forward model

| Nonlinear, 20 mm, 12 presses | A / B recall, % | AUC | Brier | Log loss | Mean signed log BF | Repeat agreement, % |
|---|---:|---:|---:|---:|---:|---:|
| Newton unknown | 67.70 / 69.16 | 0.759 | 0.245 | 0.903 | 1.93 | 72.01 |
| Newton known | 69.71 / 73.76 | 0.782 | 0.227 | 1.179 | 2.61 | 70.10 |
| Newton wrong | 60.37 / 55.09 | 0.602 | 0.393 | 4.550 | 2.71 | 86.96 |
| Model-generated unknown | 96.75 / 98.12 | 0.997 | 0.019 | 0.067 | 8.42 | 95.25 |
| Model-generated known | 99.11 / 99.44 | 1.000 | 0.006 | 0.022 | 12.03 | 98.58 |

Both primary Newton arms exceed chance by the one-sided background sign-flip test (p ≈ 0.0001). Knowing the background gives no clear improvement in calibration. Paired Brier change is −0.018 [−0.052, 0.016] and log loss change is +0.276 [−0.180, 1.039]. With background known, the highest confidence bin averages 98.13% probability of A but contains 80.86% A. The lowest averages 1.82% and contains 23.24% A. These frequencies pool correlated draws and carry no independent-draw inference.

| Frozen law, 20 mm | Unknown / known Newton BA, % | Newton gain, pp [95% CI] | Model-generated gain, pp | Newton gain − synthetic gain, pp [95% CI] |
|---|---:|---:|---:|---:|
| Original H | 53.65 / 51.85 | −1.79 [−4.06, 0.54] | +2.47 | −4.26 [−6.81, −1.61] |
| Linear correction | 61.44 / 62.48 | +1.04 [−2.04, 4.28] | +0.40 | +0.64 [−2.41, 3.85] |
| Spatial nonlinear | 68.43 / 71.74 | +3.31 [0.19, 6.67] | +1.84 | +1.47 [−1.29, 4.22] |

Only the original H meets the specified secondary criterion for loss of the expected background benefit. H with known background strongly favors B (A recall 3.76%, B recall 99.94%, midpoint shift −1.97). Its 96.70% repeat agreement illustrates how reliably a biased classifier can repeat the same decision. Both corrected laws were trained on independent backgrounds with disks of 1, 5 and 9 cells. The two test squares and especially the 16-cell endpoint challenge extrapolation. Each law defines its own matched reference.

### Shape-free inversion

[Full SMC results at 1, 3, 6 and 12 presses](../results/spatial/background/free.csv) · [Posterior summaries](../research/spatial/bg_pair_smc.py) · [Ordering and error calculations](../research/spatial/bg_pair_free.py)

Each of 288 paths was inverted separately under each background treatment, using one fixed camera draw and two chains of 2,048 particles. The posterior expectation of active volume counts positive increments and includes the probability of no inclusion. The expected peak is the posterior mean of the largest log increment, including zero. A joint success requires both a smaller expected volume and a higher expected peak for A than for B on paired paths. This statistic evaluates relative order after separate inference. It has no general 50% chance benchmark. No shape-free arm was given a template, true depth or paired measurement.

| Top clearance, 12 presses | Correct volume order, % unknown → known | Correct peak order, % unknown → known | Both, % unknown → known | Paired change in both, pp [95% CI] |
|---|---:|---:|---:|---:|
| 0 mm | 22.92 → 54.17 | 100 → 100 | 22.92 → 54.17 | +31.25 [12.50, 50.00] |
| 10 mm | 27.08 → 18.75 | 95.83 → 97.92 | 25.00 → 18.75 | −6.25 [−16.67, 4.17] |
| 20 mm | 33.33 → 29.17 | 66.67 → 85.42 | 12.50 → 18.75 | +6.25 [−6.25, 20.83] |
| All | 27.78 → 34.03 | 87.50 → 94.44 | 20.14 → 30.56 | +10.42 [2.08, 18.77] |

The pooled gain in joint ordering is concentrated at the surface. At 20 mm the peak ordering gain is +18.75 pp [8.33, 31.25], while the volume ordering change is −4.17 pp [−18.75, 10.42]. Even with the background known, only 9 of the 48 matched repeat pairs get both properties in the right order. These are 24 independent backgrounds. At 1, 3, 6 and 12 presses, the deep joint success rates are 4.17%, 0%, 4.17% and 12.50% for unknown background, and 2.08%, 2.08%, 10.42% and 18.75% for known background.

### Why a correct contrast ranking can coexist with a poor map

| Quantity at 20 mm, 12 presses | Truth | Unknown mean | Known mean | Known signed bias | Known mean absolute error |
|---|---:|---:|---:|---:|---:|
| A volume, cm³ | 4 | 6.41 | 7.51 | +3.51 | 3.67 |
| B volume, cm³ | 16 | 5.10 | 5.88 | −10.12 | 10.12 |
| A peak log contrast | 2.773 | 1.341 | 1.657 | −1.116 | 1.117 |
| B peak log contrast | 0.693 | 1.022 | 1.246 | +0.553 | 0.635 |

The compact inclusion is reconstructed too broadly and too softly on average. The broad, lower-contrast one appears too small and too stiff. The expected volumes are in reverse order even after providing the correct background. The mean volume absolute error barely changes (−0.016 cm³ [−0.333, 0.279]), while peak log contrast absolute error decreases by 0.064 [0.006, 0.125].

The RMSE of the posterior mean **log increment** on the true inclusion falls from 1.616 to 1.442 (change −0.174 [−0.265, −0.085]). The improvement is concentrated in A (−0.256 [−0.387, −0.127]) with little change in B (−0.004 [−0.025, 0.019]). Over the whole grid the change is −0.006 [−0.018, 0.006]. These errors concern the inclusion component alone. They cannot establish the accuracy of the full modulus field or the coverage of its posterior intervals.

At the last deep contact, the mean single-step number of distinct ancestors per chain is 1,370 for unknown and 1,315 for known background out of 2,048 particles. Acceptance is 48.7% and 40.5%, respectively. Mean absolute between-chain differences are 0.67 and 1.04 cm³ for volume, and 0.085 and 0.134 for peak log contrast. These diagnostics leave Monte Carlo variation in close rankings. The bootstrap conditions on the saved chains and camera draws.

## Run the analysis

From the repository root, use the standard [CPU dependencies](../requirements.txt). No simulator, private archive or cluster account is needed. The results directory contains the [recorded signals](../results/spatial/signals.npz) for all 4,992 contacts, the [training split](../results/spatial/train_fields.npz), [test readings](../results/spatial/observations.npz) and the [fitted corrections](../results/spatial/fit.npz). The files contain reduced camera measurements. Full raw trajectories and the original particle files are excluded.

```sh
python -m pip install -r requirements.txt
python -m research.spatial
python -m unittest research.checks.test_spatial_release -v
```

The first analysis command verifies [file checksums](../results/spatial/checksums.json), regenerates the 416-object design, refits both kernels using only 288 training objects and recomputes 384 held-out forward estimates and 384 paired comparisons with intervals. The original exports used Windows or Unix line endings. The checksum manifest reports both original and release hashes. The [verification record](../results/spatial/verification.json) documents the original acquisition checks and an independent check of 39 inverse endpoints and interval limits. The [background audit](../results/spatial/background/verification.json) records the independent replay checks.

The following commands use separate new output directories. The short examples regenerate all three posterior estimates for one test object, then compare both background treatments in shape-free inversion for one background.

```sh
python -m research.spatial --object 309 --out runs/spatial-309
python -m research.spatial --free 0 --out runs/free-bg-0
```

Objects 288–383 contain inclusions. IDs 384–415 are null controls. The prediction archive for object 309 is `runs/spatial-309/predictions/0309.npz`. The prefix index corresponds to 0, 1, 3, 6 or 12 presses. For instance, `nonlinear_prob[-1]` has 216 inclusion probabilities after 12 presses and `linear_mean[-1]` gives the refitted linear posterior mean in log units. The assignment is x, y, z in a 6 × 6 × 6 array. The background replay accepts indices 0–71 and writes the joint ordering, volume and strength ingredients for all endpoint and repeat combinations.

For the full comparisons, run the following separately. The SMC commands can be expensive on CPU. Set `PALPATION_DEVICE=cuda` in the environment before launch to use CUDA with a compatible PyTorch installation. Device-specific random draws can change posterior summaries. The binary comparison runs on CPU and produces a large odds array.

```sh
python -m research.spatial --all-objects --out runs/spatial-all
python -m research.spatial --binary --out runs/bg-binary
python -m research.spatial --all-free --out runs/bg-free
```

The [inverse scorer](../research/spatial/score.py) requires the complete 128-object panel. It reads the held-out labels only after saving the predictions, then resamples whole combinations. The [binary comparison](../research/spatial/background.py) uses [the size experiment](../results/size/) for all 72 backgrounds. The original first attempt differed by 0.000102 in log odds because triangular factorization ignored the small asymmetry in the stored precision. The released [binary likelihood](../research/spatial/bg_pair_law.py) inverts the full precision matrix as in the archived control. That restored agreement on all 294,912 reference values within 1.1 × 10⁻¹², with the original 10⁻⁶ tolerance. The shape-free sampler retains the original separate covariance handling.
