# Does the smooth background explain the missing stiffness of buried inclusions?

16 December 2026 · [Design and criteria](#design-and-criteria) · [Numerical results](../results/depth_response/effects.csv) · [Independent checks](#reproduce-the-statistics) · [Controlled follow-up](nonlinearity.md)

After twelve presses, the observed displacement **along the predicted direction** averaged **62.3%** of the prediction for buried inclusions and **93.3%** for inclusions touching a pressable face. The difference was −31.0 percentage points with a 95% interval of [−55.7, −9.7]. The total measured displacement change often exceeded the prediction. The shortfall concerned the part of that change aligned with the model.

The smooth background could explain part of the error, but there was little evidence that it took over the missing local stiffness. Replacing the predicted response to a buried inclusion with the measured one reduced the recovered sparse contrast by **12.60 percentage points**. The estimated gain in the smooth component was just **1.16 points**, with an interval crossing zero. The two components together lost **11.44 points**.

In a separate replay of 357 objects with stiff cells in both the interior and the outer layer, the updated sensitivity matrix increased mean probability on true stiff cells by 3.56 points in the interior and 9.02 points in the outer layer. Both models read the same recorded information-gain (IG) path. The improvement was concentrated near the surface.

![Response magnitude and direction, evidence lost to an unknown background, recovered stiffness and the posterior probability assigned to true stiff cells](../results/depth_response/response.png)

## Design and criteria

We registered this analysis before extracting the responses and scores. It uses archived Newton observations, with no new simulation, retraining or action selection. We fixed the deployed sensitivity matrix H (`delta_h`, labelled N) and its original joint covariance P. O denotes the earlier H (`k`). Both use the same P as in [the covariance comparison](covariance.md). We kept the intercept, displacement basis, prior and inference settings fixed.

**Physical contrasts.** For each of 24 backgrounds, the archive contains three materials with the same background stiffness field. One has no inclusion. The other two place a stiff inclusion at A or B. All three follow the same 12 distinct nominal 5 mm presses under gravity with a fully bonded base, no floor plane and a fresh equilibrium for each press. The archive informed earlier research decisions and was excluded from fitting H.

Twelve backgrounds have inclusions reaching a pressable face. On the other twelve, the nearest pressable face is 10 mm away and every external face is at least 10 mm away. Each of 12 design cells combines one of two translation ranges, two sizes and three contrast tiers. Each cell contains one background per depth. **The backgrounds, exact shapes and paths differ between depths.** The comparison identifies an association. The [follow-up](nonlinearity.md) moves the inclusion in depth on the same background and path.

We measured A minus no inclusion and B minus no inclusion separately and averaged both results within background. A minus B tests localisation. Each action contributes 16 least-squares displacement coefficients from visible pixels. The primary analysis used each material’s own visibility mask and the updated H after 12 presses. The earlier H, shared mask, A minus B and step 6 were secondary comparisons. We whitened the path with the Cholesky factor of P, which already includes one contribution from camera noise. No further camera noise was added to the archived clean differences.

**Prespecified decisions.**

1. For each depth, a 95% interval for the signed gain α that excludes one indicates a directional mismatch. A buried-minus-touching interval excluding zero indicates a depth difference.
2. Directional confusion with the background requires positive lower bounds for both the extra normalised evidence loss from the orthogonal residual and its excess background response over a random direction.
3. Transfer of stiffness to the background requires a positive lower bound for the change in recovered smooth contrast and a negative upper bound for the change in sparse contrast. These are measured-minus-predicted comparisons with the inclusion location unknown to inference.
4. A joint interpretation requires both 2 and 3 to pass in the same group. A stronger effect for buried targets requires a separate depth comparison.

**Uncertainty.** All intervals are two-sided 95% percentile intervals from 10,000 bootstrap draws. The first panel resamples whole design cells with both depths and both models together. Posterior comparisons also resample matched inference seeds within each selected background, preserving both positions and all branches. The seed is 14310111. Eight inference seeds per background do not increase the number of physical samples. The 768-object replay uses 384 intact partner pairs and seed 13310111, with the subgroup denominator recalculated on each draw. The intervals have no familywise adjustment. We retained every background and object.

## Response strength and direction

Let d be the measured displacement increment and q the prediction Hδ for the log-stiffness change δ, both after whitening. The 12-step vectors have 192 entries. The signed gain is

**α = qᵀd / ‖q‖² = (‖d‖ / ‖q‖) cos(d, q).**

A gain below one means the measured component along q is weaker than predicted. The identity holds separately for each placement. Multiplying the two column averages would give a different statistic.

| Press 12 | Touching | Buried 10 mm | Buried minus touching |
| --- | ---: | ---: | ---: |
| Measured norm ‖d‖ | 8.174 [5.920, 10.462] | 4.524 [3.543, 5.679] | −3.650 [−5.803, −1.662] |
| Predicted norm ‖q‖ | 6.775 [4.551, 9.279] | 4.108 [3.035, 5.315] | −2.666 [−4.471, −1.042] |
| Mean of norm ratios | 1.338 [1.126, 1.555] | 1.159 [1.065, 1.264] | −0.179 [−0.430, 0.022] |
| Direction cosine | 0.691 [0.604, 0.770] | 0.543 [0.470, 0.616] | −0.147 [−0.240, −0.051] |
| Signed gain α | 0.933 [0.747, 1.149] | 0.623 [0.555, 0.689] | −0.310 [−0.557, −0.097] |
| Orthogonal residual ‖d − αq‖ | 4.898 [3.762, 6.093] | 3.598 [2.956, 4.318] | −1.300 [−2.422, −0.291] |
| Total error ‖d − q‖ | 5.748 [4.089, 7.684] | 3.950 [3.224, 4.730] | −1.798 [−3.405, −0.399] |

All 12 buried backgrounds had mean gains below one, ranging from 0.409 to 0.780. Leaving out one design cell at a time gave buried means from 0.609 to 0.642 and depth differences from −0.358 to −0.227. The geometric mean norm ratio was 1.272 [1.050, 1.502] at the surface and 1.141 [1.055, 1.238] when buried. Their buried-to-touching ratio of 0.898 [0.746, 1.061] does not establish a difference in magnitude scaling.

### Effect of updating H

| Press 12 | Touching | Buried 10 mm | Buried minus touching |
| --- | ---: | ---: | ---: |
| Old H, signed gain | 0.810 [0.584, 1.090] | 0.965 [0.871, 1.070] | 0.156 [−0.168, 0.431] |
| Old H, direction cosine | 0.427 [0.309, 0.535] | 0.573 [0.521, 0.623] | 0.145 [0.035, 0.262] |
| New minus old, predicted norm | 2.213 [1.459, 2.958] | 1.258 [0.949, 1.576] | −0.955 [−1.656, −0.313] |
| New minus old, direction cosine | 0.263 [0.135, 0.398] | −0.029 [−0.080, 0.019] | −0.293 [−0.433, −0.151] |
| New minus old, gain | 0.123 [−0.110, 0.372] | −0.342 [−0.462, −0.243] | −0.466 [−0.744, −0.216] |
| New minus old, total error | −1.843 [−3.069, −0.568] | 0.304 [0.084, 0.527] | 2.147 [0.809, 3.418] |
| New minus old, orthogonal residual | −2.191 [−3.320, −1.077] | −0.015 [−0.162, 0.112] | 2.176 [1.041, 3.329] |

The update increased predicted strength at both depths. At the surface, direction improved and total error fell. For buried targets, the predicted norm rose from 2.850 to 4.108 while the cosine changed from 0.573 to 0.543. Its difference interval includes zero. The old gain of 0.965 can result from a weak prediction compensating for poor alignment.

The step-6 depth difference in α was already −0.224 [−0.406, −0.065]. Using only the pixels visible in all three materials gave −0.310 [−0.557, −0.097] at step 12. For A minus B the gain was 0.893 [0.650, 1.141] at the surface and 0.519 [0.421, 0.605] when buried. The difference of −0.374 [−0.633, −0.123] also implicates the response used to separate locations.

## Evidence lost to an uncertain background

We built three versions of each reading by adding an increment to the same measured no-inclusion baseline y₀. The Newton background discrepancy therefore remains in all branches.

| Branch | Reading | Interpretation |
| --- | --- | --- |
| M | y₀ + q | Predicted increment |
| L | y₀ + αq | Measured projection along q |
| D | y₀ + d | Full measured increment |

M to L changes the component along q. L to D adds the orthogonal residual. The nonlinear posterior makes this decomposition order-dependent. L is a retrospective diagnostic that allows a negative α. In the analytic calculation, α uses only the selected prefix. In the particle replay L uses the full 12-step α, so its step-6 result has no online interpretation.

We supplied the true candidate and compared the change from y₀ in the log likelihood ratio for inclusion versus no inclusion. K uses the true background and U integrates the original three-component Gaussian background prior. The units are nats. **T = (K − U) / ‖q‖²** is evidence lost to an unknown background per unit of predicted energy. Its denominator stays fixed across branches. T measures evidence rather than detection probability.

| Press 12 | Touching | Buried 10 mm | Buried minus touching |
| --- | ---: | ---: | ---: |
| M, K (nats) | 64.992 [28.955, 113.749] | 20.921 [10.741, 33.360] | −44.071 [−85.903, −14.227] |
| M, U (nats) | 27.999 [14.918, 42.375] | 13.851 [7.526, 20.837] | −14.148 [−24.477, −3.801] |
| L, U (nats) | 24.658 [13.625, 36.423] | 8.717 [4.390, 13.742] | −15.941 [−26.259, −5.699] |
| D, K (nats) | 53.172 [30.016, 76.144] | 13.804 [6.302, 23.602] | −39.368 [−59.390, −19.475] |
| D, U (nats) | 21.620 [11.753, 32.147] | 7.670 [3.834, 12.096] | −13.950 [−23.300, −4.762] |
| D − L, extra loss (nats) | 3.038 [1.385, 4.831] | 1.047 [0.484, 1.816] | −1.991 [−3.851, −0.368] |
| M, intrinsic T | 0.438 [0.355, 0.527] | 0.315 [0.235, 0.402] | −0.123 [−0.258, −0.002] |
| D, measured T | 0.514 [0.368, 0.689] | 0.275 [0.202, 0.346] | −0.239 [−0.458, −0.059] |
| T change, D − M | 0.077 [−0.062, 0.219] | −0.040 [−0.070, −0.009] | −0.116 [−0.273, 0.029] |
| Projection, L − M | 0.007 [−0.115, 0.131] | −0.102 [−0.128, −0.081] | −0.109 [−0.235, 0.018] |
| Orthogonal residual, D − L | 0.070 [0.042, 0.100] | 0.062 [0.042, 0.083] | −0.008 [−0.050, 0.033] |
| Residual background response | 0.196 [0.169, 0.224] | 0.210 [0.188, 0.231] | 0.014 [−0.006, 0.036] |
| Random direction reference | 0.062 [0.061, 0.062] | 0.062 [0.061, 0.062] | 0.000 [−0.001, 0.001] |
| Excess over random | 0.134 [0.107, 0.162] | 0.148 [0.126, 0.169] | 0.014 [−0.006, 0.036] |

D and L have identical known-background evidence by construction. Integrating the background reduces the buried comparison from 8.72 nats in L to 7.67 in D. The normalised extra loss is 0.062, ranging from 0.054 to 0.067 in the leave-one-cell-out analysis. The total D − M change in T is negative because the loss of aligned signal already reduces known-background evidence from 20.92 to 13.80 nats. The projection contribution of −0.102 and the orthogonal contribution of +0.062 sum to −0.040. This decrease does not make the buried shape easier to detect.

For whitened H denoted by G, we used the smoother S = Σⱼ πⱼ[I − (I + G Bⱼ Gᵀ)⁻¹], with background covariances Bⱼ and mixture weights 0.4, 0.4, 0.2. We compared rᵀSr / ‖r‖² for r = d − αq against [tr(S) − qᵀSq / ‖q‖²] / (192 − 1), the equal-energy isotropic reference perpendicular to q. Buried targets gave 0.210 versus 0.062. Both depths passed the directional confusion criterion, with no clear evidence of stronger confusion for buried targets.

Holding the inclusion fixed at the true location and contrast, the forward response of the background posterior change projected onto d − q with coefficient 0.154 [0.117, 0.196] when buried and 0.239 [0.174, 0.320] at the surface. This quantifies how well the background fits an error direction. The buried change in background contrast inside versus outside the stiff region was only −0.0010 [−0.0075, 0.0057] times the true log contrast.

## Where the posterior assigns stiffness

In the shape-free sequential Monte Carlo (SMC) replay, inference received only actions and observations. Two chains carried 2,048 particles each. For each of 24 backgrounds, eight seeds of the form 14310101 + 1000 × background index + 20 × repeat index generated matched replays of the baseline and the six combinations of position and branch.

For each component of log stiffness we took the mean within the true stiff region minus the mean elsewhere, subtracted the corresponding difference in the no-inclusion replay and divided by the true log contrast. The two components can sum to less than zero or more than one. True-cell probability averages posterior probabilities on true stiff cells. Spatial average precision (AP) ranks all 216 cells per object. Neither score uses baseline subtraction. The table reports percentages, followed by differences in percentage points.

| Press 12 | Touching | Buried 10 mm | Buried minus touching |
| --- | ---: | ---: | ---: |
| D, Smooth background | 8.30 [4.43, 12.76] | 6.68 [4.71, 8.75] | −1.63 [−6.83, 3.28] |
| D, Sparse increment | 31.78 [16.68, 48.13] | 3.67 [0.86, 7.46] | −28.10 [−44.97, −13.05] |
| D, Total | 40.08 [26.17, 55.64] | 10.35 [6.33, 15.35] | −29.73 [−46.51, −15.50] |
| D, True-cell probability | 32.41 [17.84, 47.87] | 6.78 [1.94, 13.43] | −25.63 [−41.00, −11.71] |
| D, Spatial AP | 52.25 [36.28, 67.83] | 31.17 [17.31, 46.12] | −21.08 [−38.08, −3.31] |
| M, Smooth background | 6.75 [3.70, 10.77] | 5.51 [3.44, 7.90] | −1.23 [−5.37, 2.55] |
| M, Sparse increment | 38.90 [20.61, 57.44] | 16.27 [4.59, 30.09] | −22.63 [−38.85, −4.63] |
| M, Total | 45.65 [29.65, 61.83] | 21.78 [10.90, 34.84] | −23.86 [−38.58, −8.28] |
| M, True-cell probability | 41.35 [22.04, 60.80] | 20.93 [6.67, 38.05] | −20.42 [−37.54, −2.18] |
| M, Spatial AP | 70.85 [51.24, 87.88] | 59.13 [36.66, 81.36] | −11.72 [−32.81, 9.69] |
| L, Smooth background | 6.99 [4.05, 10.85] | 4.26 [2.77, 5.85] | −2.73 [−6.86, 0.92] |
| L, Sparse increment | 37.96 [19.12, 58.55] | 3.50 [0.59, 7.45] | −34.46 [−55.43, −15.49] |
| L, Total | 44.95 [26.97, 65.07] | 7.76 [3.99, 12.60] | −37.19 [−58.29, −19.05] |
| L, True-cell probability | 37.17 [19.93, 55.27] | 6.00 [1.34, 12.50] | −31.18 [−48.88, −14.50] |
| L, Spatial AP | 64.57 [46.53, 81.02] | 34.90 [18.31, 53.17] | −29.68 [−48.40, −10.15] |

Even in M, mean total contrast recovery was 21.78% for buried targets versus 45.65% on the surface. The initial gap can reflect weaker visibility, the prior and residual background error before any mismatch in the inclusion increment.

### Paired changes on the same paths

| Press 12 | Touching | Buried 10 mm | Buried minus touching |
| --- | ---: | ---: | ---: |
| D − M, Smooth background | 1.56 [−0.60, 4.46] | 1.16 [−0.05, 2.49] | −0.39 [−3.63, 2.10] |
| D − M, Sparse increment | −7.12 [−20.59, 4.53] | −12.60 [−23.97, −3.51] | −5.48 [−15.20, 4.41] |
| D − M, Total | −5.57 [−19.49, 6.20] | −11.44 [−22.03, −3.19] | −5.87 [−15.43, 3.60] |
| D − M, True-cell probability | −8.94 [−19.35, 0.12] | −14.15 [−26.80, −4.29] | −5.21 [−15.77, 6.21] |
| D − M, Spatial AP | −18.60 [−26.97, −10.49] | −27.96 [−40.98, −15.64] | −9.36 [−24.79, 4.51] |
| D − L, Smooth background | 1.31 [−0.81, 3.59] | 2.42 [1.69, 3.20] | 1.10 [−1.46, 3.40] |
| D − L, Sparse increment | −6.18 [−12.02, −0.91] | 0.18 [−0.33, 0.69] | 6.36 [1.05, 12.24] |
| D − L, Total | −4.87 [−9.81, −0.26] | 2.59 [1.94, 3.32] | 7.46 [2.90, 12.22] |
| D − L, True-cell probability | −4.76 [−9.76, 0.74] | 0.78 [0.08, 1.79] | 5.54 [0.52, 10.37] |
| D − L, Spatial AP | −12.32 [−18.63, −6.65] | −3.72 [−7.51, −0.49] | 8.60 [1.32, 16.07] |
| L − M, Smooth background | 0.24 [−0.96, 1.66] | −1.25 [−2.49, −0.07] | −1.50 [−3.14, 0.03] |
| L − M, Sparse increment | −0.94 [−16.70, 13.02] | −12.77 [−24.43, −3.64] | −11.83 [−23.34, −1.08] |
| L − M, Total | −0.70 [−15.94, 13.46] | −14.03 [−24.90, −5.75] | −13.33 [−25.14, −2.48] |
| L − M, True-cell probability | −4.17 [−15.96, 6.02] | −14.93 [−28.41, −4.58] | −10.75 [−20.82, −0.18] |
| L − M, Spatial AP | −6.28 [−12.54, 0.56] | −24.24 [−37.49, −12.37] | −17.96 [−34.74, −2.51] |

Most of the buried deficit appeared between M and L. Mean probability on true cells fell from 20.93% to 6.00% and AP from 0.591 to 0.349. Restoring the orthogonal residual increased true-cell probability to 6.78% while AP fell to 0.312. A small increase on those cells alone need not improve their ranking among all cells.

For buried targets D − L increased the smooth component by 2.42 points and changed the sparse component by +0.18 [−0.33, +0.69] points. D − M also shifted the whole background by 0.0225 [0.0035, 0.0420] log E. The overall shift and the local contrast difference address separate questions.

**The transfer criterion failed in both depth groups.** For buried targets the D − M smooth change was +1.163 [−0.047, +2.489] points and the sparse change was −12.60 [−23.97, −3.51]. The leave-one-cell-out estimates ranged from +0.74 to +1.50 and −13.73 to −8.51 points, respectively. At six presses the corresponding changes were +0.01 [−0.65, +0.75] and −2.28 [−4.03, −0.92]. Pooling depths passed the joint criterion with +1.359 [0.010, 2.872] and −9.861 [−21.357, −0.664] points. The pooled lower bound for the background is close to zero. The two components have no conservation constraint, so dividing their changes would not identify a causal transfer fraction.

## A separate replay within the same objects

We replayed the 768-object archive on random 5 mm paths and the recorded IG paths chosen by the updated H. O and N use identical noisy measurements for each path. The archive contained 238 objects with no inclusion, 12 with only inner stiff cells, 161 with only outer stiff cells and **357 with both**. We compare the inner 4³ cells of the 6³ grid with the remaining outer layer within each of these 357 objects, giving each object equal weight. A surface-touching inclusion in the first study can also contain inner cells.

| Press 12 | Inner | Outer | Inner minus outer |
| --- | ---: | ---: | ---: |
| Random, O, True-cell probability | 9.07 [7.85, 10.32] | 18.20 [16.33, 20.17] | −9.13 [−10.84, −7.52] |
| Random, N, True-cell probability | 9.84 [8.48, 11.24] | 22.18 [20.02, 24.33] | −12.34 [−14.40, −10.32] |
| Random, N − O, True-cell probability | 0.77 [−0.40, 1.95] | 3.97 [2.53, 5.46] | −3.20 [−4.92, −1.48] |
| IG, O, True-cell probability | 10.17 [8.84, 11.54] | 22.48 [20.35, 24.76] | −12.31 [−14.50, −10.19] |
| IG, N, True-cell probability | 13.73 [11.95, 15.54] | 31.50 [28.90, 34.22] | −17.77 [−20.37, −15.34] |
| IG, N − O, True-cell probability | 3.56 [1.90, 5.25] | 9.02 [7.09, 11.07] | −5.47 [−7.89, −3.22] |

The difference between inner and outer true-cell probabilities widened by 5.47 points on IG paths and 3.20 on random paths. Holding the paths fixed isolates the inference change on those observations. It does not compare the causal effect of the two policies.

The [covariance study](covariance.md) reported random-path mean centre probabilities of 2.513% with O and 1.751% with N, below the 2.773% true frequency. That calculation includes background cells and objects without inclusions. Here we condition on true stiff cells. A higher probability on those cells can coexist with a lower marginal probability across the centre. True-cell probability alone cannot measure calibration.

### Which component recovered local contrast?

This archive has no matching reading with the inclusion removed. The replay restored the true background from the original seed, verified it against the stored field and subtracted that background from the smooth term. For each region we used all non-inclusion cells of that object as the reference, divided by the true log contrast and reported percentages or percentage-point changes.

| Press 12 | Inner | Outer | Inner minus outer |
| --- | ---: | ---: | ---: |
| Random, N, Smooth background | 6.61 [5.55, 7.66] | 8.69 [7.52, 9.86] | −2.09 [−3.54, −0.67] |
| Random, N, Sparse increment | 7.31 [6.04, 8.60] | 20.41 [18.19, 22.70] | −13.10 [−15.30, −11.00] |
| Random, N, Total | 13.91 [12.29, 15.50] | 29.10 [26.74, 31.48] | −15.19 [−17.76, −12.63] |
| Random, N − O, Smooth background | 0.75 [0.03, 1.44] | 0.69 [−0.02, 1.42] | 0.06 [−0.72, 0.83] |
| Random, N − O, Sparse increment | 1.11 [−0.17, 2.43] | 3.88 [2.13, 5.67] | −2.77 [−4.69, −0.85] |
| Random, N − O, Total | 1.86 [0.46, 3.33] | 4.57 [2.95, 6.21] | −2.71 [−4.65, −0.83] |
| IG, N, Smooth background | 7.46 [6.41, 8.50] | 9.41 [8.21, 10.59] | −1.95 [−3.29, −0.62] |
| IG, N, Sparse increment | 11.07 [9.35, 12.87] | 29.64 [26.96, 32.39] | −18.57 [−21.20, −16.11] |
| IG, N, Total | 18.53 [16.51, 20.56] | 39.05 [36.37, 41.82] | −20.52 [−23.43, −17.79] |
| IG, N − O, Smooth background | 0.03 [−0.80, 0.87] | −0.35 [−1.36, 0.67] | 0.38 [−0.66, 1.44] |
| IG, N − O, Sparse increment | 4.09 [2.28, 5.94] | 8.22 [5.84, 10.69] | −4.14 [−6.77, −1.57] |
| IG, N − O, Total | 4.12 [2.26, 6.08] | 7.88 [5.85, 9.98] | −3.76 [−6.32, −1.26] |

On IG paths, the updated model recovered 11.07% of the contrast in the inner region through the sparse component versus 29.64% in the outer layer. The change in smooth contrast between models differed by only +0.38 [−0.66, +1.44] points between regions. This larger replay provides little support for substantial preferential reassignment to the interior background.

## Reproduce the statistics

Run this command from the repository root with NumPy installed.

```sh
python results/depth_response/check.py
```

The [checker](../results/depth_response/check.py) uses the released weights to rebuild 576 gains, validate the seven replay inputs and reconstruct all 4,212 estimates, their confidence intervals and the reported leave-one-cell-out ranges. It uses the saved per-background or per-object statistics for the bootstrap. It does not rerun Newton or sample a new posterior.

| Archive | Contents |
| --- | --- |
| [Study](../results/depth_response/study.json) and [decisions](../results/depth_response/result.json) | Original registration metadata and full summary by depth, mask, step, model and path. The protocol hash identifies the original registration. This English report restates the criteria. |
| [Triplets](../results/depth_response/tri.npz) and [replay inputs](../results/depth_response/readings.npz) | Material fields, paths, individual and shared-mask displacement coefficients, seven observation branches in order 0, AD, AM, AL, BD, BM, BL. |
| [Response rows](../results/depth_response/response.csv) and [vectors](../results/depth_response/response.npz) | Placement-level scores and aggregated background vectors. `AB` means A minus B. `own` and `common` distinguish the visibility masks. |
| [Posterior contrasts](../results/depth_response/twin.npz) and [mixed objects](../results/depth_response/natural.npz) | Seed-matched contrasts and partner-ordered object scores. R denotes the random path and NA the archived updated-model IG path. |
| [Intervals](../results/depth_response/effects.csv), [audit](../results/depth_response/audit.json) and [timing](../results/depth_response/runtime.json) | Values at six and twelve presses in native units. Multiply fractions and their differences by 100 to match percentage tables. Timing omits worker identifiers and the private archive digest. |

Seven A100 workers completed 1,344 triplet replays and 3,072 fixed-path replays, totalling 52,992 updates. Processing took 710.5 seconds of elapsed time and 0.78 GPU hours, excluding setup. All 6,144 archived probability maps matched exactly. The independent audit recomputed 72 quantities in unwhitened coordinates with maximum discrepancy below 9.17 × 10⁻¹⁵ and 26 intervals with maximum endpoint discrepancy below 6.67 × 10⁻¹⁶.

**Two implementation notes.** The first export stopped before writing a score because the design and response both used the field name `ratio`. The export now preserves the stiffness multiplier as `material_ratio` and the response norm ratio as `ratio`. The later audit initially failed on a batched quadratic form. It was corrected to compute one scalar per Gaussian component. The sealed scores remained unchanged in both cases.

**Scope.** These results show a weakness in response alignment for buried targets and only partial overlap with smooth background variation. The [controlled follow-up](nonlinearity.md) tests the depth association on matched backgrounds and examines repeatability before attributing response errors to material nonlinearity.
