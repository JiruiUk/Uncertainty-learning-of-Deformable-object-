# What changes when the true inclusion mask is known?

16 December 2026 · [Six- and twelve-press estimates](../results/known_mask/results.json) · [Independent numerical audit](../results/known_mask/audit.json) · [Depth and response direction](depth-response.md)

**Knowing which cells were stiff helped far more than knowing the entire background field.** After twelve random presses, the inferred stiffness in the true inclusion region rose from **16.62 to 48.60 kPa** when the estimator received the exact mask. Providing only the exact background raised it to **17.10 kPa**. The true geometric mean was **62.86 kPa**. Even knowing both the mask and background left a substantial error at high stiffness contrast.

This retrospective study used **Afit**, a forward model that jointly estimates the intercept and sensitivity matrix by regression. Afit is a separate experimental model. Its fitted sensitivity describes variation across training materials and need not equal a physical derivative at 10 kPa. The experiment labels A–D below name information conditions. Every condition used Afit. The study made no changes to the deployed estimator.

## Plan and scope

The original Afit results were already known when the additional comparisons were registered. The design reused all 530 positive objects from the 768-object archive, without excluding weak signals. For each object all four conditions used its original sequence of random 5 mm presses, Newton displacement features, camera noise, joint covariance and generating prior. We used the first twelve presses for the main comparison and the first six as a secondary check. No additional Newton observations, model fits, action choices or threshold changes were made.

The field is x = log(E / 10 kPa) = b + cm. Here b is the smooth background field before the inclusion is added, m is a binary mask that may contain multiple regions, and c is an object-wide log stiffness contrast. In all four conditions **c is unknown**. The study restored the true background from the original generator and verified the recombined field and mask against the archive for all 768 objects.

| Condition | Information supplied to inference | 6 presses, kPa | 12 presses, kPa | 12-press log bias [95% CI] | 12-press log RMSE [95% CI] | Underestimated |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Neither field nor mask | 14.795 | 16.624 | −1.3301 [−1.3844, −1.2761] | 1.4747 [1.4184, 1.5306] | 527/530 |
| B | True background, even beneath the inclusion | 14.890 | 17.104 | −1.3016 [−1.3537, −1.2505] | 1.4367 [1.3842, 1.4903] | 526/530 |
| C | True inclusion mask | 52.575 | 48.599 | −0.2573 [−0.3077, −0.2077] | 0.6357 [0.5918, 0.6804] | 343/530 |
| D | True background and mask | 54.183 | 51.649 | −0.1964 [−0.2442, −0.1495] | 0.5731 [0.5315, 0.6150] | 322/530 |

For every object, the score first averages the posterior mean log modulus over its true inclusion cells. Bias is estimate minus truth. RMSE is the square root of the mean squared error of those region means across objects. Objects have equal weight. The kPa values equal 10 times the exponential of the group mean log-relative stiffness, a geometric mean. The separate voxel RMSE in the archive averages within-object root mean squared voxel errors.

The paired bootstrap resampled all 384 original partner pairs 10,000 times with seed 13310111. Of these pairs, 342 contained at least one positive object. Each draw recomputed the number of positive objects in the denominator. Intervals are two-sided percentile intervals conditional on the fitted model. All mechanism comparisons are descriptive.

## Which information reduced error?

| Press 12 comparison | Change in bias | Change in RMSE | Objects with smaller absolute error (%) |
| --- | ---: | ---: | ---: |
| B − A | 0.0285 [0.0092, 0.0478] | −0.0380 [−0.0576, −0.0186] | 51.13 [46.89, 55.37] |
| C − A | 1.0728 [1.0460, 1.1002] | −0.8390 [−0.8727, −0.8045] | 94.53 [92.58, 96.30] |
| D − C | 0.0609 [0.0401, 0.0816] | −0.0626 [−0.0857, −0.0403] | 57.74 [53.44, 61.86] |
| D − B | 1.1052 [1.0759, 1.1343] | −0.8637 [−0.8999, −0.8264] | 94.72 [92.82, 96.52] |
| D − A | 1.1336 [1.0991, 1.1678] | −0.9016 [−0.9415, −0.8597] | 95.09 [93.27, 96.81] |
| C − B | 1.0443 [1.0138, 1.0752] | −0.8011 [−0.8381, −0.7636] | 94.91 [93.02, 96.63] |

The mask reduced absolute error for 94.53% of objects in C compared with A. The interaction in signed bias, D − C − B + A, was 0.0324 [0.0150, 0.0494]. The effects overlap. Providing a mask reveals existence, location, shape, volume and number of components together. The C − A difference cannot isolate centroid error or assign a causal share to any one factor.

### Conditioning and computation

Each displacement vector contains 16 coefficients per action. Stack the selected observations in y and let r = y − μ, with intercept μ, sensitivity matrix H and joint covariance S that includes camera error and cross-contact terms. The likelihood for r is Gaussian with mean Hx and covariance S.

- **A** integrates the original three-component Gaussian background mixture and samples sparse inclusion masks with two chains of 2,048 particles each. The reported means integrate the weighted posterior, including the empty mask. The archived sampled map was verified separately.
- **B** uses r − Hb and the original S. The sparse prior, proposal, tempering procedure, particle counts and random seeds match A. Neither A nor B receives an inclusion label.
- **C** fixes the true mask. With h = Hm and background component covariance Vⱼ, the conditional observation mean is ch and the marginal covariance is S + HVⱼHᵀ. The calculation retains the Gaussian normalisation for each component and averages the conditional background means over components and contrasts.
- **D** fixes both b and m. With I = hᵀS⁻¹h and z = hᵀS⁻¹(r − Hb) / I, the posterior for c is a normal distribution with location z and variance parameter 1/I truncated to the original uniform log-contrast prior. Denote its mean by f(z).

The known-mask calculations used 192-point Gauss–Legendre integration and were checked with 384 points. Finite particle error in A and B can contribute to the measured advantage of fixing the mask.

## Why knowing the background helps little

At press 12, A overestimated the pre-inclusion background inside the true mask by 0.1451 log units. Its inferred local increment was 0.3561. Supplying the background raised that increment to 0.5296 but removed the positive background error. The net change in the inferred local log modulus was only 0.0285. The mean bias of A across all cells was −0.0132 [−0.0269, 0.0007]. It was 0.0383 [0.0247, 0.0520] outside the inclusion.

| Posterior diagnostic at press 12 | A | B |
| --- | ---: | ---: |
| Probability of any inclusion | 0.6493 [0.6246, 0.6736] | 0.7655 [0.7383, 0.7919] |
| Mean probability on true inclusion cells | 0.1738 [0.1576, 0.1898] | 0.2712 [0.2512, 0.2911] |
| Mean log contrast given a nonempty mask | 1.6682 [1.6285, 1.7088] | 1.7074 [1.6659, 1.7487] |
| True mean log contrast | 1.8312 [1.7711, 1.8919] | 1.8312 [1.7711, 1.8919] |
| Effective log increment within the true mask | 0.3561 [0.3174, 0.3950] | 0.5296 [0.4838, 0.5751] |
| Change after conditioning on existence alone | 0.0213 [0.0181, 0.0249] | 0.0257 [0.0220, 0.0298] |
| Mean absolute gap between chains, log units | 0.0334 [0.0280, 0.0390] | 0.0502 [0.0440, 0.0565] |

In A the geometric mean contrast conditional on an inclusion was about 5.30× against a true 6.24×. The model assigned 64.9% probability to an inclusion somewhere, but only 17.4% mean cell probability within the true region. Conditioning the same posterior on a nonempty mask raised estimated stiffness to just 16.98 kPa. Knowing the actual mask raised it to 48.60 kPa.

Let Z be posterior probability of a nonempty mask, T the conditional mean log contrast given a nonempty mask, R the posterior mean of c multiplied by the fraction of the true region covered by the sampled mask, and c* the true log contrast. The exact gap between true and estimated regional log modulus is the sum of the following terms. R retains the joint dependence between contrast and mask.

| Contribution to truth minus estimate | A | B |
| --- | ---: | ---: |
| True minus estimated background in the inclusion | −0.1451 [−0.1640, −0.1259] | −0.0000 [−0.0000, 0.0000] |
| Conditional contrast error, c* − T | 0.1630 [0.1105, 0.2152] | 0.1238 [0.0735, 0.1745] |
| Empty-mask contribution, (1 − Z)T | 0.4680 [0.4374, 0.4993] | 0.2996 [0.2663, 0.3336] |
| Incomplete overlap of nonempty masks, ZT − R | 0.8441 [0.8023, 0.8864] | 0.8782 [0.8381, 0.9197] |

In A these terms sum to 1.3301 log units before rounding. The largest term is incomplete overlap. This accounting identity describes one joint posterior. Removing empty masks or fixing the support also changes the other terms.

## Residual mismatch with the mask and background fixed

For D, projecting Newton readings before adding camera noise onto h gives the unrestricted path-specific estimate cₒₚₜ = hᵀS⁻¹(y_clean − μ − Hb) / I. The mean difference from truth was −0.2805 [−0.3366, −0.2266] log units. It was negative in 68.1% of objects. The original camera noise contributed −0.0025 [−0.0238, 0.0188] on this axis.

Under the matched Gaussian likelihood, z given c* has mean c* and variance 1/I. The expected bias and squared error of f(z) were integrated with 128-point Gauss–Hermite quadrature and checked with 64 points. Matched RMSE takes the square root after averaging squared errors over objects and noise. The camera-only sensitivity check removes the clean Newton residual while retaining the original camera perturbation. These diagnostics use only observed actions.

| Press 12, condition D | Bias [95% CI] | RMSE [95% CI] |
| --- | ---: | ---: |
| No presses, prior midpoint | 0.0103 [−0.0504, 0.0704] | 0.7137 [0.6859, 0.7395] |
| Matched likelihood | 0.0016 [−0.0155, 0.0185] | 0.3175 [0.3034, 0.3323] |
| Camera noise only | 0.0024 [−0.0171, 0.0216] | 0.2277 [0.2071, 0.2485] |
| Newton measurements | −0.1964 [−0.2442, −0.1495] | 0.5731 [0.5315, 0.6150] |
| Newton minus matched | −0.1980 [−0.2389, −0.1574] | 0.2555 [0.2138, 0.2966] |

The registered contrast strata divide the original log prior into equal thirds. Even the matched likelihood shrinks estimates toward the prior centre at high contrast. The discrepancy between Newton and the matched reference becomes larger in the higher strata.

| True stiffness multiplier | Objects | Projection bias | Newton bias | Matched bias | Newton minus matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.863–4.200 | 184 | −0.1446 [−0.2010, −0.0884] | 0.0887 [0.0414, 0.1354] | 0.1632 [0.1382, 0.1899] | −0.0745 [−0.1144, −0.0341] |
| 4.200–9.468 | 168 | −0.2463 [−0.3341, −0.1584] | −0.1628 [−0.2336, −0.0905] | −0.0008 [−0.0070, 0.0053] | −0.1620 [−0.2328, −0.0894] |
| 9.468–21.345 | 178 | −0.4533 [−0.5733, −0.3331] | −0.5229 [−0.6121, −0.4349] | −0.1632 [−0.1872, −0.1409] | −0.3597 [−0.4439, −0.2780] |

In the fixed sequence of prior shrinkage, clean residual and camera noise, D’s mean signed error decomposed into 0.0018 [−0.0131, 0.0165], −0.2028 [−0.2421, −0.1636] and 0.0045 [−0.0064, 0.0154]. These contributions depend on the sequence because the truncated posterior mean is nonlinear. The direct projection cₒₚₜ − c* is independent of this ordering.

## Did six more presses help?

| Condition | Change in bias, press 12 minus 6 | Change in RMSE, press 12 minus 6 |
| --- | ---: | ---: |
| A | 0.1165 [0.0978, 0.1356] | −0.1182 [−0.1374, −0.0995] |
| B | 0.1386 [0.1172, 0.1608] | −0.1349 [−0.1575, −0.1129] |
| C | −0.0786 [−0.1045, −0.0533] | −0.0047 [−0.0314, 0.0219] |
| D | −0.0479 [−0.0703, −0.0253] | −0.0037 [−0.0299, 0.0221] |

For D the prior midpoint alone produced a group mean of 63.51 kPa, close to the true 62.86 kPa despite considerable object-level error. Twelve presses improved RMSE over that baseline by −0.1407 [−0.1876, −0.0925] in signed difference. From six to twelve presses the additional improvement in D was uncertain, while the reduction in A was clear. This pattern is consistent with later observations improving the estimated support.

## Limits and audit

The model had already been evaluated on these objects. This diagnostic cannot establish independent generalisation, active-policy performance or performance specifically on fully buried targets. Forward-model error may itself worsen mask inference. These four conditions cannot separate limited sensor information from surrogate mismatch as causes of poor localisation. The high-contrast trend alone cannot identify saturation, discretisation error or an intercept error. The [controlled study](nonlinearity.md) examines depth and nonlinearity with repeated measurements.

The original Afit sampled outputs reproduced exactly. At twelve presses the integrated mean differed from the sampled mean by 0.0002 log units. Similar chain estimates cannot rule out a mode missed by both chains. An initial known-mask run stopped before output because a path import was missing. It restarted after the import was restored, with no changes to inputs or calculations. The [audit](../results/known_mask/audit.json) checked the conditional normal formula and paired intervals, with maximum absolute differences below 3.2 × 10⁻¹⁴ and 2.0 × 10⁻¹⁵ respectively. The released [aggregate results](../results/known_mask/results.json) contain the original numerical outputs. The experimental Afit checkpoint and individual posterior draws are excluded.
