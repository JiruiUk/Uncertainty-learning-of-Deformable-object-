# Protocol for testing nonlinearity and spatial identifiability on fixed paths

16 December 2026 · [Study report](nonlinearity.md) · [Preceding depth study](depth-response.md)

## Original preregistration

The team registered this design in London before generating the materials, starting Newton or inspecting the outcomes. This English edition preserves the original decisions. The [exploratory addendum](#exploratory-addendum) was written after the primary results were available.

The SHA-256 digest of the original registration was `5065736f774e946226048161b9b4dc1bcf17ece88b9d10d49ba719374858e79f`. This digest identifies the original document before translation.

The study extends the depth analysis and a [comparison in which the true inclusion mask was supplied](known-mask.md). Separate the information available in camera measurements from the information the forward model can use. Vary inclusion depth, stiffness contrast and the presence of a second inclusion under matched conditions.

Keep the deployed sensitivity matrix *H*, its original joint error covariance *P*, the three-component background mixture, the sparse prior, sequential Monte Carlo (SMC), information gain (IG) and all thresholds frozen. Use the matrices for analytical comparisons only. Do not fit, tune or change the inversion method or run a new closed-loop policy. Two-choice accuracy is conditional on the supplied candidates. Detecting an unknown inclusion requires a separate test.

### Acquisition

Draw 24 new backgrounds from the original smooth three-component mixture with stream `[13310101, 2, 1441]`. Check material signatures against earlier studies and the new batch. The 60 mm cube has 6 × 6 × 6 cells, each 10 mm on a side.

For each background, apply the same 12 nominal 5 mm presses to every material condition. Balance all 75 deep actions across backgrounds with stream `[14410101, 2]`. Each path uses each of five faces and five position indices two or three times and each loading direction four times. The path uses 12 distinct face–position pairs.

Bond the entire base, enable gravity and omit the ground plane. Hard-reset before every press. Hold the probe clear of the gel while the gel settles using the original convergence criteria, for up to 8 s of simulated time. Define the reference surface and indentation from the equilibrium state and retain its prestress. Keep nominal actions fixed while allowing the realised probe trajectories to differ. Record trajectory differences and visibility. Stop to investigate any numerical failure. Do not omit a group or replace an object.

### Matched inclusions

Place A in the central region. Its footprint covers the two central cells on one horizontal axis and one central column on the other. The small inclusion is one layer thick and occupies two cells. The large inclusion is two layers thick and occupies four. For A, the distance from its top to the top face is also the minimum distance to any exterior face.

| Depth of A below the top face | Small A to bonded base | Large A to bonded base |
| --- | ---: | ---: |
| 0 mm | 50 mm | 40 mm |
| 10 mm | 40 mm | 30 mm |
| 20 mm | 30 mm | 20 mm |

Create B by translating A horizontally by 20 mm, leaving a one-cell gap between the two inclusions. B lies 10 mm from the nearest side face. Its depth label refers only to the top face. Assign three backgrounds to each combination of two volumes and four translation directions, using permutation stream `[14410101, 1]`. For each action, record the minimum distance from the nominal contact point to the inclusion bounding box. Report top and side presses separately. Distances to the bonded base and side faces can also affect the response.

Use 17 runs per background. Multiply the local background Young's modulus by each specified contrast. Translation preserves relative contrast and can change absolute stiffness.

| Zero-based run indices | Material condition |
| --- | --- |
| 0 | Background alone |
| 1–5 | Depth 0 mm, in order A at 2×, A at 6×, A at 18×, B at 6×, both at 6× |
| 6–10 | Same sequence at 10 mm |
| 11–15 | Same sequence at 20 mm |
| 16 | Exact material repeat of run 7, A at 10 mm and 6× |

The repeat estimates numerical variability and counts only once in the number of independent backgrounds. The complete design requires 4,896 presses. Budget about six Newton GPU-hours with up to eight A100 GPUs on EIDF, scheduling by background. Archive the simulated measurements and verify the entire panel before scoring.

### Measurements and noise model

The primary endpoint is press 12. Also analyse the first six presses. For each action and background, use the nominal pixels visible in all 17 runs to obtain the original 16 coefficients by ordinary least squares. Check the readout with each run's own visibility mask as a sensitivity analysis.

Let *d* denote the Newton readout with the inclusion minus the readout of the same background alone. The predicted increment is *q* = *Hδ*, where *δ* is the true log stiffness increment. The frozen joint covariance *P* incorporates camera noise once. *R* is the camera covariance propagated through the common pixel readout. The camera model uses a standard deviation of 0.35 px and a spatially correlated component accounting for 20% of the variance within each camera, with a 10 mm length scale.

Compute the response diagnostics directly from the saved readouts without injecting measurement noise. In the two-choice tests, score all decision rules under the same camera noise model.

### Single-inclusion response

Whiten *d* and *q* using *P*. At each depth measure the response per unit log contrast, ‖*d*‖ / log(*c*), where *c* is the local stiffness multiplier. Compare the 18× response per unit log contrast to the 2× value and report the intermediate 6× value. The primary depth is 10 mm.

- An upper confidence bound below 1 for the geometric mean ratio supports a sublinear response. An upper bound below 0.8 indicates substantial attenuation.
- Report the change in the response vector per unit log contrast, the cosine between the two endpoint vectors, the two slopes over equal log intervals and their norm ratio. Curvature and rotation of the response can both contribute. Do not extrapolate to an infinitely stiff inclusion.
- Compare norms, direction cosines and signed gain α = *q*ᵀ*d* / ‖*q*‖² at fixed background, shape, contrast and path. The primary depth comparison is 10 mm minus 0 mm at 6×. Use 20 mm minus 0 mm and other contrasts as secondary comparisons. A negative upper confidence bound on the primary gain difference indicates lower gain at depth.
- Treat changes in visibility, settling and the realised probe motion as part of the observation process.

### Two-inclusion interaction

At 6× contrast, measure the residual *r* = *d*<sub>AB</sub> − *d*<sub>A</sub> − *d*<sub>B</sub>. Divide its norm by √(‖*d*<sub>A</sub>‖² + ‖*d*<sub>B</sub>‖²). The primary comparison uses a top distance of 10 mm.

Count the raw departure from additivity as substantial only if the lower confidence bound for this ratio exceeds 0.10 and the lower bound for the normalised residual norm minus the similarly normalised repeat difference exceeds zero. The 0.10 threshold is an engineering criterion for this study.

Report the projection of *r* onto the summed single-inclusion response and the change in gain for A when B is present. Check common pixels and individual visibility masks. A repeat quantifies the reproducibility of the solver and reset sequence. Discretisation and contact geometry can still influence the measurements.

### Spatial discrimination

The primary test compares equally likely placements A and B at 10 mm depth and 6× contrast. With full common pixels, let *d′* be the camera-whitened distance between the two Newton responses, using the covariance of one observation. The optimal conditional accuracy is Φ(*d′*/2), where Φ is the standard normal cumulative distribution function.

Evaluate the following sequence of decision rules.

1. Use the complete common pixel observations and the two Newton templates.
2. Apply the original 16-dimensional least-squares readout and use the two projected Newton templates.
3. Use the direction predicted by *H*, camera weighting from *R* and the true midpoint.
4. Use the direction predicted by *H*, weighting from *P* and the true midpoint.
5. Replace the midpoint with the model prediction given the true background.
6. Integrate over the original three-component Gaussian background prior.

Evaluate the first five rules analytically under camera noise. For the final rule, reuse 512 camera draws across the two true placements, using 256 antithetic pairs with stream `[14410102, background index, press count]`. Only camera noise varies around each fixed Newton reading. Report differences in accuracy across stages and the fraction of full-pixel squared separation retained in the positive direction. Count reversed directions as zero retention.

| Outcome | Registered decision |
| --- | --- |
| Evidence of unused signal | The lower bound on full-pixel accuracy is at least 80% and the lower bound on full-pixel accuracy minus the final rule exceeds 10 percentage points. |
| Weak signal at this budget | The upper bound on full-pixel accuracy is below 80%. |
| Unresolved | All other outcomes. |

The final comparison includes uncertainty about the background. Direct attribution of a loss to the surrogate or its weighting requires known candidates and a known background. Also compare A with the background alone, A with B at each depth, A plus B with B alone, and all three pairs of depths for A at each contrast. Inclusion detection and the detection of an additional inclusion address different questions from localisation.

### Statistics and safeguards

Compute paired differences within each background. Resample the 24 complete backgrounds with equal weights 10,000 times using seed `14410111`. Report two-sided 95% percentile intervals. Estimate ratios of response strengths and slopes by averaging logs and exponentiating. For other quantities use arithmetic means.

Report numerical repeatability explicitly. If a ratio denominator is at most 10⁻¹², suspend interpretation of that ratio and retain the case. Interpret the primary questions separately without claiming family-wide significance. Supplied candidates simplify the problem. Balanced random paths cannot establish an upper bound for the best policy. Locations are translations on the material grid. Keep this batch out of training and seal the data, software and scores in stages. Keep the registered rules unchanged after inspecting outcomes.

## Exploratory addendum

**Written on 16 December 2026 after primary scoring and independent verification, before computing the supplemental comparisons.** The repeat difference was similar in magnitude to the weak inclusion signal. The checks below address interpretation of the original results. They leave all registered decisions intact and require no new simulations or model changes.

1. **Use the repeat as a negative control.** Compare settling time, contact point, realised trajectory and readout across two runs with the same background, 10 mm location, 6× stiffness and 12-press path. Compute the camera distance *d′* and apparent Φ(*d′*/2) for two nominally identical conditions. Use the first A and B pixel templates to estimate A recall on the repeat of A. B has no repeat, so balanced accuracy across runs cannot be estimated.
2. **Compare squared distances at equal expected numerical variance.** Assume independent, zero-mean solver fluctuations with common covariance across runs. Let *D* be the *P*-whitened squared distance between the two repeats. For a linear combination with coefficients *w* summing to zero, compare the squared norm with (Σ *w*ᵢ² / 2)*D*. Use 2*D* for the two-inclusion residual, 3*D* for the second difference at equally spaced log contrasts and [1 + *k*² + (*k* − 1)²]*D*/2 for linear extrapolation from 2× to 18×, with *k* = log(18) / log(2). Also check single-inclusion signals and location differences. Retain negative estimates and report signed means with paired intervals. Only one condition was repeated, so equal covariance at other depths and contrasts is an unverified assumption.
3. **Project onto directions fixed by H.** Compare gain at 18× versus 2×, project the interaction residual onto the sum predicted by *H* and recompute the 6× gain difference between 10 and 0 mm with the repeat. These reference directions are independent of fluctuations in the measured Newton responses.

Reuse the original 24 backgrounds and paired bootstrap. The additional analyses make no new family-wide significance claims.

[Primary results](../results/nlpair/result.json) · [Sensitivity analysis](../results/nlpair/repeat_check.json) · [Full report](nonlinearity.md)
