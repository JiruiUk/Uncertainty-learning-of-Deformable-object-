# How much of a buried inclusion's signal can the forward model use?

16 December 2026 · Fully bonded base under gravity · [Protocol and exploratory addendum](nonlinearity-protocol.md) · [Estimates and confidence intervals](../results/nlpair/effects.csv) · [Registered decisions](../results/nlpair/result.json) · [Repeat analysis](../results/nlpair/repeat_check.json)

**The strongest finding is a systematic error in how the sensitivity matrix *H* represents position.** Moving a 6× inclusion from the surface to 10 mm below it reduced the measured gain along the predicted direction from 1.246 to 0.574. The paired difference was −0.672 [−0.774, −0.567]. Substituting a second run of the buried condition gave −0.619 [−0.723, −0.516]. This agrees with the [earlier depth study](depth-response.md) on different objects. This time the comparison held background, shape, relative stiffness and nominal actions fixed.

**Some position information survives at depth.** With 12 presses, the frozen model distinguished two positions 20 mm apart horizontally at a depth of 10 mm with 84.02% accuracy. It distinguished central inclusions at depths of 10 and 20 mm with 69.91% accuracy. Both tests supplied the shape, contrast and two candidate locations and integrated over the unknown background. The positions differ in separation and proximity to the sides. Real searches must also infer the number, size, contrast and location of inclusions.

**Strong material nonlinearity remains unconfirmed.** The raw response norms met the registered criteria for sublinearity and two-inclusion interaction. However, repeating the very same material produced variation comparable to the signal from a weak inclusion. After accounting for how many readings entered each comparison, the intervals for excess curvature and interaction energy both included zero. The raw ratios alone give insufficient grounds for choosing a more complex nonlinear surrogate.

![After 12 presses the measured gain drops sharply between surface and buried inclusions. The figure also compares raw strength, two-inclusion residuals and conditional position accuracy.](../results/nlpair/overview.png)

## 1. Matched design and execution

We measured how the camera observations changed when we moved or stiffened an inclusion within one background. We then quantified the fraction of that change the forward model could use. The corrected matrix *H*, original joint covariance *P*, prior, sequential Monte Carlo (SMC) settings, information gain (IG) rule and thresholds stayed frozen. We used the matrices for analytical diagnostics. We did not retrain, tune, replan or compare closed-loop strategies.

**Acquisition.** Each of [24 new backgrounds](../results/nlpair/design.json) had 16 distinct material fields and one exact repeat. All 17 conditions shared a balanced random path of 12 nominal 5 mm presses across five accessible faces, five positions and three loading directions. Each press began with a hard reset and a fresh gravity settling phase. The entire base was bonded, with no ground plane. The nominal action stayed the same across materials, while the settled contact point and actual probe trajectory could change.

**Geometry.** The 60 mm cube contained 6 × 6 × 6 cells measuring 10 mm on each side. Inclusion A occupied two or four central cells. Its upper boundary lay 0, 10 or 20 mm below the top face. These distances also gave its minimum clearance to any face. Clearance to the bonded base was 50, 40 or 30 mm for the smaller inclusion and 40, 30 or 20 mm for the larger one. The local Young's modulus was multiplied by 2, 6 or 18.

Inclusion B had the same shape as A, shifted horizontally by 20 mm. Its nearest side face was 10 mm away, so a depth label of 20 mm for B applies only to the top face. Each combination of two volumes and four translation directions occurred in three backgrounds. The absolute stiffness could change with the local background even when the relative contrast stayed constant.

**Execution.** The [EIDF run log](../results/nlpair/runtime.json) records 4,896 presses across eight A100 GPUs, with no missing observations or replacements. The total was 5.59 GPU-hours. Elapsed acquisition time was 46 minutes 35 seconds, excluding queue and startup time. Mean simulated settling time was 1.295 s and the maximum was 1.750 s. The minimum determinant of the deformation gradient was 0.815. The archive SHA-256 matched at transfer.

**Readout.** We retained the nominal pixels visible in all 17 conditions, at least 99.25% in every comparison, and fitted the original 16 coefficients per press by ordinary least squares. For 6× A at depths of 0, 10 and 20 mm, the mean minimum distances from nominal contact point to inclusion were 22.82, 21.60 and 22.38 mm. Relative to the background alone, mapped contact points after settling shifted by 0.120, 0.120 and 0.131 mm on average. Root mean square (RMS) differences in probe trajectory averaged 0.284, 0.287 and 0.277 mm. The displacement measurements therefore include the effects of contact geometry and probe motion. See the [contact and visibility records](../results/nlpair/contacts.csv).

**Statistics.** Press 12 was primary and press 6 secondary. All intervals are two-sided 95% percentile intervals from 10,000 paired bootstrap samples of the 24 complete backgrounds. Presses and pixels from one background stayed together. We used geometric means for paired ratios of strengths and slopes and arithmetic means otherwise. Each primary question has its own decision rule. We make no family-wide significance claim.

## 2. How location changes the response along H

Let *d* denote the difference between Newton readouts with and without the inclusion in the same background. Let *q* be the prediction from applying *H* to the true change in log Young's modulus. After whitening both vectors with *P*, the signed gain is α = *q*ᵀ*d* / ‖*q*‖².

At α = 1, the measured component along the predicted direction matches the prediction. Displacements orthogonal to that direction can increase the total norm without increasing α. This distinction explains how a substantial deformation can provide weak evidence for the predicted inclusion.

| Depth of A at 6× | Measured norm | Predicted norm | Direction cosine | Gain α [95% CI] | Top only α | Sides only α |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 mm | 12.395 | 8.922 | 0.891 | 1.246 [1.172, 1.315] | 1.312 | 0.538 |
| 10 mm | 4.133 | 3.246 | 0.448 | 0.574 [0.466, 0.683] | 0.713 | 0.439 |
| 20 mm | 3.612 | 2.773 | 0.418 | 0.550 [0.455, 0.649] | 0.661 | 0.529 |

At 10 mm the measured norm exceeded the predicted norm, yet the responses aligned poorly. The gain difference between 10 mm and the surface was already −0.409 [−0.556, −0.268] after six presses. At press 12, the difference between 20 mm and the surface was −0.695 [−0.806, −0.585]. The difference between 20 and 10 mm was only −0.024 [−0.112, 0.068]. The data support a large change on leaving the surface. Further decline with depth remains uncertain.

Top presses contributed much of the surface advantage. Side presses gave low gains at all three depths. The loading face, side clearance and bonded base all matter when interpreting the geometry. This motivates studying sensitivity by location and contact geometry before considering any uniform correction for depth.

## 3. Stiffness nonlinearity and two-inclusion superposition

### Registered results

The response per unit log contrast is ‖*d*‖ / log(*c*), where *c* is the local stiffness multiplier. The two-inclusion error is ‖*d*<sub>AB</sub> − *d*<sub>A</sub> − *d*<sub>B</sub>‖ / √(‖*d*<sub>A</sub>‖² + ‖*d*<sub>B</sub>‖²). In that comparison A and B were each six times as stiff as their local backgrounds.

| Top distance | Unit response at 2× | 6× | 18× | 18× / 2× unit response ratio [95% CI] | Two-inclusion error in % [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 mm | 7.119 | 6.918 | 6.548 | 0.909 [0.830, 0.998] | 25.39 [22.95, 28.04] |
| 10 mm | 4.121 | 2.307 | 2.178 | 0.536 [0.491, 0.584] | 64.74 [59.14, 70.63] |
| 20 mm | 3.997 | 2.016 | 1.717 | 0.437 [0.394, 0.481] | 68.96 [62.62, 75.59] |

**Single inclusion.** At the primary 10 mm depth the upper bound of 0.584 fell below the 0.8 criterion for substantial attenuation. Using each run's own visibility mask gave a ratio of 0.536. Using all common pixels gave 0.556. After six presses the ratio was 0.557 [0.488, 0.634].

The two intervals from 2× to 6× and from 6× to 18× have equal length on a log scale. The ratio of the second slope norm to the first was 1.138 [1.038, 1.255]. The direction cosine between the slopes was 0.087 [−0.003, 0.175]. A simple saturation curve along a single direction does not explain these observations.

**Two inclusions.** At 10 mm the error's lower bound exceeded the preregistered 10% threshold. The residual exceeded the similarly normalised repeat difference by 13.41 [3.41, 21.38] percentage points, satisfying the second registered condition. Using individual visibility masks gave 64.74% error and using the full common pixels gave 71.15%.

When we projected onto the first measured response of A, adding B changed the gain for A by −0.435 [−0.527, −0.349]. Projecting onto the direction predicted by *H* for A gave 0.056 [−0.022, 0.137]. The first calculation uses the same A measurement both in a subtracted term and as the reference direction. Shared fluctuations can introduce a spurious negative correlation.

### Exploratory repeatability analysis

We wrote the [addendum](nonlinearity-protocol.md#exploratory-addendum) after seeing the primary results and before computing the following sensitivity checks. All original estimates and decisions stand. Only A at 10 mm and 6× was repeated. Its repeat difference had a norm of 2.867, comparable to the 2.857 signal for a 2× inclusion versus the background alone. Dividing fluctuations in a weak signal by the small value log(2) can inflate the estimated response per unit log contrast and depress the 18× / 2× ratio.

The [field-by-field audit](../results/nlpair/identical_fields.json) covered 288 paired presses. Every pair matched exactly on the material fingerprint, nominal action, final settling summary, minimum determinant, hover clearance, initial contact point, normal and loading direction. In every pair, the probe trajectories, reaction forces and surface displacements differed. The mean RMS trajectory difference was 0.227 [0.210, 0.244] mm. The visibility mask matched exactly in 190 pairs.

Both runs for a given background used the same worker process. No camera noise was injected during acquisition. The differences measure numerical repeatability across the entire procedure. The archive lacks the complete settled state, so the first solver stage that introduced a discrepancy remains unknown.

For this sensitivity check only, assume independent, zero-mean fluctuations with common covariance across runs. Let *D* denote the squared distance between two repeats after whitening with *P*. The interaction residual combines four measurements, giving expected fluctuation energy of 2*D*. The second difference over log contrast has weights 1, −2 and 1, giving expected energy of 3*D*. The table retains negative differences whenever the estimated fluctuation energy exceeded the measured mean squared norm.

| Comparison at 10 mm unless specified | Raw mean squared norm | Expected fluctuation energy | Excess energy [95% CI] |
| --- | ---: | ---: | ---: |
| A at 2× minus background | 8.86 | 9.31 | −0.45 [−4.36, 3.09] |
| A at 6× minus background | 18.34 | 9.31 | 9.03 [3.52, 14.45] |
| A at 18× minus background | 41.91 | 9.31 | 32.59 [23.74, 42.78] |
| Lateral A minus B at 6× | 26.50 | 9.31 | 17.19 [11.76, 22.30] |
| A at 10 minus 20 mm, 6× | 15.40 | 9.31 | 6.09 [1.49, 10.11] |
| Adding A with B present, 6× | 18.22 | 9.31 | 8.90 [4.08, 13.56] |
| Two-inclusion interaction | 14.80 | 18.63 | −3.83 [−10.82, 1.44] |
| Second difference across 2×, 6× and 18× | 25.74 | 27.94 | −2.21 [−12.20, 5.20] |
| Linear extrapolation error from 2× to 18× | 108.96 | 132.44 | −23.48 [−75.02, 20.07] |

The 6× and 18× signals and both position differences exceeded this estimated fluctuation level. The evidence for strong nonlinearity was sensitive to the repeatability assumption. We estimated variance at just one condition, so these checks cannot establish linearity either.

Along the fixed *H* direction, gain at 18× minus gain at 2× was 0.057 [−0.080, 0.186], −0.076 [−0.243, 0.080] and 0.056 [−0.084, 0.195] at 0, 10 and 20 mm respectively. Projecting the two-inclusion residual onto the sum predicted by *H* gave −0.039 [−0.074, −0.004], 0.013 [−0.035, 0.062] and −0.016 [−0.087, 0.051]. The small negative projection at the surface is exploratory. The primary 10 mm interval includes zero.

## 4. Camera separation and the fraction H can use

The primary spatial comparison gave equal prior probabilities to A and B. Both had a 6× contrast, lay 10 mm below the top and were separated horizontally by 20 mm. The table holds the Newton readings fixed and varies only camera noise, with standard deviation 0.35 px, a within-camera correlated variance component of 20% and a spatial length scale of 10 mm.

We calculated the first five rows analytically. The last row integrates over the frozen three-component background prior and uses 512 camera noise draws shared between the two true placements. *R* denotes the camera covariance after projection to the readout. *P* controls the decision weights without injecting additional noise into the observations. The true midpoint is the average of the two Newton templates. Replacing it by the predicted midpoint tests the effect of a shift in the model's decision boundary.

| Conditional discrimination at press 12 | Mean signed d′ | Positive d′² retained | Accuracy in % [95% CI] |
| --- | ---: | ---: | ---: |
| Full common pixels, both Newton templates known | 20.948 | 100% | >99.99 |
| 16 coefficients, both projected templates known | 19.828 | 89.45% | >99.99 |
| H direction, R weighting, true midpoint | 9.709 | 23.04% | 93.45 [84.69, 99.58] |
| H direction, P weighting, true midpoint | 4.629 | 5.10% | 96.63 [94.14, 98.61] |
| H and P, predicted midpoint, true background | As above | As above | 90.87 [85.65, 95.33] |
| H and P, unknown background integrated out | — | — | 84.02 [78.79, 88.96] |

With fixed readings, full-pixel accuracy exceeded the final rule by 15.98 [11.04, 21.21] percentage points, meeting the registered criterion for unused signal. At six presses the corresponding gap was 23.13 [17.65, 28.67] points and the final rule reached 76.81 [71.21, 82.33]%. At 12 presses with the true background supplied, the gap was 9.13 [4.67, 14.35] points. Integrating out the background cost a further 6.85 [3.07, 10.64] points, which also reflects uncertainty about the background itself.

The 16 coefficients preserved about 89% of the squared separation between locations. Using the direction predicted by *H* reduced that fraction substantially. We calculated retained d′² within each background and counted reversed directions as zero. Accuracy saturates at high d′. Here, *P* weighting reduced retained d′² while increasing the point estimate of mean accuracy. These metrics answer different questions. This comparison gives insufficient grounds to discard *P*.

**Fixed readings can overstate physical discriminability.** Treating two runs of the identical material as different candidates yielded d′ = 13.214 [11.506, 15.123] and apparent accuracy of 99.999%. This negative control shows how easily a classifier can distinguish the two stored readings when only camera noise is allowed to vary. Using the first A and B pixel templates to classify the repeated A gave A recall of 89.72 [77.23, 99.70]%. Without a repeat of B, balanced accuracy across runs remains unknown. Some of the 15.98-point gap may therefore reflect incidental differences between stored readings.

### When the two alternatives are supplied

All comparisons below use 12 presses and integrate over the unknown background. In each row the classifier knows the two candidate materials up to the background field. Detecting presence, distinguishing locations and identifying a second inclusion are separate tasks. The table gives no success rate for searching over arbitrary inclusions.

| Comparison | 2× accuracy in % | 6× accuracy in % [95% CI] | 18× accuracy in % |
| --- | ---: | ---: | ---: |
| A versus background, 0 mm | 88.85 | 99.98 [99.97, 100.00] | 100.00 |
| A versus background, 10 mm | 61.46 | 70.78 [63.99, 77.79] | 74.78 |
| A versus background, 20 mm | 58.25 | 69.01 [63.94, 74.11] | 71.60 |
| Central A at 0 versus 10 mm | 85.40 | 99.39 [98.56, 99.93] | 99.98 |
| Central A at 0 versus 20 mm | 89.42 | 99.91 [99.74, 100.00] | 100.00 |
| Central A at 10 versus 20 mm | 62.61 | 69.91 [63.94, 76.16] | 81.37 |
| Lateral A versus B, 0 mm | — | 99.98 [99.96, 100.00] | — |
| Lateral A versus B, 10 mm | — | 84.02 [78.79, 88.96] | — |
| Lateral A versus B, 20 mm | — | 81.47 [76.85, 85.97] | — |
| A present versus absent given B, 0 mm | — | 98.29 [94.97, 99.98] | — |
| A present versus absent given B, 10 mm | — | 74.92 [67.96, 81.62] | — |
| A present versus absent given B, 20 mm | — | 69.83 [64.89, 74.67] | — |

Discriminating the two buried depths improved from 62.61% at 2× to 81.37% at 18×. The horizontal separation was 20 mm, the buried depths differed by 10 mm and B lay closer to a side face. The design cannot isolate horizontal and vertical resolution at equal separation. Each material had only one path, and the findings may differ for other inclusion shapes.

## 5. Decision and proposed follow-up

Keep IG and the inference framework frozen while measuring which local responses repeat under matched probe motion. A minimal follow-up would independently repeat the background alone, A at each contrast, B alone and both inclusions together. Cross-products of difference vectors from separate repeats could estimate signal and curvature energy. Holding out another A and B would then allow a balanced test of location discrimination across runs.

If directional bias persists, compare location-dependent sensitivities with a nonlinear forward model. This study left the deployed model unchanged and did not start the follow-up.

[Raw recordings and reproduction guide](../results/nlpair/README.md) · [Readouts by background](../results/nlpair/signals.npz) · [Metrics by background](../results/nlpair/vectors.npz) · [Independent numerical audit](../results/nlpair/audit.json)

Fifteen synthetic and consistency tests passed. An independent direct solve reproduced the four primary statistics, checking every background value, each mean and both interval endpoints. The maximum absolute discrepancy across 108 comparisons was below 1.44 × 10⁻¹¹. This audit verifies the scoring implementation. The solver repeatability limitation remains.
