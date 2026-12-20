# Force helps recover the overall modulus. Spatial structure remains harder.

17 December 2026 · [Overview and reproduction](../../../docs/elasticity.md)

**On 512 archived Newton objects, adding force to dense displacement reduced error in the mean log modulus by 51.2%. After supplying realized indentation to both arms the additional reduction was 12.2%.** Adding force did not improve spatial reconstruction with this readout. The frozen inference recovered the centered field better than any of the simple learned readouts, but lost substantial information about the overall stiffness scale even at its own 16D input.

![Scale, centered-field error and controlled pairs](figure.png)

Panel D is a warning about the assumed noise model. It separates repeated realizations of the *same* material almost perfectly. These binary scores measure the distance between two archived recordings relative to assumed sensor noise. They are unsuitable as estimates of real detection performance.

## What the experiment isolates

We reused the common S schedule from the shared-schedule test. Each object received the same 12 distinct 5 mm commands with gravity, a bonded base and no ground plane. All modalities see the same physical contacts. The active policy, sensitivity matrix H, discrepancy model, posterior and controller stayed frozen. The earlier test cohort is now retrospective diagnostic data. This cannot demonstrate improved IG, a new posterior's calibration, or a physical camera result.

Write x = log(E / 10 kPa), s = mean(x) over the 216 voxels, p = x − s. The scale describes the **geometric mean stiffness of the whole object**. Estimating the stiffness of a small internal block in kPa additionally requires its location and contrast. Scale and spatial RMSE pool squared errors before taking the root. The whole-field and inclusion columns below instead average within-object RMSE as in the prior report. These last two columns cannot be reconstructed by adding the first two columns in quadrature.

The first four rows compare the same cross-fitted predictor family. The two controls in the last rows answer different questions. All use the common commands. The primary arms had no extra probe-position feature.

| Readout at 12 | Scale RMSE | Spatial RMSE | Whole field | Inclusion | Contrast MAE | Stiffness AP |
|---|---:|---:|---:|---:|---:|---:|
| Z · projected displacement | 0.1213 | 0.3399 | 0.3254 | 1.4268 | 1.4342 | 0.3211 |
| D · dense displacement | 0.1361 | 0.3417 | 0.3280 | 1.4938 | 1.5147 | 0.2937 |
| F · three-axis force | 0.0840 | 0.3919 | 0.3660 | 1.6863 | 1.7430 | 0.1405 |
| DF · dense plus force | 0.0664 | 0.3438 | 0.3135 | 1.4787 | 1.5086 | 0.2904 |
| ZF · projected plus force | 0.0623 | 0.3420 | 0.3133 | 1.4212 | 1.4378 | 0.3196 |
| Archived SMC from Z | 0.2698 | 0.3243 | 0.3808 | 1.4485 | 1.3328 | 0.3625 |

Inclusion metrics and AP include all 356 positives. Stiffness AP ranks voxels by the predicted log E. The original S result of 0.4111 ranked posterior inclusion probabilities, so it is a different endpoint. Only nine positive masks were wholly internal. This cohort cannot establish deep-inclusion performance.

### Evolution with contact budget

Each cell gives scale / spatial RMSE. Complete estimates and paired intervals across budgets are in the two linked CSV files above.

| Inputs | 1 | 3 | 6 | 12 |
|---|---:|---:|---:|---:|
| Z | .2923 / .3776 | .1888 / .3616 | .1643 / .3528 | .1213 / .3399 |
| D | .2930 / .3791 | .1918 / .3654 | .1780 / .3542 | .1361 / .3417 |
| F | .1396 / .4395 | .1276 / .4257 | .1083 / .4034 | .0840 / .3919 |
| DF | .1252 / .3802 | .0949 / .3641 | .0838 / .3548 | .0664 / .3438 |
| ZF | .1215 / .3764 | .0931 / .3607 | .0810 / .3520 | .0623 / .3420 |
| Frozen SMC | .3171 / .3740 | .3169 / .3525 | .3232 / .3381 | .2698 / .3243 |

### Paired effects at 12

A negative difference favors the first arm for error. Intervals condition on the out-of-fold predictions and resample 256 intact original pairs 10,000 times. They do not include refitting uncertainty. There is no adjustment for multiple contrasts.

| Difference | Scale RMSE, 95% CI | Spatial RMSE, 95% CI |
|---|---:|---:|
| D − Z | +.01479 [.00959, .02024] | +.00183 [.00064, .00300] |
| DF − D | −.06965 [−.08172, −.05823] | +.00206 [.00091, .00318] |
| DF − F | −.01760 [−.02259, −.01285] | −.04814 [−.05101, −.04522] |
| ZF − Z | −.05893 [−.07085, −.04826] | +.00212 [.00103, .00319] |
| Frozen SMC − Z | +.14856 [.12946, .16682] | −.01556 [−.01875, −.01238] |

DF reduced whole-field RMSE relative to D by .01450 [.01120, .01798]. Its inclusion RMSE difference was −.01510 [−.03231, .00190], contrast MAE difference −.00606 [−.01339, .00123] and stiffness AP difference −.00330 [−.01211, .00543]. The scale benefit alone cannot establish better localization or local stiffness. Added information cannot hurt an optimal decoder that can ignore it. The small spatial penalty here is specific to finite samples and the fitted joint decoder with equal normalized block weights.

## Where the information is lost

**Realized loading matters.** Normal indentation alone gave scale RMSE .1037. D with that measurement gave .0752 and DF with it .0661, a difference of −.00915 [−.01320, −.00526]. The whole-field advantage even changed sign to +.00148 [.00034, .00261]. Tracking the actual servo response supplies substantial information beyond commanded depth. This uses simulator poses without an added tracking error. It does not imply that cameras can recover that precision. At double force readout noise, DF without indentation still improved scale over D by .05987 [.04807, .07229].

**Compression.** A random 16D projection gave scale / spatial RMSE .2087 / .3751 versus .1213 / .3399 for the learned projection. A split kernel on Z and the residual outside the fitted basis gave .1412 / .3430. The full field contains the projected coordinates by construction. The lower errors with Z indicate beneficial feature selection in this data regime. They cannot imply that projection creates information. The fixed priors and shuffle controls yielded spatial errors of approximately .44. Predicting scale from the true centered pattern alone gave .4203 versus .4218 from the training mean. Predicting spatial deviations from true scale alone gave .4418. Thus simple correlations in the field generator do not explain the whole result. The archive lacks a clean global rescaling intervention at fixed realized motion.

**After projection.** On exactly the same Z, the archived posterior had a slope of .414 for estimated versus true scale, compared with .913 for the held-out direct decoder. The exploratory scale audit gives the frozen linear observation model the true centered field, then estimates the remaining scalar by generalized least squares. Scale error was .2041 [.1879, .2207], even with this extra information. Ignoring the centered field gave .5457, while using clean coefficients with the true centered field gave .1819. The model predicted a conditional standard deviation of .3956 and the nominal scalar interval covered 98.83% [97.85%, 99.61%]. This is a conservative **known-pattern scalar diagnostic**. It does not describe the deployed marginal posterior. The mismatch and attenuation support investigating the shared scale direction in the response and covariance model. This audit cannot attribute a proportion of the gap to H, prior shrinkage or SMC.

**Depth and contrast.** In [24 controlled backgrounds](twin_objects.csv) the projected fraction of raw squared separation for lateral shifts was 92.7%, 89.8% and 89.3% at 0, 10 and 20 mm top distances. For depth 10 versus 20 mm it was 91.3% [90.4%, 92.0%]. For contrast 6× versus 2× at 10 mm it was 91.7%. The identical-material repeat itself retained 93.9%. These are fractions of recorded separation including numerical variability, not fractions of physical information. The frozen H direction gave 89.98% nominal binary accuracy for depth given the true midpoint. The [earlier unknown-background test](../../../docs/nonlinearity.md) gave 69.91% with a different inference problem. This difference combines nuisance uncertainty and model assumptions.

**Repeat check.** Sensor-only discrimination for identical repeats reached approximately 100% for dense displacement and 99.91% for force. As an exploratory sensitivity check, subtract repeat squared distance within each background. The [signed excess](excess.csv) assumes independent equal simulation variance across conditions. Only one state was repeated, so the assumption remains unverified.

| Contrast | Dense excess, 95% CI | Projected excess, 95% CI | Force excess, 95% CI |
|---|---:|---:|---:|
| Lateral 20 mm shift at 10 mm top depth | 272 [181, 361] | 236 [153, 317] | 57 [13, 101] |
| Depth 10 vs 20 mm | 96 [23, 163] | 82 [14, 145] | 4 [−34, 39] |
| 6× vs 2× at 10 mm | 51 [−12, 111] | 42 [−16, 98] | 16 [−19, 49] |
| 6× at 20 mm vs absent | 20 [−45, 81] | 10 [−51, 66] | −15 [−52, 20] |

A lateral signal and some depth separation remain plausible. Deep presence and local contrast are unresolved under this sensitivity check. No minimum detectable depth follows from these data.
