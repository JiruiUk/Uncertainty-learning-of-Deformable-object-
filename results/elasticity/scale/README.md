# Force recovers the overall stiffness scale while the spatial error remains

18 December 2026 · [Overview and reproduction](../../../docs/elasticity.md)

**Exploratory result.** On 512 archived Newton objects, joint inference reduced the RMSE of mean log stiffness by **73.4%** relative to displacement-only SMC after 12 contacts. The centered spatial field retained its advantage over direct regression. Force supplied essentially all of the gain available in this joint likelihood. Adding actual indentation to displacement and force slightly increased the final scale error. Hard-block contrast remained strongly underestimated.

**Two checks failed.** The local 12-contact displacement-only localization AP missed the cross-device reproduction tolerance. Every object matched the original inference route when both ran on the same machine. This permits a separate exploratory comparison, with a sensitivity analysis against the original archive. The full-field 90% intervals covered only **84.09%** of true voxel values. The calibration requirement failed too.

![Errors, mask AP and interval coverage over four contact budgets](figure.png)

## What changed in the inference

We reused the common S schedule from the previous [paired sensor study](../joint/README.md). All objects had the same 12 commands at a nominal 5 mm, with gravity, full bonding and no ground plane. We kept the original order, IG implementation, H, cross-contact displacement covariance, shape-free prior and two chains of 2,048 particles. No new Newton simulation or action selection took place. The data include 356 positive masks, of which only nine are fully internal. This diagnostic cannot establish performance on deeply buried blocks or the benefit of changing IG.

For the 216 voxels write $x=\log(E/(10\,\mathrm{kPa}))$. The scale $s=\operatorname{mean}(x)$ represents the whole object's geometric mean stiffness on a log scale. The spatial field $p=x-s\mathbf{1}$ has zero mean. Both are derived from one posterior on x.

* **Z** is the archived 16-dimensional displacement observation per contact. **F** is the three-axis reaction force averaged over four hold frames. **P** is the realized normal indentation relative to the loaded surface. P can vary with the material even for a fixed command. We used the previous 0.02 N per-axis noise draw and assumed 0.05 mm independent readout noise for P. These are modeling assumptions.
* We conditioned F and P on measured Z to represent dependence between channels. The extra Gaussian likelihood uses $Y_t=a_t+b_t s+B_t Z_{1:t}+e_t$, with $Y_t=(F_t,P_t)$. Its full residual covariance couples channels and contacts. ZF and ZP use marginal blocks from the same fitted model. Whitening by the ordered Cholesky factor adds a rank-one precision increment along the scale direction at each step. The entire field posterior updates, including scale–pattern dependence.
* We split the 256 intact object pairs into eight outer folds. Each held-out group of 64 objects had a new law fit on the other 448, with four inner folds for ridge selection and out-of-fold residual covariance. All eight folds selected 1.0 for the standardized displacement penalty. OAS shrinkage ranged from 0.198 to 0.208. The largest difference between sequential and direct Gaussian sufficient statistics was 1.14 × 10⁻¹³. See [fit records](training.json) and the [likelihood](../../../research/elasticity/scale_law.py).
* The 95% intervals use 10,000 draws of 256 intact pairs with replacement, conditional on the fitted folds. Scale and spatial RMSE pool squared errors before taking the root. Full-field, inclusion and background RMSE average the within-object root. Regional errors and mask AP use all 356 positives. AP ranks posterior inclusion probabilities with ties grouped. The earlier stiffness-ranked AP is a different metric.

## Recovery at 12 contacts

| Inputs | Scale RMSE | Spatial RMSE | Whole field | Inclusion | Background | Contrast MAE | Mask AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z · local SMC | 0.27097 | 0.32469 | 0.38147 | 1.45000 | 0.32629 | 1.33350 | 0.40816 |
| ZF | **0.07122** | 0.32420 | 0.29666 | 1.38820 | 0.23534 | 1.33511 | 0.40956 |
| ZP | 0.09515 | 0.32409 | 0.30350 | 1.39134 | 0.24271 | 1.33523 | 0.40762 |
| ZFP | 0.07218 | **0.32401** | 0.29672 | 1.38792 | 0.23556 | 1.33490 | 0.40663 |
| Archived SMC | 0.26984 | 0.32432 | 0.38078 | 1.44848 | 0.32505 | 1.33283 | 0.41109 |
| Archived direct regression on Z | 0.12128 | 0.33988 | 0.32543 | 1.42681 | 0.27163 | 1.43421 | — |

| Joint minus reference | Scale RMSE, 95% CI | Spatial RMSE, 95% CI | Mask AP, 95% CI |
|---|---:|---:|---:|
| Local Z | −0.19880 [−0.21573, −0.18176] | −0.00068 [−0.00216, +0.00075] | −0.00152 [−0.00723, +0.00382] |
| Archived Z | −0.19766 [−0.21460, −0.18052] | −0.00031 [−0.00181, +0.00124] | −0.00445 [−0.01005, +0.00104] |
| Direct Z | −0.04910 [−0.06097, −0.03803] | −0.01587 [−0.01944, −0.01250] | — |
| ZF | +0.000956 [+0.000009, +0.001927] | −0.00019 [−0.00155, +0.00116] | −0.00293 [−0.00783, +0.00185] |
| ZP | −0.02298 [−0.02921, −0.01706] | −0.00008 [−0.00151, +0.00131] | −0.00098 [−0.00739, +0.00574] |

The scale error drops by 24.1% when force is added to ZP. The reverse addition, P to ZF, gives no gain at 12. The tiny increase has a lower bound near zero and these secondary comparisons do not adjust for multiplicity. This experiment does not establish that a measured probe trajectory is dispensable under different controllers, load levels or noise.

The upper bounds for spatial RMSE stay below the +0.0075 margin against either SMC baseline. Spatial RMSE is also lower than for direct Z regression. **Mask AP non-inferiority depends on the baseline.** The lower bound exceeds −0.010 locally but falls just below it against the archive (−0.01005149). Neither comparison demonstrates a localization gain.

The mean within-object whole-field RMSE dropped 22.2% [difference −0.08475, 95% CI −0.09404 to −0.07547]. By the orthogonal identity for **pooled squared error**, the scale accounted for 99.35% of the reduction, computed from the squared scale and spatial RMSE columns before rounding. Inclusion RMSE dropped by 0.06209 [0.03620, 0.08815]. The contrast MAE change was +0.00140 [−0.00439, +0.00707] and the signed contrast bias remained −1.33430 log units. The improved absolute stiffness in the block region therefore provides little evidence of learning the block's contrast.

## How learning and uncertainty evolve

| Contacts | Scale RMSE Z → ZFP | Spatial RMSE Z → ZFP | AP Z → ZFP | Joint inclusion RMSE | Joint mean voxel variance |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.31644 → 0.12786 | 0.37402 → 0.37305 | 0.18124 → 0.18328 | 1.67417 | 0.13017 |
| 3 | 0.31749 → 0.10833 | 0.35229 → 0.35143 | 0.25411 → 0.25201 | 1.58604 | 0.10089 |
| 6 | 0.32301 → 0.09775 | 0.33872 → 0.33737 | 0.31478 → 0.31353 | 1.50222 | 0.08385 |
| 12 | 0.27097 → 0.07218 | 0.32469 → 0.32401 | 0.40816 → 0.40663 | 1.38792 | 0.06363 |

The next table shows coverage of nominal 90% intervals with mean interval width in parentheses. Intervals use the frozen central order statistics in each chain, averaged over objects and over voxels for field quantities. Field coverage is marginal over all voxels. No nominal coverage claim is made conditional on the true block.

| Contacts / inputs | Scale | Centered pattern | Whole field | Scale variance | Mean pattern variance |
|---|---:|---:|---:|---:|---:|
| 1 · ZFP | 89.65% (0.413) | 88.67% (0.805) | 89.21% (0.923) | 0.01581 | 0.11436 |
| 3 · ZFP | 86.82% (0.330) | 86.61% (0.705) | 87.32% (0.798) | 0.01007 | 0.09082 |
| 6 · ZFP | 84.77% (0.287) | 85.26% (0.641) | 85.86% (0.721) | 0.00759 | 0.07625 |
| 12 · ZFP | 85.55% (0.211) | 83.18% (0.576) | 84.09% (0.626) | 0.00413 | 0.05951 |
| 12 · Z | 92.87% (0.980) | 82.99% (0.578) | 90.28% (1.186) | 0.08872 | 0.05943 |
| 12 · ZF | 85.94% (0.215) | 83.06% (0.575) | 84.17% (0.627) | 0.00427 | 0.05894 |
| 12 · ZP | 86.72% (0.290) | 83.14% (0.577) | 84.77% (0.665) | 0.00776 | 0.05932 |

At 12 contacts the paired-bootstrap coverage intervals for ZFP were **82.42–88.57%** for scale, **82.15–84.19%** for pattern and **83.05–85.15%** for the whole field. Scale meets the 85–95% point criterion narrowly, although its interval excludes 90%. Centered coverage increased by 0.19 percentage points versus Z [0.06, 0.33], satisfying the relative requirement. Pattern and field coverage both missed the absolute lower limit. Compared with Z, the joint model removed 95.35% of scale variance while changing mean pattern variance by only +0.13%. This suggests that broad scale uncertainty previously masked inadequate spatial coverage.

The [external rank tests](ranks.csv) rejected 3 of 32 comparisons after Holm correction, all for Z scale at 1, 3 and 12. At 12, raw KS p values for ZFP were 0.490 for scale and 0.126 for the prespecified one-voxel-per-object pattern test. Non-rejection does not override the marginal coverage failures. These are external ranks on archived objects, with dependence from shared fits. They are not an exact prior-predictive SBC experiment.

## What the extra likelihood captures

* At 12 contacts the regression slope of estimated scale on true scale moved from 0.412 to 0.972. Mean signed bias moved from −0.0440 to −0.0021. Mean posterior correlation between scale and the top-minus-bottom direction went from 0.124 to 0.027. Mean surviving ancestors within the last contact were 1,421 and 1,423 per 2,048-particle chain, respectively. This count does not measure cumulative particle ancestry.
* At true scale the joint held-out whitened squared residual per coordinate was 0.989 [0.937, 1.047]. A stand-alone scalar generalized least-squares estimate had RMSE 0.07276 with correct pairing and 0.60753 with independently mismatched histories via a cyclic shift within each holdout fold. The difference was −0.53477 [−0.57141, −0.49760].
* A diagnostic predictor using the **true** centered field reduced held-out standardized residual MSE relative to zero by 6.90%, 5.46%, 4.48% and 2.90% across budgets. At 12 the interval was [2.54%, 3.27%]. This indicates residual spatial dependence after conditioning on scale and measured displacement. It does not by itself identify the cause of undercoverage. True patterns were never supplied to the inference on held-out objects. See [residual controls](diagnostics.csv).

The conditional likelihood depends on the common schedule and cannot score arbitrary active actions.
