# Model versions and experimental scope

The common task is to infer internal stiffness from surface motion. All dates refer to December 2026. Physical conditions, observation channels and evaluation cohorts change across studies. Use the paired comparisons within each experiment for conclusions about a change.

| Date | Version | Main change | How to run |
| --- | --- | --- | --- |
| 5–8 Dec | [Early estimators](../legacy/) | Continuous stiffness posteriors, discrepancy models, reduced observation models and a shape-free prior | [Legacy notes](../legacy/README.md) |
| 9 Dec | `ideal` | A quasi-static linearised FEM model both generates and explains the visible motion | `EarlyFilter("ideal")` |
| 9 Dec | `direct` | Independent Newton simulation, 16 displacement channels, bonded base without gravity | `EarlyFilter("direct")` |
| 10 Dec | `bias` | Shared object effect and a depth-dependent correction for overall stiffness | `EarlyFilter("bias")` |
| 12 Dec | `gravity` | Refit the bonded model with gravity and settling | `EarlyFilter("gravity")` |
| 13 Dec | Depth and feedback controls | Reuse the gravity model and restrict the candidate pool to 75 presses at 5 mm | `make_filter("gravity")` |
| 14 Dec | `k` | Learn cross-contact residual correlations while preserving the single-press marginal | `make_filter("k")` |
| 15 Dec | `delta_h` | Correct the spatial sensitivity of the mean and the planning operator, keeping K | `make_filter("delta_h")` |
| 16 Dec | `oo`, `on`, `no`, `nn` | Cross two mean models with two refitted error covariances on fixed paths | [Covariance study](covariance.md) |

Import `EarlyFilter` from `research.early` and `make_filter` from `research.runtime`. The [research guide](../research/README.md) includes examples. Use `python -m deformation --version NAME` for a NumPy forward check. The matched example reports information about the FEM operator. The Newton examples use one known simulated field. The field is withheld from the inverse controller.

## What the model learns

For each action $a$, the 216 entries of $x$ are log stiffnesses relative to 10 kPa. The two simulated cameras provide 16 compressed displacement coefficients. We use the following mean response for the latest model.

$$
\hat y_a = b_a + (H_a+\Delta H_a)x .
$$

$b_a$ is the intercept. Each column of $H_a$ describes the change in motion when one cell stiffens. The gravity model already incorporates the global stiffness slope. We fit $\Delta H_a$ by ridge regression on 57,423 unique 5 mm contacts across 1,976 objects, removing intercept and whole-object stiffness first. We used 1,752 objects to fit candidates and 224 to select the penalty 0.03, then refit with both groups. Each row of $\Delta H_a$ sums to zero. Uniform stiffening preserves the old derivative. The saved `delta_h.npz` already contains the corrected matrix.

The responses are affine in log stiffness. The simulator can be nonlinear, and the sparse inclusion prior leads to a non-Gaussian posterior. For an ordered sequence of actions, the error covariance used by the K and ΔH versions is

$$
\Sigma = FF^\top + 0.5\,\mathrm{blockdiag}(D) + 0.5K + \mathrm{blockdiag}(R_a).
$$

$F$ carries the common object effect, $D$ describes residual variation for one action, $K$ represents residual correlations across actions and $R_a$ models sensor noise. Fitting K used 1,240 historical objects, a separate 224 to select the mixing weight 0.5, then all 1,464 for refitting. The diagonal blocks of K equal D. Only cross-action correlations change. Compared with the gravity model under identical starting conditions, K can alter the second posterior update and the third action. ΔH can affect the very first choice.

## One active probing cycle

1. Initialise two sequential Monte Carlo chains with 2,048 particles each. The prior describes plausible stiffness fields and inclusion masks without revealing the object's true interior.
2. Draw 128 candidates from each chain for planning. Use the 12-direction planning projection to approximate the expected reduction in the sum of the 216 binary cell entropies. Pick an unused action with the highest score.
3. Press the simulated cube 5 mm. Two virtual cameras capture motion. Four hold frames contribute to the 16 observed coefficients. Probe force is diagnostic only.
4. Compare observations to candidate predictions. Condition the new Gaussian error on the preceding residuals via a Schur complement, then update the posterior once. The posterior probability that each cell belongs to a stiff region gives a map.
5. Reset the physical state to gravity equilibrium, keep the posterior and repeat through press 12.

The 15 December experiment used the S0 planning rule. The error kernel affects planning through the posterior. S1 and S2 in [cigi.py](../research/cigi.py) are controlled alternatives. The planner targets uncertainty about the inclusion labels. It does not minimise the determinant of the model-error covariance.

## Reading the evidence

The table gives paired differences in mean intersection over union (IoU) on objects containing inclusions after 12 presses. Positive values favour active selection over random pressing. Each study froze its own thresholds. Realised false positive rates may differ.

| Study | Mean IoU gain | Paired 95% interval |
| --- | ---: | ---: |
| Matched | +0.1445 | [+0.0871, +0.2068] |
| Direct Newton | +0.0212 | [−0.0118, +0.0564] |
| Bias correction | −0.0003 | [−0.0417, +0.0401] |
| Gravity refit | −0.0126 | [−0.0542, +0.0272] |
| K | +0.0007 | [−0.0149, +0.0167] |
| ΔH | +0.0535 | [+0.0398, +0.0679] |

The matched cohort used a generator that shared its forward law with inference. The direct Newton cohort changed the physics and representation. Subtracting those two row estimates cannot identify the effect of model mismatch alone.

The 15 December primary endpoint was spatial average precision (AP). On the same 530 positives, changing only inference increased AP by 0.1187 [0.1036, 0.1341]. With that inference fixed, changing the path added 0.0013 [−0.0154, 0.0177]. This interval includes zero and leaves a separate replanning benefit unresolved. The [data guide](../results/README.md) explains the arms and the sampling units.

## Support conditions and limits

A separate 10–11 December stress test used a frozen zero-gravity, fully bonded estimator. It compared the same eight materials in seven simulated support conditions. Coverage is the proportion of true cell log stiffnesses falling in nominal 90% posterior intervals, weighted 70% for objects with inclusions and 30% for negatives.

| Support | Median peak slip in mm | Coverage after 12 active presses |
| --- | ---: | ---: |
| Fully bonded, no gravity | 0.00 | 95.9% |
| Half fixed | 0.38 | 11.6% |
| Quarter fixed | 0.46 | 13.3% |
| Centre node only | 1.36 | 10.9% |
| Free, friction 0.2 | 4.49 | 7.4% |
| Free, friction 0.5 | 1.69 | 8.8% |
| Free, friction 1.0 | 0.87 | 10.8% |

In each alternative condition all four negatives were falsely flagged. The protocol also changed gravity, contact and settling. In six additional controls, gravity alone reduced coverage from 84.1% to 15.4% even with the entire base fixed. This study does not identify the minimum fixed area. K and ΔH were evaluated with bonded bases under gravity. Their performance on sliding objects and physical camera recordings remains unknown.
