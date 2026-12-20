# Evaluation data

## 16–20 December 2026

| Study | Reusable data |
| --- | --- |
| [Adaptive versus fixed sensing](../docs/sensing.md) | [Forecast rows, exact effects, schedule and paired vectors](sensing/) |
| [Force and displacement](../docs/elasticity.md) | [Shared measurements](elasticity/joint/), [conditional posterior](elasticity/scale/), [local force](elasticity/force/) |
| [Matched size and contrast](../docs/size.md) | [All 5,184 camera holds, reduced signals, fits and paired intervals](size/) |
| [Spatial reconstruction](../docs/spatial.md) | [Training signals, model fits, test objects and background controls](spatial/) |
| [Volume ordering](../docs/volume.md) | [Sensor inner products, per-object predictions and paired intervals](volume/) |
| [Ongoing factorial experiment](../docs/factorial.md) | [Input fields and rest-mesh geometry](factorial/). No results yet. |

The studies use different targets and cohorts. See [reproduction commands](../research/README.md#recent-experiments) for independent checks.

## Active sensing and buried targets

| Study | Reusable data |
| --- | --- |
| [Active sensing](../docs/active-feedback.md) | [Effect estimates](active_feedback/estimates.csv), archived summaries and figures from the preceding experiments |
| [Known-mask comparison](../docs/known-mask.md) | [Four conditions](known_mask/results.json) and their [audit](known_mask/audit.json) |
| [Depth and background](../docs/depth-response.md) | [Responses](depth_response/response.csv), [paired statistics](depth_response/effects.csv) and a [NumPy check](depth_response/check.py) |
| [Matched depth and contrast controls](../docs/nonlinearity.md) | [All 4,896 recordings, readouts, uncertainty intervals and replication instructions](nlpair/README.md) |

## Blind evaluation and covariance calibration

- `blind_test.json` contains full aggregate results from the 15 December 2026 blind loop, including all budgets, arms, confidence intervals, calibration and decision flags. Cell-wise inclusion ranking uses spatial average precision (AP). IoU compares thresholded regions with the true masks. AP and IoU average over the 530 positive objects. False positives use 238 negatives.
- `paired_scores.npz` contains the original order and positive indicator for 768 objects, plus per-positive AP and IoU at contact 12 for seven arms. Each two consecutive entries in `order` form an exchange pair. Positive scores follow `order[positive]`. Keep both members together in every bootstrap draw and recompute the positive denominator.
- `covariance_holdout.json` is the separate 16 December fit check on 20 known materials, with camera noise excluded. `chi` is the normalised squared whitened residual, `hit` the fraction inside a nominal 90% interval, and `nll` the negative log density per channel. It does not measure blind localisation.

In the December 15 keys, the first letter selects old (O, K) or new (N, ΔH) inference. The second selects old or new planning. A uses the object's own path and B uses its partner's actions with the receiving object's own readings. R denotes a random path with no planner. Thus NOA versus OOA changes only inference and NNA versus NOA changes only the path.

For 16 December, the first letter still identifies the sensitivity matrix. The second letter identifies the covariance source, with P denoting the original deployed covariance. See the [version guide](../docs/versions.md).

## Fixed-path covariance study

The [16 December analysis](../docs/covariance.md) compares two sensitivity matrices with three covariance sources. `covariance_test.json` contains all aggregate comparisons and the decision. `covariance_metrics.csv` and `reliability.csv` contain the tabular outputs. `covariance_audit.json` records independent checks of the archive and the intervals.

`covariance_random.npz` retains the primary random-path measurements at step 12. The six model columns follow `cells`. `p`, `bias` and `brier` include every object, `ap` and `recall` use positives, and `fpr` uses negatives. Arrays are in original pair order. The verification script resamples 384 complete pairs, recalculating the positive denominator and taking the absolute value of the mean bias inside each draw.

Run `python -m deformation.verify` from the repository root to verify hashes and independently reconstruct the headline intervals.
