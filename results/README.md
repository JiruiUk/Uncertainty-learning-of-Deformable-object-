# Evaluation data

- `blind_test.json` contains full aggregate results from the 15 December 2026 blind loop, including all budgets, arms, confidence intervals, calibration and decision flags. Cell-wise inclusion ranking uses spatial average precision (AP). IoU compares thresholded regions with the true masks. AP and IoU average over the 530 positive objects. False positives use 238 negatives.
- `paired_scores.npz` contains the original order and positive indicator for 768 objects, plus per-positive AP and IoU at contact 12 for seven arms. Each two consecutive entries in `order` form an exchange pair. Positive scores follow `order[positive]`. Keep both members together in every bootstrap draw and recompute the positive denominator.
- `covariance_holdout.json` is the separate 16 December fit check on 20 known materials, with camera noise excluded. `chi` is the normalised squared whitened residual, `hit` the fraction inside a nominal 90% interval, and `nll` the negative log density per channel. It does not measure blind localisation.

In the December 15 keys, the first letter selects old (O, K) or new (N, ΔH) inference. The second selects old or new planning. A uses the object's own path and B uses its partner's actions with the receiving object's own readings. R denotes a random path with no planner. Thus NOA versus OOA changes only inference and NNA versus NOA changes only the path.

For 16 December, the first letter still identifies the sensitivity matrix. The second letter identifies the covariance source, with P denoting the original deployed covariance. See the [version guide](../docs/versions.md).
