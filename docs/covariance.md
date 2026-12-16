# 16 December 2026 · Does refitting the covariance improve localisation?

**Decision: keep the corrected sensitivity matrix with the 14 December error model (`delta_h`, or NP).** A new covariance reduced underestimation in the interior, but it worsened the ranking of stiff cells and increased false positives. All six combinations are available for comparison.

## What changed

A sensitivity matrix maps relative log stiffness to 16 displacement coefficients per press. A joint covariance controls how the estimator weighs errors across channels and contacts. We changed these separately to find out whether the residual model needed to be fitted to the new mean.

- First letter — O is the original sensitivity matrix and N adds the local correction ΔH.
- Second letter — P is the previous covariance including K. O and N are fresh estimates based on residuals of the original or corrected mean, respectively.
- For both refits we reused the same 1,976 training objects with 57,423 unique 5 mm contacts. We cross-fitted the corrected mean in ten folds, keeping exchange partners together. Camera noise enters the final covariance once.
- The replay used 768 objects in 384 pairs from 15 December. Each object retained its own noisy readings for the same actions. We evaluated five recorded paths per object. No new actions were chosen and no new simulations were run. This is a retrospective analysis.

## Primary comparison

The prespecified path R used 12 random 5 mm presses. The centre is the inner 4 × 4 × 4 block of the 6 × 6 × 6 grid. Its true stiff-cell frequency was 2.773%. Bias is the predicted mean probability minus that frequency, reported in percentage points. AP averages precision over the ranking of 216 cells on 530 positive objects. The false-positive denominator is 238.

| Mean and covariance | Centre probability | Bias (points) | Spatial AP | Recall | False-positive rate | IoU | Stiffness coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OO | 2.252% | −0.521 | 0.3097 | 44.2% | 8.4% | 0.0925 | 90.4% |
| ON | 2.977% | +0.204 | 0.2899 | 60.9% | 18.5% | 0.1127 | 71.4% |
| NO | 1.660% | −1.113 | 0.3630 | 46.4% | 5.5% | 0.1277 | 90.0% |
| NN | 2.364% | −0.409 | 0.3459 | 64.5% | 20.2% | 0.1492 | 88.2% |
| OP | 2.513% | −0.260 | 0.3011 | 47.2% | 11.8% | 0.0962 | 93.1% |
| **NP · current** | **1.751%** | **−1.022** | **0.3630** | **50.2%** | **5.0%** | **0.1335** | **91.5%** |

The primary comparison was NN against NP. With 10,000 pair-preserving bootstrap draws, the estimated reduction in absolute centre bias was **0.613 percentage points [0.528, 0.705]**. However, the AP difference was **−0.0171 [−0.0243, −0.0097]**. Its lower bound missed the prespecified −0.01 noninferiority margin. NN still beat the older OP baseline by 0.0448 [0.0290, 0.0612]. The joint criterion required all three checks to pass.

Why did recall improve while ranking worsened? More cells exceeded the same threshold. Detections rose from 266 to 342 of 530, but false alarms rose from 12 to 48 of 238. Background cells received 88.5% of the added probability mass in the centre. The centre Brier score worsened by 0.00105 [0.00057, 0.00156]. Only 12 objects had exclusively interior inclusions, so this comparison cannot establish detection performance on fully buried targets.

## Other paths

| Recorded path | AP with NP | AP with NN | Difference and paired 95% interval |
| --- | ---: | ---: | ---: |
| Random | 0.3630 | 0.3459 | −0.0171 [−0.0243, −0.0097] |
| New model's own path | 0.4364 | 0.4227 | −0.0137 [−0.0218, −0.0056] |
| Old model's own path | 0.4352 | 0.4177 | −0.0174 [−0.0259, −0.0088] |
| New model's partner path | 0.3926 | 0.3725 | −0.0201 [−0.0286, −0.0119] |
| Old model's partner path | 0.4044 | 0.3918 | −0.0126 [−0.0208, −0.0042] |

The interaction for centre bias relief was +0.387 [−0.047, +0.930] percentage points. The evidence cannot isolate a benefit from matching each covariance to its own sensitivity matrix. These secondary comparisons are descriptive. Replanning with the refitted covariances remains untested.

## Reproduce the statistics

Run `python -m deformation.verify`. It recalculates both primary NN–NP differences directly from [per-object scores](../results/covariance_random.npz). Each bootstrap replicate retains complete pairs and takes the absolute value of each arm's aggregate bias before differencing.

[All effects](../results/covariance_test.json) · [Metrics by press](../results/covariance_metrics.csv) · [Reliability bins](../results/reliability.csv) · [Independent checks](../results/covariance_audit.json) · [Fit implementation](../research/hcov_fit.py)

