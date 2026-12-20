# What force adds to a stiffness estimate

**Force helped estimate the overall stiffness of the gel. The evidence for better localization depends on what the estimator already knows.** The joint Bayesian estimator failed two checks and remains exploratory. These studies leave the released ΔH planner unchanged.

The three analyses reuse the same 512 simulated objects, paired into 256 groups. Every object received the same twelve 5 mm commands on a fully bonded base under gravity. Of the 356 objects with inclusions, only nine had a mask fully separated from the outer surface. These comparisons cannot establish performance for deeply buried inclusions, hardware sensors or a new contact policy.

## Separate whole-object stiffness from the internal pattern

For each cell, let $x_i=\log(E_i / 10{,}000\,\mathrm{Pa})$. The scale $s=\sum_i x_i / 216$ is the log of the geometric mean stiffness relative to 10 kPa. The spatial field $p_i=x_i-s$ describes deviations from that mean. Improving scale alone can reduce whole-field error while leaving the shape and contrast of an inclusion uncertain.

| Symbol | Input |
| --- | --- |
| D | Dense displacement features from two simulated cameras |
| Z | 16 projected displacement coefficients per contact |
| F | Three-axis reaction force averaged over the four hold frames |
| P | Measured normal indentation, which can vary at fixed commanded depth |
| S | True mean log stiffness, supplied only as a diagnostic control |

### 17 December · Which readout predicts scale?

[Full analysis](../results/elasticity/joint/README.md) · [Estimates](../results/elasticity/joint/summary.csv) · [Paired differences](../results/elasticity/joint/changes.csv)

With the same cross-fitted regression family, adding F to D reduced scale RMSE from 0.1361 to 0.0664, a **51.2%** reduction. When both methods already knew realized travel, the reduction fell to **12.2%**. Spatial RMSE increased slightly from 0.3417 to 0.3438. The extra information was useful for global stiffness. This particular decoder did not turn it into better spatial recovery.

### 18 December · Can the particle filter use force and indentation?

[Full analysis](../results/elasticity/scale/README.md) · [Training checks](../results/elasticity/scale/training.json) · [Calibration and reproduction](../results/elasticity/scale/summary.json)

At press $t$, the extra likelihood predicts $Y_t=(F_t,P_t)$ using the scale and the displacement history through that press,

$$
Y_t = a_t + b_t s + B_t Z_{1:t} + e_t .
$$

The intercept is $a_t$, $b_t$ maps scalar stiffness to the sensor channels, $B_t$ models dependence on the already observed displacements and the residuals $e_t$ have a joint cross-contact covariance. We whiten each selected channel set in chronological order. Because $s$ is an average over 216 cells, an additional scalar precision $g$ contributes $g/216^2$ to every entry of the field precision matrix. This updates the whole posterior through its existing dependencies.

On one machine, ZFP reduced scale RMSE from 0.27097 to 0.07218 (**73.4%**) while spatial RMSE changed from 0.32469 to 0.32401. ZF alone reached 0.07122 scale RMSE. Two checks failed.

- The baseline's localization average precision (AP) changed from 0.41109 to 0.40816 across devices. The absolute difference of 0.00293 exceeded the 0.002 tolerance. The original and adapted algorithms agreed on the same machine.
- The nominal 90% field intervals covered **84.09%** of true values, below the 85% minimum. Centered-field coverage was 83.18%.

These results describe an exploratory comparison on this schedule. The likelihood has no fitted response for arbitrary new actions.

### 20 December · Is there local information beyond scale?

[Full analysis](../results/elasticity/force/README.md) · [Six decisions](../results/elasticity/force/decision.json) · [All estimates](../results/elasticity/force/metrics.csv)

Gain is $100(1-\mathrm{SSE}_{+F}/\mathrm{SSE}_{base})$ in percent. Positive values mean smaller squared error after adding force. Intervals adjust for six comparisons. The decision rule also requires at least 1% gain and a positive paired 95% lower bound against a shuffled-force control.

| Known inputs | Centroid gain | Volume gain | Contrast gain |
| --- | ---: | ---: | ---: |
| S | +3.32% [0.73, 6.06] | +13.38% [3.93, 21.45] | +8.88% [0.24, 17.25] |
| SZP | −0.29% [−0.69, 0.07] | +1.70% [−3.35, 5.71] | −0.68% [−5.60, 4.22] |

All three scale-only controls met the criteria. None met them when the controller already had displacement and indentation in addition to true scale. The sensor-only ZP comparison also gave no clear local gain. The oracle S comparison measures conditional prediction, without claiming a controlled physical intervention on stiffness.

## Reproduce the results on CPU

From the repository root install the [base requirements](../requirements.txt). These commands do not launch Newton. Run with Python assertions enabled. A single BLAS thread per worker reduces overhead.

```sh
python -m research.elasticity
python -m unittest discover -s research/checks -t . -p "test_elasticity*.py" -v
```

The verifier refits eight conditional laws, recomputes the paired scale estimates and differences from the archived per-object values and rescores all 536 force estimates and intervals from held-out predictions. It checks that the original failed gates remain recorded. The paired bootstrap resamples intact pairs 10,000 times, conditional on the fitted predictions. Intervals exclude refitting variation.

Use fresh output directories for full CPU refits and a one-object, four-arm posterior replay.

```sh
python -m research.elasticity joint --workers 2 --out runs/joint
python -m research.elasticity force --workers 2 --out runs/force
python -m research.elasticity replay --object 0 --out runs/scale
```

The [joint analysis](../research/elasticity/joint.py) reconstructs dense measurements conditional on the stored Z values. The [force refit](../research/elasticity/force_fit.py) reuses the same force and travel noise streams, fitting each fold independently before [scoring](../research/elasticity/force_score.py). The [replay](../research/elasticity/scale.py) fits the [conditional law](../research/elasticity/scale_law.py) without the selected object's fold, then saves the posterior mean, mask probabilities and within-chain intervals at presses 1, 3, 6 and 12. CPU and GPU particle draws can differ.

[Common data](../results/elasticity/joint/data.npz) holds relative log stiffness `x`, evaluation `mask`, object `pairs`, material digests `sig`, force `F` in N, travel `P` in mm, noisy `Z`, clean projected values `clean`, frozen posterior means `SMC`, camera points, covariances and assumed noise. For zero-based contact index `t`, arrays `d{t}`, `v{t}`, `ix{t}`, `b{t}` contain pixel displacements, visibility, marker indices and basis coefficients. See the [action order](../results/elasticity/joint/intake.json). This archive is sufficient to rerun the readouts. The separate repeat controls use the [24-background recording archive](../results/nlpair/README.md).
