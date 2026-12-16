# Fixed-base palpation models, 5–8 December 2026

These historical numerical models estimate the interior stiffness of a simulated 60 mm cube with its bottom fixed. They retain physical history across six presses. The [version guide](../docs/versions.md) covers the later observation models and boundary conditions.

## Run the checks

From the repository root, use Python 3.10 or later with NumPy and SciPy. Install PyTorch for the recurrent models and particle replay. The four scalar and calibration checks can run without PyTorch. All examples run on CPU.

```sh
python -B -m unittest -v legacy.test_legacy
```

The scalar model uses an absolute log apparent modulus in Pa. Each call to `condition` takes the complete history. The information score is in nats for each of 150 actions.

```python
from legacy.scalar import build

prior = build()
print(prior.information(samples=1024).argmax())
posterior = prior.condition([0, 4], [9.5, 9.8])
print(posterior.mean.shape, posterior.intervals()[0].shape)  # 216 regional estimates
```

For the nine-channel model, this example generates a synthetic path at uniform 10 kPa and supplies those observations to the December 8 particle filter. The 16 particles are for a quick check. The recorded study used 2,048.

```python
import numpy as np
import torch
from legacy.emulator import Forward
from legacy.slab import Replay

torch.set_num_threads(1)
actions = [0, 4, 28, 97, 111, 149]
model = Forward()
mean, covariance = model.evaluate(np.zeros((1, 343)), actions, version="policy")
replay = Replay(actions, arm="C", particles=16, seed=42, forward=model)
for observation in mean[0]:
    print(replay.observe(observation))
log_E, (lower, upper) = replay.estimate()
print(log_E.shape, covariance.shape)  # (216,) and (54, 54)
```

## What changed

| Date | Version and numerical source | How to use it |
| --- | --- | --- |
| Dec 5 | Scalar contact observation and Gaussian mixture. `actions.py`, `scalar.py`, `posterior.py` | `build()` restores two calibration fits crossed with three background priors. The two fits retain 99.9983% of the original evidence mass. |
| Dec 6 | Reduced mechanics and recurrent material point method (MPM) emulator. `emulator.py` | `Forward(label)` accepts `initial`, `75`, `100`, `150` or `158`. Use `version="mpm"` for the original mean and sensor covariance. |
| Dec 6 | Explicit MPM prediction error. `error.py`, `recalibrated_error.py` | Use checkpoint 158 with `mpm_error` for the 58 internal histories or `mpm_recalibrated` for the independent 40-case calibration with two extra features for stiffness outside 500–200,000 Pa. |
| Dec 7 | Direct Newton response fits. `newton_fit.py` and `emulator.py` | `pilot`, `dev150` and `dev450` use different ridge fits on a frozen encoder. `depth` scales the residual covariance by pressing depth. `object` adds a shared error across presses. `policy` refits the mean and error law on policy-matched paths. |
| Dec 8 | Prior comparison with the frozen policy-matched model. `slab.py` | `Replay` supports A, the original 1,025 geometry hypotheses including absence, B, a smooth field alone, and C, a correlated sparse field with continuous contrast. |

### Physical and statistical assumptions

* Five faces, five positions per face, two nominal depths (3 and 5 mm) and three angles (−15°, 0°, +15°) give 150 actions. The scalar observation uses actual indentation and normal reaction during the hold. A Hertz conversion with a 9 mm probe radius and Poisson ratio 0.43 gives an apparent modulus. The likelihood accounts for departures from that approximation.
* The scalar model uses elastic energy sensitivities over 216 fixed regions. Its `K` denotes the covariance of the persistent bias over actions. The posterior marginalizes bias when scoring expected information gain about material. The later learned covariance models have different parameterizations.
* The recurrent input `z` is a batch of 343 nodal values of log(E / 10,000 Pa). Optional `h` has eight entries per sample. The first three indicate absence, box or sphere. The next three encode the center relative to (0, 0, 30 mm) divided by 30 mm. The final two are size divided by 30 mm and log contrast divided by log(20).
* A rank-128 Galerkin solve and a neural encoder operating on 512 material points feed a 128-unit recurrent cell. The MPM head predicts 32 outputs. Channels `17:26` provide the log apparent modulus relative to 10 kPa and eight normalized displacement summaries. The error laws return a separate 54 × 54 covariance for each candidate. The other heads share one covariance across the batch. All include sensor noise.
* The Newton head uses 159 features per step. Its final ridge fit used 660 paths with weights totaling 540 objects. Calibration used 140 paths with weights totaling 80 objects. Overlapping calibration objects use leave-one-object-out predictions. `newton_fit.calibration` expects `X`, `y`, `L` (sensor Cholesky factors), `actions`, `weights`, `name` and Boolean `fit` and `cal` masks.
* The sparse prior used 43 positive calibration objects. The inclusion probability is 0.70. Conditional on presence, the fitted mean volume fraction is 3.74%, correlation length is 10 mm and log contrast lies between 0.622 and 3.061. Sequential Monte Carlo uses four tempering steps and resamples below half the particle count.

## What the experiments established

On the December 7 independent prediction check, the policy-matched model covered 86.39% of reaction observations and 87.19% of displacement observations with nominal 90% intervals. The original information-gain policy reduced inclusion log-modulus RMSE by 0.131 from the initial estimate after six presses. Random pressing also reduced it by 0.155. These within-policy changes alone cannot establish superiority over random pressing.

The December 8 analysis reused paths for the same 80 objects, including 54 positives. No new simulations were run. For six random presses, C improved coverage inside inclusions by 11.2 percentage points over B. Its inclusion coverage still reached only 61.1%, compared with 87.8% over all fixed regions. The C minus B inclusion RMSE difference was +0.008 with a 95% interval of [−0.008, +0.025]. This replay failed the prespecified criterion. Global coverage can obscure poor localization.

## Scope and provenance

The numerical routines were extracted from the original uncertainty-sequence, nonlinear MPM, emulator-error and Newton training studies. CPU wrappers replace the original experiment runners. `weights/` contains numeric NPZ archives and JSON parameters. The six strain factors per tetrahedron reconstruct the reduced stiffness blocks to about 1.1 × 10⁻¹⁴ relative error. All 150 scalar prior information scores agreed with the historical receipt to within 3 × 10⁻¹⁶ during conversion.

This package supports inference, calibration functions, the original recurrent training loss and fixed-path replay. It excludes simulator infrastructure, raw trajectories, large solver libraries, optimizer state, and the full data collection and policy selection pipelines. The examples verify the numerical models. Reproducing the reported cohort statistics requires the original experimental data.
