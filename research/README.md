# Deformation inference and active palpation

These research modules contain the experiment kernels for the 9–16 December 2026 models. The included [frozen parameters](../weights/) and [recorded press sequence](../examples/object_0423.npz) support replay on a CPU. Use the [Newton platform](../docs/newton.md) to generate new observations and run closed-loop experiments.

## Recent experiments

Install `requirements.txt` and run these commands from the repository root with assertions enabled. The checks below use the shipped data and require no Newton installation. Use [the Newton guide](../docs/newton.md) for fresh physical trials.

| Command | What it recomputes |
| --- | --- |
| `python -m research.sensing` | Sensing forecasts, finite decision controls and policy comparisons |
| `python -m research.elasticity` | Checks of force, scale and displacement results on the same 512 objects |
| `python -m research.spatial` | Spatial response refits, forward estimates and reconstruction diagnostics |
| `python -m research.geometry size --pixels` | Six-fold classification from all 5,184 paired size-study camera holds |
| `python -m research.geometry volume` | Volume ordering, held-out predictions, bootstrap intervals and permutations |
| `python -m research.geometry design` | Input fields for the ongoing matched volume and contrast experiment |

Read the [study index](../results/README.md) for the full replay options, exclusions and interpretation. Run `python -m unittest discover -s research/checks -t .` for the research test suite.

## Run the two-chain filter

For the separate controlled experiments, see the [matched recordings and analysis guide](../results/nlpair/README.md). Run `python -m research.nlpair --pixels` to reconstruct the camera measurements and check all published paired effects. This uses the same frozen model and never starts a new simulation.

Run these commands from the repository root in a Python virtual environment. The CPU implementation was checked with Python 3.10, NumPy 2.2.6, SciPy 1.15.3 and PyTorch 2.5.1.

```sh
python -m pip install numpy scipy torch
python -m research.runtime --steps 2 --suggest
python -m research.runtime --version delta_h
python -m unittest discover -s research/checks -t . -v
```

The CLI reads one action ID and 16 camera coefficients at a time from simulated object 0423. Each line reports the most probable voxel and its posterior probability. Use `--suggest` to see the policy's proposal before each update. The replay always follows the archived path because the file only contains measurements for those actions. The model never receives the true stiffness field, true inclusion mask or reference posterior during inference.

The original studies used CUDA. CPU and CUDA random number streams differ, so reruns can select different actions and produce different particle estimates. Set `PALPATION_DEVICE=cuda` before importing the package to use a compatible CUDA installation. The CPU tests compare the adapter and the original controller using the same seed and backend. The saved `reference_probability` in the example is the historical result, not a requirement of bitwise agreement across backends.

```python
import numpy as np
import torch
from research.runtime import make_filter

torch.set_num_threads(2)
f = make_filter(version="delta_h")
print("Suggested first action", f.choose())

with np.load("examples/object_0423.npz", allow_pickle=False) as trial:
    for action, observation in zip(trial["actions"], trial["observations"]):
        p = f.update(action, observation)
        print(int(action), int(p.argmax()), float(p.max()))
```

For an online experiment, call `a = f.choose()`, acquire the 16 camera coefficients for that exact action, then call `f.update(a, y)`. Each proposal consumes planning samples. The state persists across presses on the same object. Create a new filter and seed for a new object. Action IDs index [actions.json](../weights/actions.json) from zero. The 75 eligible deep actions use 5 mm indentation and a 12-press budget.

## Version map

| Experiment | Where to start | What changes |
| --- | --- | --- |
| 9 Dec, matched model | [fem.py](fem.py), `EarlyFilter("ideal")` | A bonded, quasi-static finite-element tangent generates and explains whitened displacements. |
| 9 Dec, direct Newton | `EarlyFilter("direct")` | Camera tracks from an independent simulator are compressed into 16 channels and fitted by a reduced-order model. |
| 10 Dec, stiffness correction | `EarlyFilter("bias")` | A shared material-aligned factor and a correction for depth and global stiffness enter the likelihood. |
| 12 Dec, gravity refit | `EarlyFilter("gravity")` | Refit the observation model under gravity with a bonded base. |
| 13–14 Dec, matched-depth control | `make_filter("gravity")` | Same gravity fit, restricted to the fixed-depth pool. |
| 14 Dec, residual kernel | `make_filter("k")` | Mix in the learned residual cross-contact kernel while preserving single-press marginals. |
| 15 Dec, local sensitivity | `make_filter("delta_h")` | Add the learned local response correction in both inference and planning. |
| 16 Dec, covariance crossover | [hcov_fit.py](hcov_fit.py), [hcov_replay.py](hcov_replay.py) | Cross old and corrected response operators with separately calibrated covariances on fixed paths. These are experimental variants. |

The mixed-depth controller in [early.py](early.py) admits all 150 actions and up to 24 presses. The ideal update expects the 216-vector `G.T @ y`, where `G` and `y` are whitened. A matched observation for a chosen action can be simulated as follows.

```python
import json
from pathlib import Path
import numpy as np
from research.early import EarlyFilter
from research.fem import build

controller = EarlyFilter("ideal")
a = controller.choose()
actions = json.loads(Path("weights/actions.json").read_text(encoding="utf-8-sig"))
rows, _, _, _ = build([actions[a]])
G = rows[0][1]
x = np.zeros(216)
x[42] = np.log(2.0)
y = G @ x + np.random.default_rng(7).standard_normal(G.shape[0])
p = controller.update(a, G.T @ y)
```

For direct, bias and gravity fits, `EarlyFilter.update(a, y, sensor=R)` consumes a 16-vector and an optional action-specific 16 by 16 sensor covariance. With no explicit sensor covariance it uses the nominal matrix in the corresponding weight file. The original early runs projected the actual visibility mask. Use `fem.Operators.observed` with the corresponding tracks to obtain the projected noise factor `L`, then pass `R = L @ L.T`. For new captures, match the archived basis signs and component ordering before applying frozen coefficients. Different linear algebra libraries may choose different valid QR signs.

## What each press computes

1. [smc.py](smc.py) represents a sparse positive stiffness increment over a three-component smooth background. The state variable is log Young's modulus relative to 10 kPa in 216 cells. Two independent chains each use 2,048 particles. Each posterior update uses adaptive tempering, systematic resampling and Gaussian proposals.
2. [blind_contact.py](blind_contact.py) builds the joint displacement error covariance. The single-action block is `F_a F_a.T + D + R_a`. For distinct actions the block is `F_a F_b.T + weight * K_ab`. The weight is 0 for the gravity baseline and 0.5 for the frozen K and Delta-H comparisons. The local constant `K = 16` in the source denotes channel count. The fitted matrix appears as `kernel` or archive key `K`.
3. `innovation` uses a Schur complement to condition the new reading on previous actions. `increment` adds only the new evidence to the accumulated precision and information vector.
4. The S0 planner uses 128 samples from each chain and a 12-direction planning projection. It approximates the sum of expected binary entropy reductions across the cells. [cigi.py](cigi.py) also includes S1 (16-channel marginal whitening) and S2 (16-channel conditional whitening). The default in the December 15 comparison was S0.
5. [blind_route.py](blind_route.py), [cigi_route.py](cigi_route.py) and [hloop_route.py](hloop_route.py) implement the original controllers. Path swaps borrow action IDs and use the receiving object's own observations. The scoring modules evaluate tied spatial average precision, thresholded overlap and whole-pair bootstrap intervals.

To use a crossed covariance, load one complete matrix from the archive. It already includes camera noise. Archive keys `O` and `N` denote the old and corrected sensitivity calibrations. The model version selects the mean separately.

```python
import numpy as np
from research.runtime import make_filter

with np.load("weights/hcov.npz", allow_pickle=False) as cov:
    crossed = make_filter("delta_h", covariance=cov["O"])
```

## Refitting and provenance

[calibration.py](calibration.py) accepts calibration arrays for the dense head, shared residual covariance, stiffness bias and residual kernel. [h_replay_fit.py](h_replay_fit.py) learns one ridge correction per 5 mm action after removing the intercept and global stiffness. Its rows sum to zero so uniform stiffening retains the original derivative. [hcov_fit.py](hcov_fit.py) implements the ten-fold covariance refit, preserving object pairs. These original fits depend on the historical calibration panels. A full fit uses 1,464 objects for the kernel and 1,976 objects for the local response. The single public example cannot train those models.

[sources.json](sources.json) records SHA-256 hashes of the original source files used for these extracts. Release changes include package-relative imports, explicit arrays in place of archive lookup, CPU device selection, and the `early` and `runtime` adapters. The FEM extract keeps the mesh, element assembly, contact tangent and projection operations needed by the experiment. Scheduling, private archive readers, unrelated studies and tests requiring unreleased simulations are excluded. New regression tests exercise the frozen models, inference and camera basis. The [Newton package](../newton_lab/) builds the simulation assets and can generate all paired evaluation paths. Historical training records and the complete raw evaluation archive are excluded. See the [version notes](../docs/versions.md) for interpretation and limits.
