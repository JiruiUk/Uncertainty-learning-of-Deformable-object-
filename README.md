# Uncertainty learning for deformable objects

Can a sequence of presses reveal a stiff region hidden inside a soft object? This repository contains the Newton simulation platform, fitted models, calibration code, sequential Monte Carlo (SMC) inference, active contact selection and archived evaluations for a simulated 60 mm gel cube.

**Current model · `delta_h`** combines the corrected displacement response with a learned cross-contact error kernel. In the 15 December 2026 blind test, average precision for locating stiff cells rose from **0.3165 to 0.4364** after 12 presses. With the original path held fixed, the new estimator reached **0.4352**. Most of the gain came from interpreting the readings more accurately. The extra benefit of changing the planner remains uncertain.

[Run a fresh Newton experiment](docs/newton.md) · [All model versions](docs/versions.md) · [Research code](research/README.md) · [Weights and checksums](weights/README.md) · [Interactive report](report/index.html)

## 20 December 2026 · Can we recover the shape and stiffness of a buried inclusion?

The new spatial response model reduced full-field log stiffness RMSE from **0.3875 to 0.3628** after 12 presses on 96 positive test objects. Inside the inclusion, its nominal 90% intervals covered only **43.45%** of true values. The model failed the combined evaluation criteria. **`delta_h` remains the default** while those errors are investigated.

| Question | Result and replication guide |
| --- | --- |
| Does adapting to each object help? | [Adaptive pressing gained 0.0255 AP over a trained fixed schedule](docs/sensing.md) on a separate 512-object test. |
| What does force add? | [Force reduced whole-object stiffness error](docs/elasticity.md). The joint posterior failed two checks and remains exploratory. |
| Can a compact hard inclusion be distinguished from a wider, softer one? | [The controlled comparison](docs/size.md) reached 90.94% accuracy with 16 coefficients and 96.57% with dense displacements. Includes 5,184 camera holds. |
| Can the estimator reconstruct an unseen field? | [Spatial models and the known-background intervention](docs/spatial.md) compare forward fits, posterior errors and coverage. |
| How much volume information is lost in compression? | [At 20 mm top clearance](docs/volume.md), dense displacement improved size ordering by 2.66 percentage points with stiffness contrast held equal. |
| Can size and stiffness be separated on the same background? | [Ongoing matched experiment](docs/factorial.md) with 32 backgrounds and two independent repeats. Design and code only. |

See the [data index](results/README.md) and [CPU reproduction commands](research/README.md#recent-experiments). The offline presentation is an earlier snapshot. The linked study pages contain the latest results.

## 16 December 2026 · How much information survives at depth?

We held the estimator and planner fixed and collected **4,896 Newton contacts** on 24 matched backgrounds. Moving a sixfold-stiffer inclusion from the surface to 10 mm below it reduced the measured gain along the model's predicted direction from **1.246 to 0.574**. Repeating the buried condition confirmed the drop. Repeated presses also varied enough to make the evidence for strong material nonlinearity inconclusive.

| Research question | Evidence |
| --- | --- |
| What did adaptive contact add beyond pressing deeper? | [Active sensing experiments, controls and negative results](docs/active-feedback.md) |
| Did a new covariance fix underestimation? | [Fixed-path covariance comparison](docs/covariance.md) |
| How much does knowing the true location help? | [Four-way known-mask study](docs/known-mask.md) |
| Does the smooth background absorb the missing stiffness? | [Depth and background analysis](docs/depth-response.md) |
| Can the model distinguish buried targets? | [Matched experiment](docs/nonlinearity.md) · [Protocol](docs/nonlinearity-protocol.md) · [Recordings and replication](results/nlpair/README.md) |

## Start here

**To simulate new objects**, follow the [Newton installation guide](docs/newton-install.md) for Python 3.12 and an NVIDIA GPU. The simulator builds a new gel mesh, moves the probe, acquires two camera views and updates the posterior. You can test fixed, sliding and partially bonded bases without downloading scenes or private datasets.

After installing the Newton dependencies, run these commands from the repository root.

```sh
python -m newton_lab.check_env
python -m newton_lab --material 0423 --actions 136 --out runs/first
python -m newton_lab.view runs/first
```

Open `runs/first/view_01.html` to rotate the surface and inspect the press at 6 frames/s. The [experiment guide](docs/newton.md) covers adaptive and random paths, materials, all 14 support configurations, camera checks and model comparisons. The [paired benchmark](docs/newton-paired.md) reproduces the December 15 study design with fresh measurements.

**To explore the experiments without Python**, clone the repository and open `report/index.html` in a browser. GitHub shows the file as source. The English report runs offline with seven embedded videos, a nine-step explanation of the inference loop, interactive 3D posterior maps and ten paired bootstrap demonstrations. It also covers the covariance replay and the matched depth experiment.

**To replay the model**, use a virtual environment with Python 3.10 or 3.11. These commands run from the repository root. No simulator, cluster account or GPU is needed for the recorded example.

```sh
git clone https://github.com/JiruiUk/Uncertainty-learning-of-Deformable-object-.git
cd Uncertainty-learning-of-Deformable-object-
python -m pip install -r requirements.txt
python -m research.runtime --steps 2 --suggest
python -m research.runtime --version delta_h
```

The recorded sequence starts with actions 136 and 016. The filter receives the action ID and 16 observed coefficients at each update. `--suggest` also shows the planner's current proposal. Proposals can differ from the archived GPU run because the particle sampler uses different random streams on CPU and CUDA. The replay always uses the measured action for the corresponding observation.

**For NumPy-only checks**, install NumPy and run the commands below. The first uses the known material in the example to evaluate the forward model. The second verifies all main parameter hashes and recomputes eight paired confidence intervals.

```sh
python -m deformation --version delta_h
python -m deformation.verify
```

## Which model should I use?

| Goal | Entry point |
| --- | --- |
| Run 12 fresh adaptive contacts | `python -m newton_lab --material multiple --presses 12 --out runs/adaptive` |
| Reproduce the paired study | [Acquire and score 384 pairs](docs/newton-paired.md) |
| Replay the current 12-press model | `python -m research.runtime --version delta_h` |
| Compare the earlier K and gravity models | `python -m research.runtime --version k` or `--version gravity` |
| Use the matched FEM, direct Newton or bias-corrected model | [EarlyFilter and examples](research/README.md#version-map) |
| Replay the four crossed covariance models | `python -m research.runtime --version nn` or `oo`, `on`, `no` |
| Study the earlier uncertainty estimators | [5–8 December archive](legacy/README.md) |
| Fit on new calibration data | [Calibration inputs and routines](research/README.md) |

### What happens during one press?

The estimator keeps two chains of 2,048 candidate material states. It uses the current distribution to predict which unused action would most reduce uncertainty about stiff-cell locations. The simulated cameras capture surface motion. A linear Gaussian observation model predicts the displacement features of each candidate and accounts for errors correlated across contacts. The filter updates the weights, recomputes the probability that each cell is stiff and chooses the next action. The gel returns to its gravity-settled state for each press. The posterior carries over.

## What the evidence supports

The independent blind test used 768 objects, including 530 with stiff regions. The model selected 12 unique actions from 75 candidates at 5 mm depth. Each pair of objects could exchange paths to test whether an action sequence benefited the object that selected it.

| Press 12 comparison | Mean AP difference | Paired 95% interval |
| --- | ---: | ---: |
| Updated vs previous model, each on its own path | +0.1200 | [+0.1003, +0.1399] |
| Change inference on the previous path | +0.1187 | [+0.1036, +0.1341] |
| Change path with new inference fixed | +0.0013 | [−0.0154, +0.0177] |
| Updated model on its own vs partner path | +0.0439 | [+0.0291, +0.0589] |
| Updated model on its own vs random path | +0.0734 | [+0.0562, +0.0908] |

AP measures how highly true stiff cells rank. At the frozen operating threshold the current model detected 313 of 530 positives, missed 217 and flagged 9 of 238 negatives. An object-level hit can miss a second inclusion. The [0423 example](examples/README.md) shows this failure.

The 16 December covariance refit reduced centre probability bias but decreased AP on fixed random paths by 0.0171 and increased false positives from 12 to 48 of 238. It remains an experimental option. These tests used simulation. The reported validation of the latest models used fully bonded bases under gravity. Performance under sliding, partial support and real cameras remains open.

## Reproducibility

With NumPy and SciPy installed, the following checks use the recorded measurements without starting a simulation. Add `--pixels` to the first command to reconstruct all 4,896 camera readouts.

```sh
python -m research.nlpair
python results/depth_response/check.py
```

To run the full test suites, install the [research dependencies](requirements.txt).

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s research/checks -t . -v
python -m unittest legacy.test_legacy -v
```

- [Recorded example](examples/README.md) includes a complete 12-press observation sequence, archived probabilities and labels for scoring.
- [Evaluation data](results/README.md) contains aggregate tables and paired scores for independent checks. The intervals resample complete object pairs 10,000 times.
- [Research kernels](research/) include calibration, residual conditioning, SMC updates, expected information gain, FEM operators and scoring. [Source hashes](research/sources.json) identify the original research files.
- [Parameter archive](weights/manifest.json) lists each model asset and its source. The matched FEM statistics were reconstructed using the original numerical operator.

The Newton experiments generate new measurements with the released weights. Isaac Lab, Newton, Warp and PyTorch are installed as external dependencies. The full historical training trajectories and private cluster infrastructure are excluded. Repeating the full calibration requires the original data or new compatible simulation panels.
