# Uncertainty learning for deformable objects

Can a sequence of presses reveal a stiff region hidden inside a soft object? This repository contains the Newton simulation platform, fitted models, calibration code, sequential Monte Carlo (SMC) inference, active contact selection and archived evaluations for a simulated 60 mm gel cube.

**Current model · `delta_h`** combines the corrected displacement response with a learned cross-contact error kernel. In the 15 December 2026 blind test, average precision for locating stiff cells rose from **0.3165 to 0.4364** after 12 presses. With the original path held fixed, the new estimator reached **0.4352**. Most of the gain came from interpreting the readings more accurately. The extra benefit of changing the planner remains uncertain.

[Run a fresh Newton experiment](docs/newton.md) · [All model versions](docs/versions.md) · [Research code](research/README.md) · [Weights and checksums](weights/README.md) · [16 December results](docs/covariance.md) · [Interactive report](report/index.html)

## Start here

**To simulate new objects**, follow the [Newton installation guide](docs/newton-install.md) for Python 3.12 and an NVIDIA GPU. The simulator builds a new gel mesh, moves the probe, acquires two camera views and updates the posterior. You can test fixed, sliding and partially bonded bases without downloading scenes or private datasets.

After installing the Newton dependencies, run these commands from the repository root.

```sh
python -m newton_lab.check_env
python -m newton_lab --material 0423 --actions 136 --out runs/first
python -m newton_lab.view runs/first
```

Open `runs/first/view_01.html` to rotate the surface and inspect the press at 6 frames/s. The [experiment guide](docs/newton.md) covers adaptive and random paths, materials, all 14 support configurations, camera checks and model comparisons. The [paired benchmark](docs/newton-paired.md) reproduces the December 15 study design with fresh measurements.

**To explore the experiments without Python**, clone the repository and open `report/index.html` in a browser. GitHub shows the file as source. The English report runs offline with seven embedded videos, a nine-step explanation of the inference loop, interactive 3D posterior maps and ten paired bootstrap demonstrations. The final section shows the [16 December covariance study](docs/covariance.md) on five archived paths.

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
