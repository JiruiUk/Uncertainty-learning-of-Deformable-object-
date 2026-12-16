# Run a Newton palpation experiment from scratch

The simulator creates a 60 mm gel cube from tetrahedra, assigns stiffness to its interior and moves a spherical probe under force feedback. Two virtual cameras measure how the exterior deforms. The released estimator uses those measurements to infer which cells contain stiffer material. The default planner then chooses the next press.

[Install Newton on Windows or Linux](newton-install.md) · [Run the 768-object comparison](newton-paired.md) · [Model equations and versions](../research/README.md)

## 1. Make a fresh measurement

Follow the [installation guide](newton-install.md) for Git, Python 3.12, an NVIDIA GPU and the pinned dependencies. Run commands from the repository root with the Newton environment active. Use a new output directory for each single-object run. The first launch can spend time compiling GPU kernels.

```sh
python -m newton_lab.check_env
python -m newton_lab --material 0423 --actions 136 --out runs/first
python -m newton_lab.reference runs/first
python -m newton_lab.view runs/first
```

This draws the material for object 423 again, settles it under gravity, executes action 136 in Newton and performs one posterior update. Neither the simulator nor the planner reads the example measurements. The separate reference command compares the fresh result with the first archived hold. Look for a completion message and `runs/first/summary.json`.

Open `runs/first/view_01.html` locally in a browser. Drag to rotate the surface, press **Play** or move the slider. The orange sphere is the probe. White markers show pinned surface nodes. The force value is the estimated normal reaction in newtons. Both coordinates and reaction follow the original recorded frames. The player shows 6 frames per second, one quarter of the 24 Hz physical sampling rate. The timestamp always reports simulation time.

## 2. Let the model choose the presses

```sh
python -m newton_lab --material multiple --seed 7 --presses 12 --out runs/adaptive
python -m newton_lab.view runs/adaptive --press 3
python -m newton_lab --material multiple --seed 7 --policy random --presses 12 --out runs/random
```

Both paths start with the same hidden object and have the same per-action camera noise. The adaptive path uses expected information gain (IG) to select the next unused site. The random path samples without replacement. Compare AP and uncertainty at the same press number. A single object illustrates behavior. To measure a population effect and its confidence interval, use the [paired experiment](newton-paired.md).

### Choose an object

| Option | How the 216-cell field is created |
| --- | --- |
| `--material uniform` | Every cell has Young's modulus 10 kPa. |
| `--material null` | Smooth random background with no added inclusions. |
| `--material prior` | Unconditioned prior draw, which can be negative. |
| `--material single` or `multiple` | Condition on one or several face-connected stiff regions. The default is `multiple`. |
| `--material blind --object-id 423` | Regenerate the December 15 panel and select an object from 0 to 767. The shortcut `--material 0423` selects this example. |
| `--material boundary --object-id 0` | Regenerate the eight-object support panel. IDs 0–3 have inclusions and IDs 4–7 are negative. |

For generated objects, `--seed` controls the material draw and independent policy and sensor streams. The historical panels have fixed material streams. Overriding their seed changes the trial streams only. The default trial seed is 13710101, or 12973041 for the boundary panel. The generator uses geometry and random fields with no color-based segmentation.

### Choose a model and a path

| Model | Contact pool | Default physical setup |
| --- | --- | --- |
| `direct`, `bias` | 150 actions at 3 or 5 mm, up to 24 presses | Bonded base, zero gravity |
| `gravity_mixed` | Same mixed-depth pool | Bonded base under gravity |
| `gravity`, `k`, `delta_h` | 75 actions at 5 mm, up to 12 presses | Bonded base under gravity |
| `oo`, `on`, `no`, `nn` | Fixed or random 5 mm sequences only | Bonded base under gravity |

`delta_h` is the default for the gravity-settled bonded setup. The other supports default to the older `bias` estimator used in the boundary tests. You can explicitly cross models and supports to test generalization. Interpret these as transfer experiments. The latest weights were calibrated on the fully bonded gravity setup.

- With no path flags, one press is selected by IG. Set `--presses` for a longer path. The covariance crossovers and `--capture-only` default to random paths.
- Use `--actions 136 16 28` to prescribe the exact sequence. IDs are zero-based indices into [actions.json](../weights/actions.json). Each entry gives the face, loading direction, depth, position and servo trajectory. An ID is a 5 mm action when its remainder after division by 6 is 3, 4 or 5.
- `--capture-only` collects physical measurements without posterior updates. `--compact` omits full frame histories and disables trajectory playback. The hold measurements remain available for analysis.
- `--device` selects the Newton CUDA device. Set `PALPATION_DEVICE` before launching for a different inference device. Inference defaults to CUDA during acquisition and CPU during offline replay. Keep the same device for a direct numerical comparison.

## 3. Compare estimators on identical contacts

```sh
python -m newton_lab --material 0423 --actions 136 16 28 117 10 82 22 89 11 9 47 59 --out runs/reference
python -m newton_lab.reference runs/reference
python -m newton_lab.replay runs/reference --models gravity k delta_h --save runs/reference/estimates.json
python -m newton_lab.replay runs/reference --models oo on no nn
```

The first command executes all 12 physical presses from a new simulation. Replay then uses those measurements for every selected model. This isolates the effect of changing the estimator. For the effect of changing the planner too, run each model with `--policy ig` or run the [ten-arm comparison](newton-paired.md).

To compare the earlier direct and stiffness-corrected likelihoods, collect a mixed-depth path. This example also works with the earlier 3 mm actions.

```sh
python -m newton_lab --model bias --material single --actions 0 4 33 63 131 --capture-only --out runs/early
python -m newton_lab.replay runs/early --models direct bias
```

The mixed-depth experiments inject camera noise through the actually visible tracks and use that sensor covariance at inference. The newer fixed-depth experiment uses the archived nominal covariance for both noise generation and inference. Replay keeps these two conventions separate. The [matched FEM control](../research/README.md#version-map) has a separate observation generator.

## 4. Test sliding and partial fixation

Use the same object, action IDs and estimator in every condition. The following is a four-contact diagnostic. For the historical policy comparison use `--material boundary` with IDs 0–7, `--presses 24` and each of `--policy random` and `--policy ig` in separate directories.

```sh
python -m newton_lab --material boundary --object-id 0 --support zero_g --actions 4 33 63 131 --out runs/anchored
python -m newton_lab --material boundary --object-id 0 --support friction_05 --actions 4 33 63 131 --out runs/sliding
python -m newton_lab --material boundary --object-id 0 --support fixed_25 --actions 4 33 63 131 --out runs/quarter
```

| Support | Physical anchors and ground | Camera reference |
| --- | --- | --- |
| `bonded` | All 169 bottom nodes pinned, gravity 9.81 m/s², no ground plane | Gravity-settled mesh, with target position and direction transported to its surface |
| `zero_g` | All bottom nodes pinned, no gravity or ground plane | Nominal undeformed surface |
| `friction_02`, `friction_05`, `friction_10` | No pins, gravity and a plane with effective friction 0.2, 0.5 or 1.0 | Nominal surface, 0.75 s initial dwell |
| `fixed_50`, `fixed_25`, `fixed_point` | Half the base, a quadrant or just the central bottom node pinned, gravity and a plane with friction 0.5 | Nominal surface, 0.75 s dwell |

The historical baseline `zero_g` changes gravity and preload as well as support relative to the sliding cases. A difference alone cannot isolate slip. Use `control_all_on` for a fully pinned base with the same gravity, 0.5 friction plane, dwell and probe weight compensation as `fixed_25`. Additional fully anchored controls use the nominal reference. `control_gravity` applies gravity and probe weight compensation, `control_plane` adds only a plane, `control_settle` adds only a dwell, `control_compensation` applies only the upward compensation force, and `control_gravity_settle` combines gravity, compensation and dwell.

Inspect `max_slip_mm`, `max_lift_mm`, `anchor_drift_mm`, `valid_hold` and `visible_fraction` alongside posterior coverage. A shifted reference and weak contact can both degrade calibration. Fewer than two of four samples above 0.01 N flags a weak hold. A visibility failure stops the run and leaves the measured tracks and `partial.json` for diagnosis. Do not treat a stopped sequence as a successful trial.

## 5. Read the output

| File | Contents |
| --- | --- |
| `settings.json` | Version, seed, controller, support and runtime versions |
| `truth.npz` | Hidden log stiffness `x = log(E / 10000 Pa)` and inclusion mask, both in flattened 6 × 6 × 6 order |
| `surface.npz` | Nominal exterior, triangle indices, physical anchors and probe radius |
| `press_01.npz` | Probe positions and force, exterior vertices, seconds, camera displacement, visibility, clean coefficients, injected noise, noisy observation and sensor covariance |
| `posterior_01.npz` | 216 probabilities, mean log stiffness and two chains of 90% equal-tail intervals |
| `summary.json` | Per-press mechanics and scores for completed runs. Capture-only runs omit posterior files and inference scores. |

```python
import json
from pathlib import Path
import numpy as np

folder = Path("runs/first")
row = json.loads((folder / "summary.json").read_text())[0]
with np.load(folder / "press_01.npz", allow_pickle=False) as p:
    print(p["observation"].shape, p["displacement"].shape)  # (16,) (2, 720, 2)
with np.load(folder / "posterior_01.npz", allow_pickle=False) as p:
    probability = p["probability"].reshape(6, 6, 6)
    print("Top cell", np.unravel_index(probability.argmax(), probability.shape))
print("AP", row["ap"], "Interval coverage", row["coverage90"])
```

AP scores how well the posterior ranks the truly stiff cells. It is undefined on negative objects and saved as `null`. Coverage is the proportion of true log stiffness values inside the nominal 90% intervals, averaged over cells and chains. RMSE is measured in relative log stiffness. For calibration claims, examine coverage over many objects.

## What the simulator computes

1. [Material](../newton_lab/material.py) assigns each of the 10,368 tetrahedra the modulus of the cell containing its rest centroid. The density is 1,050 kg/m³, Poisson ratio 0.43 and damping parameter 15. The Lamé parameters are μ = E / [2(1 + ν)] and λ = Eν / [(1 + ν)(1 − 2ν)].
2. [Newton VBD](../newton_lab/backend/scene.py) advances a 2,197-node mesh at 192 ticks/s with two substeps and 20 solver iterations. The 9 mm radius, 20 g probe follows a force-limited position and velocity controller. The commanded depth is nominal. Actual probe motion and reaction forces are measured.
3. For `bonded`, each contact begins with a hard reset and independent settling. Three consecutive 16-tick windows must have RMS speed at most 0.5 mm/s, maximum motion at most 0.05 mm and vertical imbalance at most 1% of the weight. The code rejects inverted elements or failure to settle within 8 simulated seconds. The material and posterior persist across contacts.
4. [Two cameras](../newton_lab/camera.py) project 720 material markers sampled on five faces. Markers must face the camera, stay in frame and avoid probe occlusion throughout four hold samples. The readout requires 85% of the nominal tracks. It averages pixel displacement relative to the pre-press reference and solves a least-squares projection onto the saved 16-column basis.
5. [Sequential Monte Carlo](../research/README.md) updates two independent 2,048-particle chains using the measured coefficients. Only the simulator and scoring functions see the material truth. The current model combines the corrected response H + ΔH with the learned cross-contact error kernel K.

## Reproducibility and limits

Run `python -m newton_lab.reference` without a directory to verify the camera extraction against all 12 archived holds. This CPU check uses the original tracks and noise stream. A fresh GPU simulation can differ because Newton's default solver does not guarantee deterministic contact trajectories. Small changes can also change later IG decisions. The reference comparison reports RMS errors on common visible tracks, force vectors and noisy coefficients per press.

```sh
python -m unittest discover -s tests -v
python -m unittest newton_lab.backend.test_backend -v
```

To include two native Newton contacts in the second test command, set `NEWTON_LAB_GPU_TESTS=1` in the environment beforehand. The simulation experiments start with a newly generated scene and use the [released weights](../weights/README.md). Rebuilding the historical training panels and fitting every version from random initialization is a separate task. The repository includes [calibration routines](../research/README.md#refitting-and-provenance), without the complete historical training archive or private cluster scheduler.

### Release checks

The Windows validation used an RTX 5070 Ti, Python 3.12 and an isolated environment built from verified cached wheels. The pinned environment passed dependency checks. A clean export of the tracked files passed 67 tests, including the native two-contact test. The Linux and online installation commands have not been exercised in this validation.

| Check | Result |
| --- | --- |
| Regenerate the historical blind cohort | All 768 stiffness fields and inclusion masks matched the archive. |
| Recalculate the 12 archived camera observations | Maximum absolute coefficient difference below 1e-12. |
| Simulate the 12 reference actions again | All contacts completed. Per-press RMS displacement differences on jointly visible markers ranged from 0.008 to 0.122 pixels in one run. |
| Check the support settings | All 14 completed a GPU press with action 136 on object 0423. This checks mechanical execution only. |
| Run a fresh pair on objects 215 and 496 | 85 unique physical contacts and 240 posterior updates across the ten arms. |
| Rescore the full archived 384-pair comparison | The AP difference of +0.1200 and paired 95% interval [+0.1003, +0.1399] matched the published comparison. |

The full population result above comes from rescoring existing simulations. Only the two-object check exercised the entire comparison with fresh contacts. Running the full cohort requires the [paired experiment commands](newton-paired.md#complete-and-score-the-cohort).
