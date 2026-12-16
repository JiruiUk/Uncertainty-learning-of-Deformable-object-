# Reproduce the December 15 paired experiment

Does a better model help because it interprets the readings more accurately, because it chooses better press locations, or both? This experiment generates new Newton readings and separates these effects by exchanging action sequences between objects and evaluating both estimators on the same readings.

Start with the [Newton installation](newton-install.md) and [one physical press](newton.md). Run the following commands from the repository root in that environment. The paired experiment uses the released, frozen K and ΔH weights. It regenerates the test objects, contacts, noise and posterior updates. It does not fit those weights or read the archived test outcomes.

## Start with one pair

```sh
python -m newton_lab.paired --out runs/pairs --start 0 --count 1
```

This is also the default when both range flags are omitted. Pair 0 contains objects 215 and 496. Each gets ten 12-press paths, for 240 posterior updates in one pair. Physical simulations are shared whenever multiple paths request the same action on the same object. Only a completed pair is saved. To include the object shown in the interactive report, run pair 52, which contains objects 523 and 423.

```sh
python -m newton_lab.paired --out runs/pairs --start 52 --count 1
```

Use one process per output directory. Newton uses the first visible CUDA device. Inference also defaults to CUDA. Keep the same software versions, numerical settings, hardware and inference device throughout the run. The report's original accelerator and a local GPU can produce different trajectories because small changes to simulation or particle draws can change the action with the largest estimated information gain.

## Complete and score the cohort

```sh
python -m newton_lab.paired --out runs/pairs --start 0 --count 384
python -m newton_lab.paired --out runs/pairs --score
```

This is a substantial GPU workload. The original study used 30,224 unique physical contacts across 768 objects. Reserve several gigabytes for output. You can split the same run into consecutive ranges, for example `--start 0 --count 16` followed by `--start 16 --count 16`. The valid pair indices are 0 through 383.

Repeat the acquisition command after an interruption. The runner verifies checksums and skips completed pairs. An interrupted pair starts again at its first press. It rejects mismatches in the recorded input files, generated material hashes, pair order or acquisition environment. If inputs change or a completed pair fails verification, keep the original directory for diagnosis and start a separate run in an empty directory.

Scoring uses CPU and checks all 384 pairs before publishing results. It regenerates the material fields to check their hashes, so use the same environment and numerical settings as acquisition. No population claim is computed from a selected subset.

## What happens in a pair

1. The [material generator](../newton_lab/material.py) regenerates all 768 log stiffness fields on the original random stream 1371. It draws a spatially correlated background, adds a thresholded random field when the inclusion process is active, then pairs objects using a separate permutation. The 530 positive objects and 238 negatives remain hidden from inference.
2. Each object has a fully bonded base. Before every unique contact Newton resets it and equilibrates under gravity for up to eight simulated seconds. The probe targets one of 75 actions at 5 mm nominal depth. The camera measures displacement from that object's settled surface, averages four hold frames and compresses the visible tracks to 16 coefficients.
3. The original sensor model assigns one noise draw per object and action. A repeated request on the same object receives exactly the same noisy reading. When the partner's action IDs are applied to the other object, its own physical responses and noise are used.
4. Both estimators use the same cross-contact error kernel K. The earlier estimator uses H. The updated estimator uses H + ΔH. Each maintains two chains with 2,048 particles each. The active paths maximize estimated information gain over unused 5 mm actions. Random paths sample without replacement.

The first letter of each three-letter code selects the estimator. The second selects the path generator. A refers to the object's own path and B to its partner's path.

| Codes | Estimator | Source of action IDs |
| --- | --- | --- |
| OOA, OOB | Earlier | Earlier planner on the object or partner |
| NNA, NNB | Updated | Updated planner on the object or partner |
| NOA, NOB | Updated | Earlier planner on the object or partner |
| ONA, ONB | Earlier | Updated planner on the object or partner |
| OR, NR | Earlier, updated | Same random sequence for both estimators |

## Inspect the outputs

`run.json` records the pair order, source and weight hashes, material hashes and environment. Each `pair-NNN/` contains a checksum receipt and `data.npz`. The arrays indexed by `object_id` and `action_id` contain one row per unique simulated contact. They include the two-camera mean displacement, visibility mask, four hold timestamps, forces and probe positions, settling diagnostics, clean readout, noise and observation. Each arm also stores its action sequence, forecasts and posterior summaries by step.

```python
import numpy as np

with np.load("runs/pairs/pair-000/data.npz", allow_pickle=False) as z:
    i = z["ids"][0]
    a = z["NNA_actions"][0, 0]
    row, = np.flatnonzero((z["object_id"] == i) & (z["action_id"] == a))
    print("Object and first action", i, a)
    print("Four hold times in seconds", z["hold_time_s"][row])
    print("Camera features", z["observation"][row])
    print("Posterior after 12 presses", z["NNA_prob_12"][0].reshape(6, 6, 6))
```

`--score` writes `result.json` and `vectors.npz` in the run directory. Under `steps → 12 → contrasts`, inspect the `ap` mean and `ci95` for each comparison. Average precision (AP) measures the ranking of truly stiff cells on positive objects. Higher is better. Intervals resample whole object pairs 10,000 times. An interval containing zero leaves the sign of that difference unresolved.

| Result key | Difference | Question |
| --- | --- | --- |
| `delta_A` | NNA − OOA | How much did the complete system improve? |
| `A_inference_old_paths` | NOA − OOA | How much did the estimator help with action IDs held fixed? |
| `A_path_new_inference` | NNA − NOA | How much did the planner help with the estimator held fixed? |
| `G_new` | NNA − NNB | Does the updated planner tailor the path to the measured object? |
| `A_new_random` | NNA − NR | How much does the updated policy gain over a random path? |

The first contrast is the sum of the second and third. The [archived comparison](../README.md#what-the-evidence-supports) provides reference values. Detection and false alarms use the previously frozen [gravity thresholds](../weights/thresholds.json) at presses 6 and 12. The variance percentage uses the original mean prior variance of 0.366541856326416. The calibration check separately evaluates coverage of nominal 90% intervals and adjusted rank tests.
