# One recorded path on a simulated object

`object_0423.npz` contains 12 contacts from the December 15, 2026 blind test. The ΔH model chose its own actions. They are zero-based IDs in the original 150-action catalogue, with only the 75 actions at 5 mm available. Action 136 was followed by 016. Each contact started from the gravity-settled state with a fully bonded base.

| Array | Shape | Purpose |
| --- | --- | --- |
| `actions` | 12 | Unique actions in acquisition order |
| `observations` | 12 × 16 | Noisy, compressed displacement readings, before subtracting the model intercept |
| `reference_probability` | 12 × 216 | Archived posterior inclusion probabilities after each press |
| `reference_ig` | 12 | Estimated information gain of the selected action before each press |
| `truth_x` | 216 | Simulated log stiffness relative to 10 kPa, for evaluating forward predictions |
| `truth_mask` | 216 | Ground-truth inclusion mask used for scoring |

Only `actions` and `observations` are needed for inverse replay. The other four arrays are for evaluation. A fixed recording cannot answer what the cameras would have seen on another path. One case illustrates the mechanism and does not estimate population performance.

In the top plane of the 6 × 6 × 6 array, cell (2, 3, 5) went from 4.6% to 96.7% after the second press. This example was selected after scoring. At press 12 the detector missed a second, deeper region. See the [interactive replay](../report/index.html#smc).

Source record `h_loop_v1/results/replay/052.npz`, member 1, object 423. Source SHA-256 verified against both the individual and batch receipts.

```text
9ab16f1860fcb0c2eacf67faacfd29f37322476e3fe20d92719af242af61e691
```

## Check the camera readout

[tracks_0423.npz](tracks_0423.npz) contains the 12 original Newton hold measurements in the same action order as `object_0423.npz`. Each press has two views of 720 markers, a visibility mask, four probe positions and force vectors, the physical hold times, contact geometry and settling diagnostics. The displacement is the mean over the four hold frames in pixels. The camera basis and sensor covariance come from `weights/gravity.npz`.

Run `python -m newton_lab.reference` with NumPy and SciPy to re-extract the 16 channels and add the original sensor noise for every press. To generate new trajectories and compare them with these holds, follow the [Newton experiment guide](../docs/newton.md#3-compare-estimators-on-identical-contacts).
