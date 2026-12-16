# Model parameters

Start with [the NumPy loader](../deformation/model.py). It selects the appropriate mean and covariance, preserves the action order and includes the sensor term once. For the December 15 closed loop, the three files are `gravity.npz`, `k.npz` and `delta_h.npz`. For particle inference, also use `prior.json`. All NPZ archives contain numerical arrays and load with `allow_pickle=False`.

Run this example from the repository root. It checks the second prediction on the recorded path, conditional on the first observation. Supplying a known stiffness field here is a forward-model check. The inverse filter sees only actions and observations.

```python
import numpy as np
from deformation.model import load_model

with np.load("examples/object_0423.npz", allow_pickle=False) as record:
    model = load_model("delta_h", record["actions"][:2])
    mean, cov = model.conditional_prediction(
        record["truth_x"], record["observations"][:1]
    )
    assert mean.shape == (16,)
    assert cov.shape == (16, 16)
    np.linalg.cholesky(cov)
```

## Which weights belong together?

| Version | Files | Meaning |
| --- | --- | --- |
| `ideal` | `ideal.npz` | Matched, bonded, small-strain finite-element model. The same tangent operator generates and interprets the noisy visible displacements. |
| `direct` | `direct.npz` | Bonded Newton simulation at zero gravity. The surrogate uses a fitted affine mean and independent residuals. |
| `bias` | `bias.npz` | Same physical assumptions as direct. Includes a shared object effect and a correction for overall stiffness and depth. |
| `gravity` | `gravity.npz` | Refit on fully bonded objects under gravity. Each press starts from the settled state. |
| `k` | `gravity.npz` + `k.npz` | Same mean. Adds correlations between residuals of different presses. |
| `delta_h` | `gravity.npz` + `k.npz` + `delta_h.npz` | Replaces the local sensitivity and planning projections. Keeps the K error model. |
| `oo`, `on`, `no`, `nn` | `gravity.npz` + `hcov.npz`, also `delta_h.npz` when the first letter is `n` | December 16 fixed-path experiments. The first letter selects the mean. The second selects the refitted covariance. |

The boundary studies used an existing zero-gravity estimator under changed simulation conditions. These weights do not establish performance on a sliding or partially attached base.

## Indices and units

- `x[i] = log(E[i] / 10000 Pa)`. A field has 216 cells. For zero-based coordinates `(u, v, w)` the flat index is `36*u + 6*v + w`. The top layer has `w = 5`.
- `actions.json` records all 150 poses with the original zero-based IDs. Depth is in metres. The 75 actions at 5 mm have `id % 6 >= 3`. Only those actions enter the K, corrected H and covariance crossover experiments.
- In a 1200-by-1200 matrix, block `j` belongs to `np.flatnonzero(np.arange(150) % 6 >= 3)[j]`. Channels `16*j` to `16*j + 15` are consecutive. Subset both axes in the order the actions were taken. Use each ID at most once.

## Arrays and interpretation

**Matched model.** The full displacement operator `G` changes row count with visibility. `ideal.npz` stores the 150 upper triangles of `G.T @ G` in `np.triu_indices(216)` order. The matrices were reconstructed with the original FEM and camera code. Use `ideal_information(action)` to restore one matrix `A`. For whitened observation `y` the model needs the sufficient statistic `G.T @ y`. Conditional on a candidate `x` it has mean `A @ x` and covariance `A`. The archive also supplies the original 12-direction planning rule via `planning`. The matched model cannot take a 16-channel Newton reading directly.

**Newton models.** The direct, bias and gravity files use the following common keys.

| Key | Shape | Meaning |
| --- | --- | --- |
| `H` | 150 × 16 × 216 | Sensitivity to log stiffness. The slope correction is already included where applicable. |
| `mu` | 150 × 16 | Intercept. The mean for action `a` is `mu[a] + H[a] @ x`. |
| `F` | 150 × 16 × 18 | Loadings of a shared object effect. Zero for direct. |
| `D` | 16 × 16 | Independent residual covariance of one press. |
| `R` | 150 × 16 × 16 | Sensor covariance for all nominally visible channels of each action. |
| `planning` | 150 × 12 × 216 | Reduced projections for choosing actions. The likelihood uses all 16 channels. |

The early recordings could lose visible tracks. For such data, recompute the sensor covariance on the observed rows, as described below. The portable loader assumes all nominal channels are visible. Reproducing individual early sampling trajectories would also require their original per-frame visibility and random streams.

**Shared effects and bias.** `bias_components.npz` and `gravity_components.npz` preserve the corresponding `shared`, `independent`, `material_modes` and `latent_cov` arrays from the covariance fits, plus `beta`, `cov_beta`, `extra`, `shift`, `slope`, `prior_mean` and `prior_sd` from the global correction. The final mean adds `shift` to the original intercept and `slope[:, :, None] / 216` to the original design. Concatenate `shared` and `extra` along the final dimension for `F`. In the zero-gravity study, the intermediate shared-error control used the direct mean, `shared` and `independent` before bias correction.

**Cross-contact K.** Stack the selected `F` blocks vertically. Let `D_all` and `R_all` be block diagonal. The original covariance is `F @ F.T + D_all + R_all`. The K model replaces `D_all` by `(1 - weight) * D_all + weight * K`, with the selected rows and columns of `K`. Each diagonal block of `K` equals `D`. `k.npz` stores `K`, the frozen scalar `weight = 0.5` and 75 counts of supporting observations, 40,286 in total.

**Corrected sensitivity.** `delta_h.npz` contains the **complete** revised `H`. To inspect the change, subtract the gravity `H`. Every correction row sums to zero up to numerical precision, preserving the response to a uniform change of stiffness. `control` is the archived gravity planner. `planning` is its revised counterpart. Both planners use the corresponding design before adding the global stiffness slope.

**Covariance crossover.** `hcov.npz` holds two complete joint matrices `O` and `N`, including camera noise. The fit uses residuals from the previous mean for `O` and out-of-fold residuals from the revised mean for `N`. For example, `on` uses the previous mean and covariance `N`. The original December 15 covariance remains available through `k.npz`. The replay compares estimates on existing paths and does not establish which path a refitted model would choose.

## Camera and prior

The shared camera basis and prior arrays are stored once, in `gravity.npz`.

- `points` gives 720 nominal surface points in metres. For each `index_a`, integer division by 720 selects a camera, and the remainder selects a point. `basis_a` maps 16 features to alternating horizontal and vertical pixel displacements on those rows.
- The held-frame pixel noise has standard deviation 0.35 pixels. For each coordinate, its covariance is `0.35² (0.8 I + 0.2 B)`. Within a camera `B[i,j] = exp(-distance² / (2 × 0.01²))` for distances in metres. Between cameras `B[i,j] = 0`. Duplicate the coordinate covariance for the two interleaved components. Restrict the basis and covariance to the visible coordinates, then apply the least-squares inverse of the restricted basis to both sides of the covariance. This yields `R`. The original early pipeline required at least 85% of the nominal tracks.
- `root` is the transposed Cholesky factor for the sparse field. `precision`, `logdet` and `jp` describe three smooth Gaussian background components. `hp[0] = 0.3` is the prior mass of the null structural component. `prior.json` fixes the correlation length, activation cutoff and log contrast range using historical calibration. `eye` and `lut` support the planner's whitening and approximate information gain.

## Detection and integrity

`thresholds.json` is indexed by calibration group (`ideal`, `direct`, `bias` or `gravity`), policy (`target_ig`, `field_ig` or `random`) and press count (`"6"`, `"12"`, `"18"` or `"24"`). Each entry includes the calibration size and false alarm count. Flag a cell when its probability is **strictly greater** than `threshold`. Flag an object when at least one cell is flagged. In the December 14–15 tests, own and partner paths use the gravity `target_ig` cutoff, and random paths use the gravity `random` cutoff. At 12 presses these are 0.59727 and 0.39980 respectively. AP uses the full ranking without a cutoff.

[The manifest](manifest.json) records each distributed file's byte count, SHA-256 digest, arrays and source identifiers. The source identifiers refer to the original research archive. They provide provenance and can be absent at runtime. Raw training examples, individual random streams and simulator state are excluded. The example object is a separate held-out evaluation case.

Verify the files from the repository root.

```python
from pathlib import Path
import hashlib
import json

folder = Path("weights")
manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
for name, entry in manifest["files"].items():
    data = (folder / name).read_bytes()
    assert len(data) == entry["bytes"]
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
```
