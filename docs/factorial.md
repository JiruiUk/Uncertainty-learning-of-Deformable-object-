# Volume and stiffness contrast in the displacement response

**In progress on 20 December 2026.** The design and analysis were fixed before acquisition. This release includes the planned inputs and analysis code only. The experiment tests a question raised by the [held-out volume comparison](volume.md).

## Interventions

For each of 32 new independent background fields use the same smooth Gaussian mixture, seed 20123001. Randomly interleave 24 deep blocks at 20 mm top clearance and eight surface controls at 0 mm. Balance the four lateral centers (±5 mm on both axes) within each depth. Hold the background, discrete centroid, layer and all action IDs fixed within a block. Use the [factorial disks](spatial.md), a five-cell cross and a nine-cell square, and stiffness ratios 2 and 4 relative to the same local background. Each disk occupies one 10 mm layer. Nominal size includes the way the disk expands on this grid. Audit mesh volumes and centroids. At depth, lateral clearance can be 10 mm. No inference about 20 mm clearance from every face.

Each block has two independent hard-reset replays of four corners in randomized storage order. Canonical order within each repeat is (5,2), (9,2), (5,4), (9,4) in cm³ and multiplier units. The mixed diagonal 5 at 4× versus 9 at 2× has similar integrated log contrast (10 vs 9 units of log 2) but no assumed equality of mechanical effect. This is not a fixed-mean-log comparison. Use the 12 common nominal 5 mm presses from the previous study, yielding 3,072 presses. Full adhesion with gravity, no ground plane. Hard reset and equilibrate directly with the probe hovering before every press. The prior 8 s maximum and all convergence, hover and integrity checks apply. On failure pause and report any missing data. Never replace a specimen based on outcomes. Preserve verified records across interruptions.

The study uses replicated factorial effects, cross-repeat products, a weakest-direction check, interaction and a 50% conditional-energy criterion. The camera metric accounts for sensor noise. Repeat variation is estimated separately.

## Geometry

Use the common visibility intersection of all eight recordings per block and action. Whiten dense displacements under the fixed 0.35 px camera model, 20% within-view spatial component of length 10 mm, independent axes and presses. On exactly these rows apply the original least-squares readout and whiten it with its propagated covariance. Verify nesting and use the dense minus projected Gram for the discarded subspace. No new camera draws. No force, probe or visibility inputs to the analysis.

For each repeat form columns V = average large minus small across both contrasts, C = average high minus low across both volumes, and I = large-minus-small at high contrast minus the same at low contrast. In corner order the first two have coefficients (−1,1,−1,1)/2 and (−1,−1,1,1)/2. I has coefficients (1,−1,−1,1). The diagonal is C−V. Use **one design step per parameter** (4 cm³, log 2), so weakest eigenvalues depend on these chosen units. These are finite differences. Also inspect the directions conditional on each corner using V ± I/2 and C ± I/2.

At 1, 3, 6, 12 contacts sum independent camera Gram blocks. Estimate signal by symmetrized repeat-1 × repeat-2 inner products. Report raw (mean within-repeat) energy and raw minus cross as the repeat floor. Average the cross Gram across backgrounds separately at each depth before computing nonlinear summaries. For its V,C block with diagonal a,b and off-diagonal c report signed cosine c/√(ab), angle, smaller eigenvalue, volume energy after allowing contrast to vary Q = a − c²/b, its fraction of a, analogous contrast quantity and diagonal energy. The nuisance coefficient c/b is optimized separately in each sensor space. Also split the dense-optimal residual V − (c/b) C using that *same* dense coefficient in both subspaces. Independent reoptimization does not yield an additive decomposition. The pooled projection uses a common coefficient across backgrounds. Show heterogeneity via per-block raw and cross-repeat diagnostics with validity counts, without selecting blocks on signal. Report a descriptive split-repeat sensitivity by estimating the pooled coefficient on one repeat, evaluating its residual on the other, swapping and averaging. This raw holdout check contains repeat noise.

## Decisions

Primary setting is 20 mm top clearance after press 12. Use paired percentile 95% intervals from 10,000 resamples of whole backgrounds stratified by lateral position within depth, seed 20123002. Do not count contacts, corners, repeated solves or pixels as independent. Retain signed cross energies. Report undefined nonlinear quantities for nonpositive denominators, angles outside their real domain or an invalid Gram. Report valid bootstrap counts. Withhold a decision on a ratio or cosine if the corresponding underlying V,C signal diagonals have nonpositive lower limits, the relevant dense Q denominator has a nonpositive lower limit for ratios, or fewer than 95% of bootstrap values are valid. Report invalid replicates, never clip them into the domain.

* Directional confounding is strong if the signed cosine interval lies above 0.90 or below −0.90, ruled out at this threshold if inside [−0.90,0.90], otherwise unresolved. Check both dense and frozen sensors. A weak column alone cannot prove collinearity.
* Primary basis criterion is the ratio Q16/Qdense. Recommend a dedicated volume basis trial if the upper limit is below 0.50 and the discarded subspace's own conditional volume energy has a positive lower bound. If the ratio's lower limit exceeds 0.50, the existing readout retains a majority under this metric. Otherwise the threshold is unresolved. High retention by itself cannot establish adequate absolute resolution.
* Report all prefixes, the surface control, per-corner directions and interaction descriptively. For the interaction cross energy include a one-sided 10,000-draw whole-block sign-flip reference under sign symmetry (seed 20123003). Repeat correlation or a systematic Newton bias can survive the correction. No extrapolation to other contrast ranges, arbitrary shapes, posterior calibration, optimal policies or real cameras.

## Check the design or collect independent data

The [design files](../results/factorial/) contain the 32 simulated backgrounds, 256 ordered fields including repeats, common action IDs and rest-mesh geometry. They contain no experimental outcomes. The CPU command regenerates the design from the released prior. The other commands require the [Newton environment](newton-install.md).

```sh
python -m research.geometry design
python -m research.geometry.factorial --out runs/factorial --blocks 1
python -m research.geometry.factorial --out runs/factorial --blocks 32
python -m research.geometry.factorial --out runs/factorial --score
```

One background block requires 96 physical contacts. Extending to all 32 blocks reuses completed blocks after checking the saved data and checksums. Use the same runtime throughout. An interrupted block restarts from its first contact. Scoring requires the full 3,072-contact panel. It writes the depth-stratified comparisons, per-block results, interaction checks and a decision file into a new `analysis` folder. These commands create a new experiment with the public backend. They do not resume the original acquisition.
