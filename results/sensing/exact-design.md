# A finite localization benchmark for acquisition and inference

16 December 2026 · Registered design, public edition

This study will test how faithfully crossed replay identifies the value of acquiring different measurements when a decoder is misspecified. It will use finite sums in double precision, with no Newton calls, no training, and no changes to the palpation model or controller. All settings below precede evaluation.

## Problem and model grid

The latent source is uniform over the 25 points on the Cartesian product of {−2, −1, 0, 1, 2} with itself. The eight detectors, indexed from zero, have coordinates (−2, −2), (0, −2), (2, −2), (2, 0), (2, 2), (0, 2), (−2, 2), (−2, 0). Each detector can be queried once. Exactly three detectors are queried. Answers are conditionally independent Bernoulli draws given the source. The assumed probability of a positive answer for source z and detector x is

    sigmoid(2.5 × k × (1.65 − ||z − (x + (d, 0))||₂)).

The true law has horizontal shift d = 0 and slope multiplier k = 1 throughout. Vary only the assumed model, using every combination of d in {0, 0.5, 1, 1.5, 2} grid units and k in {0.5, 1, 1.5, 2}. Also evaluate a matched null with eight separately addressable, equally informative detectors all at the origin. This null retains independent noise with identical response functions. Report all 21 settings. The matched ring is the positive control for an optimal adaptive advantage. The null must have none. When comparing policies, objectives within 10⁻¹² of the optimum are tied. Choose the smallest index or the lexicographically first triple.

## Policies, measurements and decoders

Use total squared error of a probability vector against the one-hot true source, the multiclass Brier loss summed over positions. Lower risk is better. Each incoming answer updates the assumed posterior using that detector's likelihood. Controls with true policies can similarly use the true model.

1. A is an adaptive tree planned by backward induction to minimize expected terminal Bayes risk in the assumed world. A second family, I, greedily maximizes single-step Shannon information in the assumed world.
2. B is the independent partner of A. Integrate over the exact distribution of A's schedules induced by the true law and apply each schedule to a new independent source and new readings. Likewise use J for I. Transfer action indices only.
3. S minimizes terminal Bayes risk over all 56 unordered triples in the assumed world. R chooses uniformly among these triples. Order does not affect terminal inference on fixed triples.
4. T and F use the true model to compute, respectively, the optimal adaptive tree and the optimal fixed triple. These give oracle ceilings.
5. Hold each path law and each history fixed when rescoring with both the true posterior m and the assumed posterior q. Evaluate all actions under the true observation law. For each terminal history h integrate the mass of every true source leading to h. Action selection depends only on observed history or independent randomness, so conditional on recorded actions and readings, neither decoder multiplies in an extra selection likelihood.

## Prespecified contrasts and checks

The primary contrast is the **gain over the shared design**, risk(S) − risk(A). Positive is better for A. Compare its sign under q with the true acquisition effect under m for every cell. Report the number of strictly opposing signs in the 19 mismatched cells. Report ties separately with tolerance 10⁻¹⁰. Secondary contrasts are A over B, A over R, A over F, T over F, and the corresponding I comparisons against S, J, R and F. Count cells where A beats B yet loses to S. These are deterministic counts on the specified grid. There are no sampling intervals and no population frequency claim.

For every policy verify that measured risk under q equals Bayes risk under m plus expected squared distance between q and m. For each gain, the difference between the q and m evaluations is the comparator's excess risk minus the focal policy's excess risk. Report any sign reversals. Also cross T and A with both decoders to separate the effects of changing the path generator and changing the decoder under either ordering. The Brier decomposition applies to this finite problem. Spatial AP on Newton has no corresponding oracle identity here.

Verify normalization of all path laws, optimality bounds, the matched and null controls, the two-bit control in the unit tests, and the partner mixture using an independent calculation. Audit true-risk sums and the matched adaptive optimum by direct enumeration independent of the recursion. Require absolute numerical residuals below 10⁻¹⁰ and retain all grid cells. A missing positive control or any failed audit will be disclosed. No grid changes or parameter selection after scoring.
