# What does feedback add to a sequence of presses?

Three studies on 16 December 2026 examined different aspects of the same question. A direct test on simulated gel compared adaptive palpation against a trained schedule. A second study checked whether predicted improvements actually ranked individual choices well. A small exact example isolated the role of an incorrect observation model.

| Question | Finding | Data |
| --- | --- | --- |
| Does reacting to the object help? | Adaptive palpation gained 0.02552 AP over the shared schedule after 12 presses. | [512-object panel](../results/sensing/pairs.csv) |
| Can we predict which of two contacts is better? | Predicted and measured advantages correlated only 0.069. | [2,304 decisions](../results/sensing/decisions.csv) |
| Can a decoder hide the advantage of better measurements? | Yes. In a separate finite problem the sign reversed in 11 of 19 mismatched settings. | [21 exact settings](../results/sensing/exact.csv) |

## Check the results on CPU

Run from the repository root with Python 3.10 or later. NumPy and SciPy suffice for the report checks. The unit tests also use PyTorch. Keep Python assertions enabled. All three controls use saved artifacts or exact calculations and need no GPU.

```sh
python -m pip install -r requirements.txt
python -m research.sensing
python -m unittest discover -s research/checks -t . -p "test_sensing*.py" -v
```

The [verification command](../research/sensing/__main__.py) checks both action schedules, every AP interval at 6 and 12 contacts, 2,484 means, all 147 rows of the forecast analysis and all 21 settings in the finite problem. It leaves the archive unchanged. To produce a new exact table, choose an unused filename.

```sh
python -m research.sensing.exact --enabled --out exact-recomputed.csv
```

## 1. Feedback versus a trained 12-press schedule

**Why this test matters.** Random contacts can be inefficient even when they reach the right depth. A shared schedule tests whether useful sites could be selected before seeing the object.

![Localization AP over 12 contacts and paired differences across four policies](../results/sensing/static.png)

**Design.** The frozen ΔH model, error kernel K and depth were shared across all arms. Each arm used 12 distinct 5 mm actions from a bank of 75. Newton reset and gravity-settled each fully bonded gel before each press. A given object and action shared the same physical measurement and sensor noise across all four policies.

- **A** chose the next site using the recipient's observations and expected information gain (IG).
- **S** always used the winning shared schedule.
- **B** borrowed the other member's A path. The recipient supplied its own observations.
- **R** sampled uniformly without replacement.

Two candidate schedules were trained under the observation model using 96 prior draws. One greedily maximized mean IG over all 96. The other maximized spatial average precision (AP) on 68 positive objects, then tried replacing each contact in reverse order. A disjoint Newton development set of 96 objects selected the first candidate, with AP 0.42803 versus 0.41754 on 70 positives. We fixed that choice before drawing the test cohort. Its zero-based action IDs were `135 47 22 10 117 16 89 111 59 137 28 81`. See the [candidate and selection record](../results/sensing/selection.json).

**Result.** The evaluation covered 512 fresh objects in 256 pairs, 15,440 unique Newton contacts and 24,576 posterior updates. Spatial AP ranks the 216 cells within each object with inclusions, with ties scored together. We averaged over 356 positive objects, including missed detections. Negative objects have blank AP. Each 95% interval comes from 10,000 resamples of intact object pairs, preserving all arms and steps and recalculating the eligible denominator each time.

| Policy | AP at press 12 | A minus policy, paired 95% interval |
| --- | ---: | ---: |
| A, adaptive | 0.4366 | — |
| S, trained schedule | 0.4111 | +0.02552 [0.01088, 0.03982] |
| B, partner schedule | 0.4039 | +0.03276 [0.01660, 0.04940] |
| R, random | 0.3732 | +0.06342 [0.04268, 0.08457] |

A beat both S and B under the prespecified criteria. S already gained 0.03789 AP over R. A stronger fixed design could narrow the remaining gap. The active arm's nominal 90% log stiffness intervals covered 90.77% of cells overall but only 33.94% of true inclusion cells on average. Reliable localization and stiffness calibration therefore remain separate questions. Only 9 of 356 positive masks were entirely inside the central 4 × 4 × 4 cells. This cohort offers limited evidence for fully buried inclusions.

**Use the schedule on a fresh object.** Follow the [Newton setup](newton-install.md) first. These commands use the same material and per-action noise across two paths. They illustrate the comparison on one new object. The 512-object result uses a separate test panel.

```sh
python -m newton_lab --material multiple --seed 7 --policy ig --presses 12 --out runs/active-example
python -m newton_lab --material multiple --seed 7 --actions 135 47 22 10 117 16 89 111 59 137 28 81 --out runs/shared-example
```

[Action routing](../research/sensing/route.py) and [scoring](../research/sensing/metrics.py) implement the four-arm design. The [trajectory table](../results/sensing/trajectory.csv), [paired effects](../results/sensing/comparisons.csv) and [action overlaps](../results/sensing/overlap.csv) cover the development choice's consequences. The [numeric archive](../results/sensing/vectors.npz) stores paired order, positive status, arm paths and per-object scores. Keys such as `A_12_ap` and `A_S_12_ap` refer to positive objects in paired order. The full training search logs and complete raw four-arm recordings are outside this release.

## 2. Does a predicted improvement transfer to individual decisions?

![Forecasted and realized localization gains and binned reliability](../results/sensing/archive.png)

This retrospective analysis used the [earlier 768-object experiment](newton-paired.md). At contacts 1, 6 and 12 the old projection O and updated projection N nominated 5 mm contacts on the same random history. The first choice used all 75 candidates. Later decisions used restricted menus averaging 20.2 and 18.4 actions. Both branches used the same updated decoder. Separate pairs of 64 simulated futures estimated each action's AP gain. These forecasts were computed independently of the IG criterion used to choose the actions.

The [decision ledger](../results/sensing/decisions.csv) contains forecasts, IDs, measured AP and voxel Brier losses under Newton and model-generated observations. For each decision, X is predicted AP gain for N minus O, and Y is the measured AP difference. The [analysis](../research/sensing/forecast.py) pools the 1,590 decisions on 530 positive objects for AP and uses all 2,304 for Brier scores. Uncertainty resamples 384 intact partner pairs 10,000 times.

| Statistic | Newton result |
| --- | ---: |
| Mean predicted advantage, X | +0.00786 |
| Mean measured advantage, Y | +0.00742 |
| Correlation of X and Y | 0.069 [0.010, 0.132] |
| Sign agreement, half credit for ties | 51.7% [49.5%, 53.9%] |
| Mean sign(X) × Y | +0.00559 [0.000059, 0.01131] |

Both forecasts overestimated absolute gains by about 0.013 AP. The errors largely canceled when subtracting. Following the forecast beat reversing it by a small average margin, while the ordering was uncertain on individual histories. The two forecast panels themselves agreed in sign only 60.0% of the time. The [full estimates](../results/sensing/forecast_results.csv) separate contacts, forecast bins, identical choices and the matched observation control.

## 3. Can better measurements produce worse localization?

![Adaptive and greedy IG gains under true and assumed observation models](../results/sensing/exact.png)

This is a finite localization problem with exactly computable probabilities. One source is uniformly distributed over a 5 × 5 grid. A policy queries three different binary detectors among eight. We vary a horizontal shift and slope mismatch in the assumed sensor law. We compare a terminal-loss-minimizing adaptive tree with the best shared triple under the same assumed law. The [registered design](../results/sensing/exact-design.md) gives the full sensor equation, tie rule and controls.

For each policy the [exact evaluator](../research/sensing/exact.py) holds its acquisition process fixed and integrates all outcomes under the true law. The true posterior m minimizes expected Brier loss, the summed squared error over the 25 possible source positions. The assumed posterior q incurs excess loss equal to the expected squared distance between q and m. A positive gain means lower loss for adaptive A than fixed S.

    Gain(q) = Gain(m) + Excess(S) − Excess(A)

At a one-cell shift with the correct slope, A gained 0.008108 under m. Its excess loss exceeded S's by 0.033432. Scored under q, A therefore lost 0.025324. The sign reversed for 11 of 19 mismatches with the adaptive tree and 9 with greedy IG. The matched ring and the co-located detector control are also included. Direct enumeration of 508,032 trees and 56 fixed triples independently checks the optima.

These counts summarize a finite grid. They do not estimate the frequency of reversals in Newton. The Brier identity does not directly apply to spatial AP.
