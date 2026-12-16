# When does active contact improve localisation?

**12–15 December 2026 · Paired simulation experiments**

On 768 previously unseen Newton objects, the updated model ranked stiff cells more accurately on its own path than on a partner's path or a random 5 mm path. **The largest gain came from how the model interpreted the observations.** Applying the new inference model to the old active paths added 0.1187 spatial AP. Changing the paths as well added 0.0013, with a 95% interval of [−0.0154, +0.0177]. A more confident estimate of stiffness inside an inclusion could still be less accurate.

[Blind benchmark](#7-blind-test-of-inference-and-planning) · [Single-contact interventions](#8-what-happens-after-one-different-contact) · [71 estimates and source fields](../results/active_feedback/estimates.csv) · [Model equations](versions.md) · [Run the paired design](newton-paired.md)

## Reading the comparisons

The simulator applies a sequence of probe motions to a 60 mm gel cube. In the gravity studies each press starts from a fresh equilibrium with a fully bonded base and no ground plane. Two simulated cameras supply displacement measurements. The estimator keeps the posterior across presses and represents log stiffness on 216 cells. Information gain (IG) scores how much the next contact should reduce uncertainty about which cells are stiff.

- **Presence** uses object-level ROC AUC. An object's score is the largest posterior inclusion probability among its cells.
- **Localisation** uses spatial average precision (AP). Within each positive object, rank all cells by inclusion probability and process tied scores together. Average AP over all positives, including missed detections. A difference of 0.01 is one AP percentage point.
- **Extent** uses intersection over union (IoU) at a fixed threshold. A missed inclusion scores zero. **Stiffness** uses error in log Young's modulus. A good ranking alone cannot establish either accurate extent or stiffness.
- **Feedback gain G** is AP on an object's own adaptive path minus AP on a randomly paired object's path. Swap only the actions. Recompute each posterior from the prior using the receiving object's own readings. The action distribution at each step is identical across the full sample. Each arm can have a different distribution on the positive subset.
- **Own minus random** also captures general preferences for useful faces and positions. The fixed 5 mm random control samples without replacement from 75 actions. It removes indentation depth as an explanation.

Unless stated otherwise, results refer to press 12. Brackets give paired 95% bootstrap intervals from 10,000 draws. The early control studies resampled objects within class. Path exchanges resampled complete pairs and recomputed the positive denominator. The physical triplets used whole backgrounds. Intervals for secondary analyses are descriptive. Each study has its own comparison, and repeated use of an archive does not add independent objects.

## 1. Detection and localisation can disagree

An [exploratory reanalysis](../results/active_feedback/archive_ranking.json) used three separate cohorts of 48 positive and 48 negative objects each. Differences below are inclusion IG minus random. The [version guide](versions.md) gives the corresponding IoU results.

| Observation setting | Object AUC difference | Spatial AP difference |
| --- | ---: | ---: |
| Matched quasi-static FEM | +0.024 [−0.033, +0.087] | +0.090 [+0.027, +0.152] |
| Newton without gravity | +0.162 [+0.077, +0.253] | −0.020 [−0.083, +0.040] |
| Newton with gravity | +0.112 [+0.024, +0.200] | +0.056 [−0.006, +0.123] |

Both Newton comparisons supported improved object ranking. Neither established a spatial AP advantage. The different cohorts, forward models and calibrations prevent a causal comparison of the gravity settings.

## 2. How much did pressing deeper explain?

The [first feedback study](../results/active_feedback/feedback.json) compared adaptive IG, replay of an independent historical IG path and uniform random actions on 220 positive and 220 negative objects. The random menu included both 3 and 5 mm actions. The two IG arms always selected 5 mm. The primary test compared adaptive with historical paths. Its AUC difference was **+0.0156 [−0.0199, +0.0500]**. The test failed, leaving the planned secondary comparison descriptive.

After seeing that result, the [depth control](../results/active_feedback/depth_control.json) added a 5 mm version of each random sequence. It preserved the original order, site and direction except when collapsing two depths would repeat a pose. The second occurrence then received an unused random pose. At press 6, all poses matched exactly on 394 of 440 objects.

| AUC difference at press 6 | Estimate [95% CI] |
| --- | ---: |
| Adaptive IG minus mixed-depth random | +0.0736 [+0.0285, +0.1203] |
| Random 5 mm minus mixed-depth random | +0.0367 [+0.0014, +0.0726] |
| Historical IG minus random 5 mm | +0.0250 [−0.0152, +0.0657] |
| Adaptive IG minus random 5 mm | +0.0370 [−0.0015, +0.0766] |

Depth recovered about half the early AUC contrast by point estimate. The paired intervals could not establish that fraction. By press 12 adaptive IG minus random 5 mm was +0.0107 [−0.0230, +0.0462] in AUC and −0.0137 [−0.0393, +0.0115] in spatial AP. Borrowing the mixed-random threshold for random 5 mm produced 18.2% false positives. Adaptive IG at its own threshold produced 10.0%.

The [local stiffness control](../results/active_feedback/local_signal.json) compared historical IG with random 5 mm. Inclusion RMSE improved by 0.0431 log E. After subtracting each object's mean background error at scoring time, the difference was −0.0032 [−0.0306, +0.0244]. Subtracting the corresponding effect at the same cell locations on negative objects left −0.0014 [−0.0300, +0.0273]. Neither comparison established a local effect. The proposed fixed-layout follow-up stopped there.

![AUC and stiffness error with fixed and mixed indentation depths](../results/active_feedback/depth_control.png)

## 3. Does a mismatch between simulation and inference weaken feedback?

A new set of 1,024 objects formed 512 exchange pairs, including 689 positive objects. In the [matched study](../results/active_feedback/matched_feedback.json), the fitted gravity likelihood generated every reading and supplied the inference model. This is a different matched world from the earlier FEM study. Planning still used its 12-dimensional approximation, while inference used all 16 measurements. The original 150-action menu was available. All selected actions were 5 mm. Own paths exceeded swapped paths by +0.0364 AP and random 5 mm paths by +0.0597 [+0.0434, +0.0762]. [Matched comparison figure](../results/active_feedback/matched_feedback.png)

The [residual transfer experiment](../results/active_feedback/residual_feedback.json) kept these objects and pairings. It mixed the model's own residual with an archived Newton residual at each amplitude λ, with weights √(1−λ²) and λ. The 440 historical donors supplied a shared object component and action-specific innovations. Camera noise was added once. Each level generated its own adaptive and exchanged paths.

| Residual amplitude λ | 0 | 0.25 | 0.50 | 0.75 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Feedback gain G in AP | +0.0364 | +0.0405 | +0.0429 | +0.0231 | +0.0418 |

The endpoint change was +0.0054 [−0.0122, +0.0236]. All five simultaneous intervals stayed positive. A separate check on 4,887 observations from 96 objects showed why this provided limited evidence about real mismatch. Full transfer reproduced only **56.2% of direct Newton whitened residual energy**. There was no identifiable failure threshold on this scale. [Transfer curve and simultaneous bands](../results/active_feedback/residual_feedback.png)

The [direct comparison](../results/active_feedback/direct_feedback.json) then obtained the same objects' own Newton measurements. It kept the pair assignment and exchange rule, allowing each world to choose its paths. The main test concerned the change in feedback gain.

| World | Own AP | Swapped AP | Feedback gain [95% CI] |
| --- | ---: | ---: | ---: |
| Matched observations | 0.4305 | 0.3940 | +0.0364 [+0.0218, +0.0513] |
| Direct Newton observations | 0.2970 | 0.2883 | +0.0086 [−0.0046, +0.0223] |

**Direct Newton reduced G by 0.0278 AP** (Newton minus matched, −0.0278 [−0.0479, −0.0077]). This supports attenuation under this model. The Newton interval leaves the sign of its remaining gain uncertain.

![Direct and matched observations on the same 512 pairs](../results/active_feedback/direct_feedback.png)

## 4. Which errors disrupted localisation?

These interventions reused the 512 pairs. Each comparison kept paths fixed and modified selected components of the readings offline. Some interventions required the true material field, known masks or future actions. Their role is to diagnose mechanisms. Deploying a correction on an unknown object requires separate evidence.

| Intervention | Change in G at press 12, AP [95% CI] | Interpretation |
| --- | ---: | --- |
| [Conditional replacement](../results/active_feedback/direction.json) along the two dominant local stiffness directions per press | +0.0190 [+0.0108, +0.0269] | Both paths improved. The own path improved more. |
| [Subtract the bias](../results/active_feedback/bias_sign.json) predicted from historical materials | +0.0058 [−0.0015, +0.0130] | Both AP scores improved. The difference in gains remained uncertain. |
| Independent versus common residual sign flips, adjusted for the matched control | +0.0022 [−0.0041, +0.0085] | The experiment could not isolate the effect of cross-contact correlation. |
| [Interaction with path origin](../results/active_feedback/path_sign.json), sign effect on Newton paths minus effect on matched paths | −0.0012 [−0.0160, +0.0138] | Reversing residuals helped on both sets of paths. |
| [Reverse the predicted inclusion direction](../results/active_feedback/signal_axis.json) after bias removal | +0.0045 [−0.0012, +0.0101] | Signal cancellation alone could not explain the full effect. |
| Reverse its entire orthogonal complement | +0.0202 [+0.0117, +0.0285] | Several directions may matter together. |
| [Reverse the leading location direction](../results/active_feedback/signal_split.json) versus eight matched random directions | +0.00285 [−0.00070, +0.00656] | The primary test did not establish specificity to this direction. |

For the first intervention, the model removed the uniform stiffness direction before taking the first two singular directions. Replacement drew from the model conditional on the other residual components. The interval includes uncertainty from replacement draws. The common-hardware baseline was +0.0087 AP, within 0.0001 of the earlier mixed-hardware estimate after rounding. [Replacement figure](../results/active_feedback/direction.png) · [Bias and correlation](../results/active_feedback/bias_sign.png) · [Path origin](../results/active_feedback/path_sign.png)

The [projection analysis](../results/active_feedback/signal_axis_geometry.json) measured the residual along the predicted inclusion response. It opposed that response on 74.75% of positives. The mean projection coefficient was −0.3068 [−0.3712, −0.2381]. After subtracting a historical bias using known materials, the coefficient became −0.0489 [−0.1012, +0.0088]. These data lacked a physical no-inclusion twin, so background prediction error could contribute. A [material-order audit](../results/active_feedback/signal_axis_audit.json) corrected the indexing of three auxiliary field errors. The published summary uses the verified values. AP and the primary tests were unchanged.

Splitting the orthogonal remainder separated amplitude differences between presses from other response directions. Reflecting each part separately changed G by +0.0110 [+0.0037, +0.0182] and +0.0084 [+0.0022, +0.0148]. The two effects could not be reliably ordered. The location test used one-cell translations of the predicted inclusion, with random controls matched for rank and perturbation energy. [Signal projections](../results/active_feedback/signal_axis.png) · [Direction controls](../results/active_feedback/signal_split.png)

## 5. Can an estimator use the error structure without access to truth?

**Cross-contact residual covariance.** The [K calibration](../results/active_feedback/k_fit.json) used 1,240 historical objects for initial fitting and 224 to choose the mixing weight. The final fit used all 1,464. It retained the original covariance for every single press, changed the off-diagonal blocks between presses and required no material labels at inference. The [blind test](../results/active_feedback/blind_feedback.json) used 512 new objects in 256 pairs, including 365 positives. From this study onward, planners selected from 75 fixed 5 mm actions unless the replay archive restricted the available choices.

| K study, 12 presses | Spatial AP difference [95% CI] |
| --- | ---: |
| Original own minus swapped | +0.0126 [−0.0046, +0.0297] |
| K own minus swapped | +0.0179 [+0.0009, +0.0353] |
| Change in G | +0.0053 [−0.0154, +0.0257] |
| K own minus random 5 mm | +0.0301 [+0.0104, +0.0504] |

The primary test required positive lower bounds for both K's own feedback gain and the change in gain. Only the first passed. K detected 44.7% of positives at the frozen threshold and achieved IoU 0.097. [K comparison](../results/active_feedback/blind_feedback.png)

**Conditional IG.** A [separate study](../results/active_feedback/conditional_ig.json) used 1,024 new objects, 709 positive. All arms updated the same conditional posterior. The original S0 planner used 12 projected channels. S1 scored 16 channels with single-action covariance. S2 used 16 channels and conditioned each candidate's predicted response and error on the preceding contacts.

The S2 minus S1 change in G was +0.0102 [−0.0048, +0.0248]. Own-path AP changed by +0.0077 [−0.0027, +0.0180]. Neither interval cleared zero. The team retained S0. S0 and S2 beat random by point estimates of 0.0169 and 0.0129 AP, respectively. Their direct comparison remained uncertain. The common maximum settling time was extended from 4 to 8 seconds after one timeout and before scoring. Convergence requirements remained unchanged and all objects were retained. [Planning comparison](../results/active_feedback/conditional_ig.png)

## 6. Why change the mean response?

The [physical triplet study](../results/active_feedback/twin_axis.json) generated three materials for each of 24 backgrounds. One had no inclusion. The others had the same shape and relative stiffness increment at two locations. All three received the same 12 actions, giving 864 Newton presses. The position comparison used the difference between the two inclusion readings on commonly visible pixels, whitened by the camera covariance.

| Representation | Fraction of full-pixel squared separation retained [95% CI] |
| --- | ---: |
| Projection onto the 16-mode basis | 94.90% [94.12%, 95.62%] |
| Ordinary least squares sensor readout | 91.42% [90.71%, 92.09%] |
| Correctly oriented part along the original sensitivity matrix H | 23.13% [15.47%, 31.33%] |

These fractions share a denominator and cannot be added. The last one assigns zero to a reversed direction. The test treated the two recorded responses as fixed. It favoured keeping the basis and improving H. It cannot measure detection on unknown objects or quantify solver variability. [Triplet results](../results/active_feedback/twin_axis.png)

The [H fit](../results/active_feedback/h_fit.json) used 57,423 unique contacts from 1,976 historical objects. After removing the intercept and uniform-stiffness effect, the team fitted an action-specific ridge correction constrained to vanish for uniform changes. The training split used 1,752 objects. An independent internal group of 224 selected the penalty 0.03. The mean whitened squared error on that group fell from 0.9164 to 0.3834. The triplets were excluded from fitting and evaluation.

An [offline replay](../results/active_feedback/h_replay.json) revisited the 1,024 conditional IG objects. It kept the original 5 mm paths, readings and error covariance. On the original S0 path, AP increased from 0.3138 to 0.4363, a paired **+0.1224 [+0.1081, +0.1373]**. Fixed-cell coverage ranged from 91.23% to 92.79% over all three path types at presses 6 and 12. Both development criteria passed. This test reused known paths. [Replay figure](../results/active_feedback/h_replay.png)

## 7. Blind test of inference and planning

The [training check](../results/active_feedback/h_training.json) confirmed that the refit reproduced the replay matrix. A [new cohort](../results/blind_test.json) contained 768 objects in 384 pairs, with 530 positives and 238 negatives. The team crossed two inference models and two planning models. Every readout belonged to the receiving object. The random paths were shared.

| Comparison at press 12 | Spatial AP difference [95% CI] |
| --- | ---: |
| Updated system minus original system on their own paths | +0.1200 [+0.1003, +0.1399] |
| Change in G | +0.0449 [+0.0241, +0.0656] |
| Updated own minus swapped | +0.0439 [+0.0291, +0.0589] |
| Updated own minus random 5 mm | +0.0734 [+0.0562, +0.0908] |
| Change inference on original paths | +0.1187 [+0.1036, +0.1341] |
| Change paths with updated inference fixed | +0.0013 [−0.0154, +0.0177] |

All four primary comparisons in the first four rows passed. The last two decompose the first contrast. Own AP was 0.3165 for the previous system, 0.4352 for new inference using the original path, and 0.4364 for the updated system. The sequences actually changed. No old and new sequences were identical. They shared an average of 2.40 actions out of 12. The [paired experiment guide](newton-paired.md) gives the arm definitions and reproduction commands.

![Blind Newton study separating inference changes from action selection](../results/active_feedback/h_loop.png)

**What remains unresolved.** Fixed-cell coverage across the updated own, swapped and random paths was 89.94–91.59% across all 12 presses. Thresholded detection on the updated own path was 313/530 with 9/238 false positives and IoU 0.1870. At press 12 coverage restricted to true inclusion cells was about 35.4%. That selection changes the reference distribution. Marginal coverage alone cannot certify inclusion stiffness. Only 12 positives had no cells on the outermost layer, limiting conclusions about buried inclusions.

The [path diagnosis](../results/active_feedback/h_path_diagnosis.json) also found a trade-off. Under updated inference, the new path reduced inclusion log-stiffness variance by 0.0444 [0.0320, 0.0575] relative to the original path. Yet inclusion RMSE **increased** by 0.0346 [0.0137, 0.0557]. The dominant change was a stronger downward bias in mean inclusion stiffness. Compared with random 5 mm pressing, the updated path still had lower RMSE. These comparisons answer different questions. [Diagnostic figure](../results/active_feedback/h_path_diagnosis.png)

## 8. What happens after one different contact?

The following experiments reuse the same 768 objects. They vary one choice after a common random history. Both branches use updated inference. At press 1, all 75 candidates are available for scoring. At later forks, comparisons of the old and new IG choices use available unused actions from the partner's two active sequences. This restriction avoids selecting candidates from the receiving object's own future adaptive choices. It limits generalisation to the full action menu.

**Immediate effect.** At forks 1, 6 and 12, the pooled new-minus-old contrast was +0.0074 [+0.0012, +0.0137] AP. The two scorers saw the same posterior. This is a one-step comparison. It cannot be multiplied by 12 to forecast an adaptive sequence.

**Retention with a common random continuation.** The [retention experiment](../results/active_feedback/contact_retention.json) used forks 1 and 6, where subsequent observations remained. The study gave both branches the same later actions and readings. Conflicting actions were replaced at the same slots in all arms to prevent repeats. A sensitivity analysis protected the original random suffix and restricted the fork action instead.

| Updated minus original choice | Mean AP difference [95% CI] |
| --- | ---: |
| Immediately after the fork | +0.00773 [+0.00018, +0.01547] |
| At press 12 | +0.00761 [+0.00230, +0.01303] |
| Final minus immediate | −0.00012 [−0.00803, +0.00779] |
| At press 12, original suffix protected | +0.00747 [+0.00210, +0.01319] |

The pooled advantage survived at the endpoint. Relative to a random choice at the fork, the first-press advantage declined from 0.0225 to 0.0075 AP. The press-6 advantage changed from 0.0215 to 0.0218. The histories and remaining budgets differed, so these exploratory results cannot establish an optimal time to intervene. [Retention figure](../results/active_feedback/contact_retention.png)

**Can an initially worse branch recover?** The [continuation experiment](../results/active_feedback/feedback_catchup.json) compared adaptive with random continuation on a common restricted menu. Each menu started with the union of the receiving object's random path and both active paths of its partner, then removed shared history and fork actions. Adaptive continuation improved AP for the original and updated forks by 0.03156 and 0.03167, respectively. The original fork's extra gain was **−0.00011 [−0.00834, +0.00813]**. The primary test did not establish systematic gap closure. [Continuation figure](../results/active_feedback/feedback_catchup.png)

After identifying the initially trailing branch from ground truth, IG improved its chance of catching up or overtaking by 8.85 percentage points [3.29, 14.43] after a press-6 fork. At press 1 the corresponding difference was −2.38 [−8.85, +4.20] points. The exploratory analysis excludes initial ties. A deployed controller cannot observe which branch trails. [Stratified comparison](../results/active_feedback/feedback_catchup_lagging.png)

## 9. Can posterior entropy identify when feedback is needed?

The [timing study](../results/active_feedback/feedback_timing.json) split the 384 pairs into 96 for calibration and 288 for evaluation. On the 576 evaluation objects, two branches at four fork times (1, 3, 6, 9) gave 4,608 decision opportunities. Each comparison used three further presses. Each fork began from its own common random prefix.

The controller had access to its own mean cell entropy. The proposed trigger used the calibration 75th percentile at each time. It selected 1,013/4,608 opportunities. Brier loss is the mean squared error of cell membership probabilities over all 216 cells, including on negative objects.

- Given the identity of the initially trailing branch, IG raised the three-press catch-up probability from 25.43% to 36.28%, a paired increase of 10.85 percentage points [7.41, 14.20] across fork times.
- Entropy identified elevated current Brier loss with AUC 0.665–0.734. Its association with the **additional** benefit of IG after controlling for fork time remained uncertain. The slope was +0.0000697 [−0.0001401, +0.0002783] Brier improvement per standard deviation.
- At equal IG use within each time, allocating IG by high entropy improved Brier loss by only +0.0000124 [−0.0000698, +0.0000927] relative to uniform allocation. Neither primary interval excluded zero. The project discontinued this trigger and kept IG active at every step.

[Timing figure](../results/active_feedback/feedback_timing.png) · [Conditional sample counts](../results/active_feedback/feedback_timing_counts.csv) · [Count correction record](../results/active_feedback/feedback_timing_counts.json). For secondary press-12 subgroup results the corrected CSV supersedes the original JSON sample counts for `gain_alarm` and `gain_quiet`. The means, intervals and three-press tests were unaffected.

## Scope and verification

This is a retrospective English account of the original experiments. Each linked summary retains its own endpoint and design. Mechanism studies reuse observations and may use truth during offline interventions. They do not constitute independent replications. All observations here are simulated. See the [subsequent covariance test](covariance.md) for another example of a calibration change that reduced localisation performance.

The [estimates table](../results/active_feedback/estimates.csv) identifies the source JSON and field for each contrast. A dot separates nested keys. Slashes inside keys are literal. Estimates default to the 12-press endpoint unless the row specifies another time. Fractions use the 0–1 scale. For earlier readings the figure captions and source files identify the comparison. The release includes the aggregate results and publication figures. It does not contain all historical Newton trajectories.

Run `python results/active_feedback/verify.py` from the repository root. The [verification script](../results/active_feedback/verify.py) checks the [file hashes](../results/active_feedback/sha256.json) with LF line endings for text, then compares every tabulated value and both interval endpoints with the source. This checks transcription. The independent [paired score checks](../results/README.md) cover the main 768-object benchmark.
