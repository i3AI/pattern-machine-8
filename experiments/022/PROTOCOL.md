# 022 · Can a sender stabilize its messages without erasing a real change?

Registered 28 December 2026 before running. In 021 two signed choices learned from one outcome but an older reader often lost access. Decide whether to impose a local convention on the strength of a sender's transformation. A common numerical scale could keep generations of listeners useful while the sender learns a changed cue. Normalizing actual activity could instead erase the physical signal. Evaluate these possibilities prospectively with no retrospective reader selection.

## Lifetimes

Twenty seeds 82200–82219, paired across methods and synthetic pitch (one coordinate) and motion (two). Retain 021's two signed choices, six-bit messages in [−3,3], overlapping windows, six observations per group, six summaries per forecast, one subsequent measured outcome and routed delayed returns. Retain its independent orthogonal cue mixtures, noise (.10 cues, .04 content, .08 outcomes), fixed random hidden address pair at each level, parity split, initial uniform averaging, alignment and simultaneous refits on at most four completed blocks. Latent votes a and b are products of signs 1×2 and 3×4. The two weights are (a+b)/2 and (a−b)/2. Pitch is uniform on ±√3 and motion has radius √2 before amplitude scaling. Only predictions issued before each block update count. Upper history crosses every block. The first five forecasts are excluded from each block score to isolate the new regime. As in 021 exclude the first five origins of the first upper fit and the last five of each lower fit. No second stream enters learning.

Use 32 blocks of 1,024 groups. In blocks 1–12 physical amplitude is 1. In 13–16 it is 1.75, in 17–20 it is .55. At block 21 restore amplitude 1 and exchange hidden signs 3 and 5 before the lower sensor mixes them, leaving the true votes unchanged. This re-encodes one vote and preserves the other. In 29–32 keep this wiring and increase amplitude to 1.75. Give no change flag, amplitude, target for the lower level or sensor map to learners. Positive parity throughout learning. After block 32 move the same learned operations to the other content stream with the changed cue wiring and negative parity at both levels. Use 1,024 new groups scored after five warmups, at amplitudes 1 and 1.75 with the same clean draw and additive noise. No test updates.

Save upper units after blocks 6, 12 and 20. Score all three, unchanged, on the actual evolving lower messages for every later block and on transfer alongside the live pair. They receive their own input window and the same upper cue and have no feedback role. They are generations of the same consumer, not distinct tasks. Use no performance-based exclusions. Include the reference copy taken before performance has necessarily stabilized.

## Policies

Apply one scalar to the lower weighted sum before quantization. At each closed block compute the next scalar on that block's 1,024 observed inputs and cues, with the freshly refitted sender. No current forecast changes. The old output means the raw weighted sum including its existing gain before quantization. All use initial gain 1 and uniform weights with norm c = 1/√6. Use a denominator floor of 1e−8.

- Matched. Set gain to RMS of old outputs divided by RMS of new unscaled outputs on exactly the same examples. Carry only the resulting scalar to the next block. This preserves relative changes in amplitude across blocks.
- Weight. Set gain to c divided by the square root of the mean sum of squared new weights over slots. This is an input-independent scale for isotropic unit variance readings, an explicit prior.
- Activity. Set gain to c divided by RMS of new outputs. Same target under unit variance, without distinguishing causes.
- Free. Unmodified 021. Freeze. Same as Free until block 12 inclusive, then hold the lower operation after its block-12 refit and keep updating the upper unit.
- Baseline predicts zero, the cue-blind population mean for the signed generator. Informed applies the true two choices to noisy observations without quantization. Neither participates in training.

## Checks and decision

Use 1 − squared error / squared error of Baseline, pooling time and coordinates within a seed and phase, then averaging seeds equally. Also report the least squares slope of forecast against the noiseless final response, optimal at one. Score immediate blocks, trajectories and losses as well as settled results. Primary settled windows are 15–16 (loud), 19–20 (quiet), 27–28 (relearned) and 31–32 (loud after change). Score each reader available before a window. For transfer also report RMS error of the change in forecast divided by RMS true change for identical inputs scaled from 1 to 1.75.

Evaluate Matched and Weight separately. Require in each training domain

1. Live savings ≥65% and mean savings for each eligible old generation ≥30% in each settled window and both transfer tests. At least 16 of 20 seeds with positive savings for all three old readers and live on loud transfer.
2. Mean slopes from .75 to 1.25 for live and the block-12 reader in every settled window and both transfer tests. Relative change error below .50 for both on transfer.
3. On average across the first two settled amplitude windows for the block-12 reader, a positive paired lower bound over Activity. For the same reader in the relearned window require a positive lower bound over Freeze. Across every scored block from 7–32 for the block-6 reader require a positive lower bound over Free. Live savings pooled across 7–32 must be no more than five points below Free in mean.

Use a paired percentile bootstrap with 20,000 resamples of whole seeds and RNG 822, two-sided 95% intervals. No multiple-comparison claim. Prefer the cheaper mechanism if both pass. If neither passes, distinguish failed acquisition, raw scale drift and erasure of true amplitude. Keep failures in all headline results. Avoid tuning. Count extra work, messages and state.

Negative control at block 13. Compare a physical jump with a hypothetical upstream sensor multiplying clean content by 1.75 before additive noise, with a world still at unit amplitude. Same cues, noisy inputs, model state and prior history, different desired response. Rescale only the new groups' clean targets in this twin. At the first forecast whose active true group is new, report identical predictions and separate error on both targets. Include only predictions before any outcome-dependent update. A batch learner cannot respond within this block. An observer with earlier access to newly returned outcomes might. Do not infer general sensor attribution from successful preservation of changes.

Audit every seed and setting, generation timing, matched inputs, causal cuts, return computations, conditioning of gain, control definitions, all forecast scores and transfer isolation. Archive states and measurements with deterministic regeneration. Separate later diagnostics from this decision.

## Exploratory diagnosis after scoring

Both proposed methods passed with motion training and failed with pitch training. Inspect whether an early reader ever worked before the changes. Compare its first future scored block to loud transfer. Count readers above 30% in the first block and how many remain above 30% on transfer. Compute the maximum transfer savings obtainable by multiplying its forecast by one nonnegative factor fitted using the very same test outcomes. This is an optimistic bound on scale-only repair, never a model or a qualification. Also measure the absolute cosine of each saved reader's six-weight map with the true upper rule on transfer cues. Evaluate the factor bound and map alignment for all policies and reader generations without changing any verdict.
