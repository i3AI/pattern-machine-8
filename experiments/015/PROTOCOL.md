# 015 · Can a unit remember a competing prediction and reuse it on return?

Registered before running on 28 December 2026. Experiment 014 recovered by relearning. Test a different architecture. Keep one plastic route and a bounded set of whole, immutable routes, each containing both sending maps, a reader and its unaided base. Make the retention decision locally from errors on live prospective forecasts. Does this remove the need to relearn after interference? Separate stored competence, the first decision under unannounced change, and subsequent recognition. Count the extra messages and computation.

## Stream

Use 20 new seeds 81500–81519 per world, 32 blocks of 4,096 origins. Start with rule A. Switch to B at a random origin in block 10, return to A at a random origin in block 21, then alternate after independent uniform integer durations of 512–2,048 ticks until the end. No marker in either input. The active rule selects what drives the next joint measurement. Both private streams continue throughout. Draw two distinct hidden delays per sender without replacement from one to four. The rules differ for both senders.

- Products. As in 014 each sensor shows two fair signs. Use the product of both current-to-delayed sign changes under the active delays.
- Sums. Sensors show two independent Gaussian coordinates each. Sum the two delayed clean vectors under the active delays and divide by √2. No products needed. This tests a different relationship, still within the supplied history and feature family.

Mix the result with a slow two-sign nuisance of amplitude 2.5 and 1% flip probability per coordinate. As before provide independent private orthogonal frames and measurement noise SD .06. No access to clean factors or underlying delays. Candidate inputs have the same marginal law before and after switches. Expect the first prediction after an unsignaled switch to be difficult.

## One updating route, at most two retained copies

Start with 014's Latest procedure, random lower maps and persistence. Refit on each completed block using actual contemporaneous messages and errors. As in 014 use the first 3,072 rows to fit the upper projection, last 1,024 for the head, and the whole block for both lower fits and unaided six-tap base. Add the direct normalized quantized error to the four conditioned products of 011 for each lower fit so both additive and joint effects are available. Apply exactly the same learner to both worlds. Live proposals remain unaffected by deployed corrections. Snapshots copy the version that actually predicted the completed block, never the newer refit. Never alter a stored version in place.

Every 32 ticks choose the predictor with the lowest mean squared error in the immediately preceding 32 ticks, among available retained routes, the plastic route and the current unaided baseline. At block starts only retained routes were also scored under the same weights on the previous packet. Use the best retained one if it beat that packet's unaided prediction, otherwise use the baseline. Start the lifetime unaided. No settling, task identity or future window enters a choice.

At each block end evaluate every subset of the currently retained versions plus the plastic proposal within the slot limit, using only their measured errors on this completed block. Simulate the same preceding-packet decision for each subset plus the baseline, excluding the first packet. Select the set with highest saving over the unaided baseline minus .03 per added or removed version. Favor unchanged sets on ties. This tests retention of complementary versions without a task label. Score all versions each tick, including when not selected.

## Comparisons and diagnostics

- Two slots and one slot, each with the same live proposal. Also apply the same selector with zero retained routes.
- Latest alone as in 014 with the expanded teaching target, no selector.
- Fixed A. The last full live version scored in block 9, then frozen, used from block 10 onward. Use the live path before then. This comparison knows the first long exposure.
- Informed. Use the same live forecasts until each rule has had one long exposure. Use the immutable block 9 version when A returns and the block 20 version whenever B recurs after that. Knows switch times and identities, with no privileged parameter fits. Include the unaided forecast.
- Audit the two versions present just before the first return. Score these exact original readers throughout later alternations regardless of eviction. For the A and B diagnostics use the versions with the lowest error separately on the last two complete blocks before the first and second switches, respectively, among the two stored at first return. This retrospective labeling is for evaluation only. Require distinct versions. Count failed or missing versions explicitly. Also record whether an A version saved before competition remains available, the bank turnover and the time to first correct choice.

## Decision

Pool squared errors within each lifetime then compute savings relative to the contemporaneous unaided predictor. Report all origins including acquisition, blocks 8–9, blocks 19–20, all returns starting with the first return, the very first tick per switch, the first 32 and 128 ticks, and ticks 128–511 after switches. Use all return events with a complete 512-tick follow-up for event summaries, separated by active rule. Report counts. Results for the very first tick are descriptive due to small denominators. Bootstrap 20,000 paired lifetime means, RNG 815.

Per domain require positive lower paired 95% bounds against Latest and one slot during returns, at least 80% of positive Informed return savings, and full-lifetime mean savings within three percentage points of Latest or better. Require at least 16/20 lifetimes where distinct original stored readers each save ≥30% on their own returning rule and the deployed two-slot policy saves ≥30% for each rule on ticks 128–511. Require ≥30% mean savings on the first 128 ticks for rapid reuse. Separately require ≥30% mean on the first tick for immediate reuse. Never infer instant recognition from the average. Report behavior when the relationship needs no interaction, paired failures, supplied priors, capacity, compute and communication costs. Audit all seeds, causality, unchanged snapshots and identity-blind selection. No tuning on these seeds.
