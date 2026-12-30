# 122 · Can the same unit keep its local prediction and learn a distant correction?

29 December 2026. Registered after 121. Test the ordered division of prediction in DESIGN. Separate the contribution of preserving local predictions from the contribution of successive hierarchical corrections. Do not tune after observing results.

## Experience

Jobs 3k+s, independent k = 0…11 and n = 8, 32, 128. Use 121's thirteen visits, generator, physical mappings, order, initialization and score exclusions with fresh generator keys default_rng([240000+k,n,key]). All methods see the same observations with uninterrupted learning and no flags. Append Both and Reverse with 32768 origins each, keys 13 and 14 respectively. Use the original A scramble and source and target unit rows P, Q in physical order for both new visits. Let

    D = Q[1] P[0]ᵀ − Q[0] P[1]ᵀ   (outer products)
    H = .5 I + s .6 D

with s = +1 then −1. For each visit draw a standard normal (32768,n) array Z. Take the first row as x(0) and thereafter x(t+1) = H x(t) + L Z(t+1) in column notation, L lower triangular Cholesky of I−HHᵀ. This covariance is positive definite. In each of two orthogonal source-target planes H is a shear with singular norm (sqrt(1+.36)+.6)/2 below one. Nearest physical neighbors can exploit persistence regardless of the remote law. The optimal linear forecast in either visit has expected total saving .25 n + .72 per tick versus silence. An ideal .5 times current observation saves .25 n. On the two Q directions, changing from that persistence predictor to the full law reduces mean error from .75 to .39. Verify these values algebraically before trials. Never provide the law or the hidden directions to the learners. As in 121, update on crossing labels while excluding them from external scores.

## Algorithms

Keep the 120 initialization and aligned frame update, 121 block and gain conventions and local .12 forecast updates with componentwise clipping. Start all forecast weights, histories, products and gains at zero. Update every 32 origins on unscaled proposal error against each actual incoming label. Evaluate g from the discounted proposal dot target divided by proposal energy from earlier blocks only, clipped to [0,1], zero on zero energy. One scalar per site including the top. Preserve the actual previous emitted input and exterior across changes. Freeze maps for 512 ticks and compute the two-window lag estimates on evidence and residuals as in DESIGN. Estimate strength and score proposals before any label-dependent updates. Store measures adequate to audit every term in the identity. Use these comparisons.

1. Cascade is DESIGN at every site.
2. Bottom keeps exactly the issued bottom forecast from Cascade with the upper corrections removed. It is a four-input, four-output local learner. Verify its numerical equivalence to the standalone local computation, including temporal state, gain and learning history.
3. Bridge starts from that same Bottom output. Fit one new four-output final predictor using Cascade’s four actual upper input features and their previous values. The label is the current physical residual after Bottom, projected through the full sequence of Cascade's B maps with no intervening subtraction. Give this predictor the same 121 gain, update clock and learning rate. Synthesize its output with these same B maps, no other corrections, then add to Bottom. It borrows the maps from Cascade as an evaluation control only. Its predictions never affect the maps themselves.
4. Split is 121 Local with its original disjoint forecast ownership, frame learning and full control over its own representations. Extend the old learner to the new visits unchanged. Verify identical Split results on a 121 input prefix.
5. Pair, Full and Zero as in 121.

Also save copies of Cascade with just the top contribution suppressed and with all gains in the current forecast set to one. The copies must not affect future state. Keep the true local inputs, proposals, weights, histories, gains and frames for matched sampled forecasts, per-level ordered gains, orthogonal physical costs on hidden and complementary directions, deletion diagnostics and raw 32-origin records. Use first, 31, 32, middle and last scored origins per visit as in 121.

## Decision

Primary unit is improvement in squared error summed across physical sensors per tick. On Both and Reverse at 32 and 128 require positive Cascade advantage over Bottom, Pair and Split, and positive reduction versus Bottom on the two true targets. Report separately any cost on the complement. Compare the net incremental improvement over Bottom with the available .72 relative to ideal persistence. This is a scale reference, not a ceiling for differences from an imperfect learned baseline. Test the added value of successive corrections by requiring an advantage over Bridge on both mixed visits at both larger sizes. If Bridge suffices, retain the local-first idea only if supported and reject a need for the sequence of intermediate readouts. If only Bottom improves over Split, attribute the apparent advance to its expanded local predictor.

For accumulation require positive savings over silence and over Bottom on A, B and Again at both larger widths, and improvement over Split on Patch and Switch at those sizes. Report gains and losses against Pair and Full, absolute and relative to Zero, early recovery on Reverse, performance on Delay, Intact and Over including both pairs, and each raw visit. Require lower sensory MSE than Split and Pair on both returning raw visits at both larger widths for native generalization. Report order-specific contributions by level and removal costs. No claim of lifelong retention from late recovery.

Use 121 late, early, first and whole windows, lifetime, paired differences and 128 minus 8 changes. Late means last 8192 origins excluding the crossing. Report wins, median, worst and unadjusted 95% percentile intervals on paired means from 20,000 whole-world draws, default_rng(924). Positive lower bound for named gains. Check ordering, timing, chronology, simultaneous generator, identity including individual layer truncation and dense projection for Bridge before trials. Replay all jobs and independently verify stored examples, primary statistics and uncertainty. Log deviations. Mark any subsequent diagnosis exploratory.
