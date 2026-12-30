# 118 · Can one message serve different timescales if the receiver keeps the memory?

29 December 2026. Registering the decision in DESIGN before performance trials. Test preserving the instantaneous spatial channel and putting memory at each local prediction and its teaching signal. Keep both learned direction and timing claims separate.

## Experience

Use the 117 generator and numbering with fresh default_rng([200000+k,n,key]), 12 worlds each at 8, 32 and 128 sensors. Start with the same A, Text1, B, Ink1, Return, Text2, Ink2, Fast schedule, all original lengths and sender reversals. Append Window and Flip, each lasting 32768 steps. All generated visits share the same spatial basis. Continue training and scoring across the entire lifetime, excluding the last origin per visit from external scores as in 117. No resets.

Window and Flip have the same immediate direction as A. The other direction, from sender k mod 2, now depends on a sum over eight preceding observations, excluding the instantaneous input. Use the same 117 formula for target j and tick t except replace the delayed P projection by

    Σ_{h=1..8} sign^(h−1) P[1−j] R[t−1−h] / sqrt(8).

Generate 32777 rows and take t=9…32776 with keys 8,9 respectively. Set sign to +1 for even k, −1 for odd k on Window, then reverse it on Flip. No angle, sign, role, window or lag labels enter the learned method. This is a controlled test of temporal inference. The window introduces target autocorrelation. Its contribution needs a separate intervention.

## Unit

Use the 116 tree, causality, angular update, root, forecast coefficient learning and charge accounting. Apply DESIGN. The memories m, M and derivative d start at zero. Each site has one bounded r including the root. At every 32-tick update change w, v and bias by .12 times their ordinary mean gradient of negative half squared error, components clipped to ±1 as in 116. At the 512-tick direction release apply to r the same .12 normalized step as 117 using the mean local derivative over that interval (sum outputs at the root), .75 carry for its squared gradient average, epsilon 1e−8 inside the square root, then clip r to [−.95,.95]. No resetting traces at updates. Use old angles and r through the last label of each interval. Compare the following fixed choices before considering any further mechanisms.

1. Receive as above starting at r=0.
2. Short fixes r=0 throughout. This is a full one-step memory.
3. Smooth fixes r=.8, Alternating fixes r=−.8.
4. Present learns r as Receive but drops the history column from both angle updates, retaining the original immediate 116 teaching signal.
5. Bypass is the original 116 Reuse. No private memory, no history in teaching.
6. Static uses Receive with the two spatial angles frozen at the common random initialization. 
7. Supply takes the true spatial directions as in 115 Told, still learning r, all coefficients and biases. No timing information. 
8. Pair and Full are the same current-only controls as in 117.

Store methods in the order Receive, Short, Smooth, Alternating, Present, Bypass, Static, Supply, Pair, Full. Log maps, state and r at 512-tick boundaries, selected predictions, state-erased and root-cut forecasts and measurements by level as in 117. Erase m only in the issued forecast copy, without altering any stored values. Cut both current and memory terms from the opposite side at the root in another copy. No training on interventions. Report communication, state and computation.

## Judgment

Use the 117 primary windows and statistics, in particular late = last 8192 origins excluding the crossing, scores per fast and delayed output and joint MSE. For recovery of simultaneous prediction at depth require at 32 and 128 and in A and B separately: lower joint and slow error than Bypass, lower joint error than Static and Present, positive cut costs on both directions, positive state-erasure cost on slow greater than on fast. Report fast cost against Bypass. Also test against Short. Do not credit a learned time constant for a result explained by one sample of memory. Report joint and per-direction paired contrasts at all sizes, changes in savings between 8 and 128, medians, worst worlds and wins.

For time adaptation require lower delayed error than Short, Smooth and Alternating on both late Window and Flip at both larger sizes, and positive root cut and state costs on that direction. Report signed root r and each actual direction of demand. Separate errors by sign as a diagnostic, with six worlds per group. A win only over a fixed filter of the wrong sign cannot support adaptation. Evaluate whether the root uses a different timescale from other sites and how its sign changes. Use behavior and interventions for the decision. No verdict based on angle fitting. Compare the supplied direction control to isolate spatial discovery. Record failures and costs against the immediate control on Fast and on the raw visits. Require benefits over Bypass and Pair on both second raw visits at both larger widths for a raw-usefulness claim. Treat their short durations as in 117.

Report first 512, first 8192, late and whole controlled visits, raw visits and lifetime. Use paired whole-world percentile 95% intervals, unadjusted, 20,000 resamples default_rng(924), positive lower bound for named gains. Verify temporal derivative, chronology, window normalization and sign, identity, direct interventions, update order, 116 equivalence and disjoint exterior measurements before performance trials. Replay all jobs. Independently reconstruct examples, primary scores, cuts, paired estimates and plotted records. No tuning. Separate any exploratory analysis. If the fixed short memory restores the spatial capability but variable timescales fail, keep the placement decision and revisit the assumption that a local prediction teaches the time span useful to others.
