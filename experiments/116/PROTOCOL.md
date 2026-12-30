# 116 · Can units discover a distant use for a signal before the route works?

29 December 2026. Registered before performance trials following 115. See DESIGN.md. Decide whether to keep a separate channel for measuring the predictive effects of local evidence outside a subtree. Compare a temporary random measurement with a learned measurement reusing the hierarchy's current directions. Preserve the same 115 forecasts and exact error allocation. No action or learned placement in this experiment.

## One lifetime

Jobs i=3k+j with k=0…11, n=[8,32,128][j]. Use 115's generator with default_rng([180000+k,n,key]), input and output basis construction including the signed π/3 offset for all controlled visits. Use angle keys 20 and 30 for A and Return, 21 and 31 for B, 23 and 33 for Even. Initialize learner angles as 115 with key 22. A, Text1, B, Ink1, Return, Text2, Ink2, Even. Normal innovation key is visit index. Each controlled visit is 32768 ticks. Raw visits and external score exclusions as 115. No label or reset. Every lifetime starts with A.

A and Return have **only** the top .8 cross coupling with all details zero gain. All innovations keep stationary covariance identity. There is no local lag clue anywhere inside either half. B is 115's Leak, alternating .08 and −.8 details. Even is 115's A, alternating .8 and −.8. This includes failure, favorable and raw streams in one life. Visit order limits comparisons across regimes. Stream capacity and experience increase over 115. Compare methods on the same new worlds.

## Common rules and interventions

All forecast coefficients and the two flat predictors use 115's initialization and updates every 32 forecasts. First six tree methods and Guided hold both direction maps fixed for each 512 origins, update after the last label, no use of future data to revise forecasts. Input and target directions use closest sign modulo π, prior angle at exact degeneracy. Use 115's common initialization. For exterior measurements from DESIGN, compute symmetric products between halves of 256 origins with no centering. Track them separately on the two sides, starting from zero, with .25 weight for the new estimate. Use each leading eigenvector. No gradient through the route. Reuse the same measurement signs for inputs and targets. No measurement is accessible to a forecast except through subsequent parameter updates.

1. Random uses new signs each 512 origins from key 40, one array (epochs,n) of choices [−1,1].
2. Reuse aggregates the current input and target directions, excluding self as in DESIGN. No extra random signs.
3. Shift takes Reuse's two exterior signals delayed by 64 ticks with zeros for the initial delay, continuous over map changes. The current local observations remain in place.
4. Static uses the first row of signs for every measurement interval.
5. Local uses the private Split criterion of 115 with the 512-origin clock, using the least singular directions of a decaying lag matrix with the same .25 mixing weight. This separates additional evidence from changing the estimator clock.
6. Fixed keeps initial directions with no measurements.
7. Guided uses the true input and output angles *only for the measurement path* in the Reuse calculation, those of the previous controlled visit on raw segments. Prediction directions still learned. A privileged comparison helps diagnose whether the bottleneck is seeing a useful exterior signal.
8. Told uses true angles in inference as in 115. Pair and Full use unchanged 115 fitting.

Store enough to replay each forecast including all random signs by deterministic code. Retain errors by depth, forecasts, cuts, squared alignment on both sides, parameters at least at 512-origin boundaries and selected matched examples. Separate the count of route operations, scalars, local moment state and training delays from inference. Use the same root cross-term intervention as 115. It never enters learning.

## Judgment

Primary is issued physical forecast MSE projected onto the two true distant output directions in the last 8192 origins of A excluding the last crossing. For Random and Reuse separately require reliable gains over Local, Fixed and Pair, positive cut cost and lower mean sensory error than Fixed at 32 and 128 for scalable usefulness on the sparse process. Require Reuse over Shift for credit to timing, and Random over Static for credit to changing probes. Report their direct contrast. Compare first 8192 and last 8192, change in effects between 8 and 128, and Guided, Told and Full to distinguish poor measurement, orientation learning and forecasting. No claim that the proposed n² sampling argument is an empirical law. Look for partial capability even when criteria fail. Reject global measurement as a default if advantages disappear at depth or amount to an advantage over only failing controls.

Repeat late evaluation on Return and B and measure cost to Even. Report early 512, first 8192, late and whole controlled visits, whole raw visits and lifetime. Require sensory improvements over both Fixed and Pair on both second raw visits at both larger widths for raw usefulness. Use world-paired means and unadjusted percentile 95% intervals, 20,000 whole-world draws default_rng(924), positive lower bound for named gains. Include median, worst and wins. No tuning.

Before trials verify exterior signal exclusion against dense calculations, causality, identical forecasts before first map change among initially identical variants, the sign expectation on a small exact case, rotations and moment updates. Audit all runs by deterministic replay, reconstruct selected samples and primary statistics independently, validate masks, root intervention and charge identity. Identify any unplanned analysis separately. Revisit the objective if the only thing distinguishing a useful signal is supplied by Guided.
