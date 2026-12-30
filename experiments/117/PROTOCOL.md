# 117 · Can the same site learn when to retain a signal and when to transmit it?

29 December 2026. Registered before performance trials. See DESIGN.md for the mechanism, local traces and conservation constraint. Decide whether to add the temporal rotation to the 116 unit. Reject a result based solely on sacrificing fast responses to gain slow ones. This is about endogenous timing while the forecast question remains the same.

## Life and controls on the data

Use fresh default_rng([190000+k,n,key]), 12 worlds k=0…11 at n=8,32,128 in the same job order as 116. Use the same clock, 32768 origins per controlled visit and 089 raw visits. A, Text1, B, Ink1, Return, Text2, Ink2, Fast. A requires one extra tick on one route and immediate passage on the other. B reverses the two demands without changing the spatial basis. Return restores A. Fast changes both routes to immediate. Choose the delayed sender half in A by k modulo 2 (zero is left). There is no observable flag. The learner continues through every change, training across boundaries. No resetting any state.

Use one spatial pair of frames throughout the controlled visits. Draw a as in 116 key 20, then b = a + signed π/3 with key 30 except on the final two nonroot sites, where the offsets are signed π/2 with the same signs. Check the output and input carrier in each half are perpendicular. Let P,Q be the last two rows of the corresponding analysis matrices. Draw independent standard Gaussian raw rows R of shape (32770,n) with key the zero-based visit index. For t from 2 to 32769, take R[t] with its Q components replaced. For target j, set its Q coordinate to

    sign_j × .8 × P[1−j] R[t−1−delay[1−j]] + .6 × Q[j] R[t]

where signs are (−1,+1) and delay is zero or one. P and Q are orthonormal and mutually perpendicular, so the sender stays a fresh white input. Its own past target does not drive the signal being sent. Marginals are standard Gaussian. A predictor on current readings alone can attain expected .36 on the fast direction and at best 1 on the slow one. This deliberate construction avoids a two-step correlation shortcut. Score the issued forecast in each actual output direction separately on controlled visits. Score both directions in Fast.

## Architecture and alternatives

Use the 116 Reuse unit throughout except as specified here. Keep 32-tick affine fitting and 512-tick changes of direction. Initialize spatial directions as in 116 key 22, coefficients, all memory and traces zero. Use the exterior recursion and eligibility vector from DESIGN. The usual sign-continuous spatial input and target updates use the local two-window moments. Maintain the scalar time derivative estimate (L₁ M₂ + M₁ L₂)/2 for each completed interval of 512 origins. On each release use the signed normalized step

    v ← .75 v + .25 gradient²
    φ ← φ + .12 gradient / sqrt(v + 1e−8)

starting at v=0. No extra smoothing, clipping, resets, lag labels or rate search. Retain state and trace through all map changes. Apply eligibility updates at old angles, then release all changes together. Interpret as a local association rule. No differentiation through other sites' learning.

1. Learn starts all temporal angles at π/4. Use the full scalar trace.
2. Instant omits temporal credit through stored state by setting r to zero when computing D. All other operations including spatial eligibility unchanged. This isolates the effect of credit through private state.
3. Mix freezes every temporal angle at π/4.
4. Bypass uses the original 116 Reuse without temporal rotation. Verify exact or numerical agreement on a common stream.
5. Wait freezes π/2 on lowest pairs only, zero elsewhere. This stores exactly one step across the surface.
6. Random freezes one independent fair choice of π/2 or zero on each lowest pair from key 40, zero above them. Same scalar memory budget.
7. Average uses (u_t+u_{t−1})/sqrt(2) on lowest pairs and immediate transmission elsewhere. Use the corresponding spatial derivative (a⊥ᵀ x_t + a_prev⊥ᵀ x_prev)/sqrt(2) at the lowest level. Track the previous spatial derivative and unfiltered u. Same spatial learning and exterior recursion. No energy conservation claim for Average.
8. Clock knows which sender half needs a one-tick wait, applies that delay on the lowest pairs only and bypasses every other site. Keep the preceding schedule on raw streams. No supplied spatial basis. A timing specialist.
9. Pair and 10. Full are the 116 controls, using only current readings.

For each tree issue a second forecast with private temporal states zeroed throughout a copy of this tick and unchanged coefficients. Leave it out of all learning. Also preserve 116's cut of the two root cross coefficients in another copy. Log enough to reconstruct each prediction and delayed influence. Monitor charge accounting and temporal energy including initial and terminal states. Count memory and computation, including traces and training measurements.

## Judgment

Primary is the late part of A and B, last 8192 origins excluding the final crossing. Judge the average of the fast and slow projected squared errors and each separately. For a timing claim at 32 and 128 require Learn's slow error reliably lower than Bypass, fast error lower than Wait, joint error lower than Bypass, Wait, Mix, Average and Random, and a cost from state removal larger on slow than fast with positive slow cost. Require benefit of the intact cross connection on both directions. Require these conditions on A and B separately. Show costs to fast error versus Bypass and to slow error versus Wait quantitatively even on a pass. Claim value of the private trace only on an advantage over Instant. Compare Clock and Full. Preserve mixed and scale-dependent results.

Report early 512 and first 8192 origins, late, whole visits, return and Fast, both raw streams, lifetime sensor error and changes in paired effects from 8 to 128. State when gains reflect a worsening baseline. For raw usefulness require benefits over Bypass and Pair on both second visits at 32 and 128. As in 116 these short visits cannot establish sustained adaptation. Report paired world means, unadjusted 95% percentile intervals from 20,000 whole-world draws default_rng(924) and positive lower limits for named benefits. Include worst worlds, medians and wins. Do not infer timing from angles alone.

Before performance trials test both angle traces by numerical offsets under changing angles, delay chronology, energy, spatial overlap, first forecasts, exclusion of stored self information and bypass equivalence. Audit chronology, masks, independent examples, replay of all worlds, projected losses, state interventions and confidence intervals. Separate any additional diagnostics from registered tests. A timing failure on this narrow case should redirect research toward the allocation of memory or the objective itself. No angle, delay or rate sweep.
