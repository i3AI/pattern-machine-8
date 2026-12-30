# Is an old operation reusable inside a new computation?

Design after 097, 29 December 2026. No outcomes yet.

## Why this changes the decision

Across 072, 081, 093 and 097, selecting independent memories can succeed or fail depending on whether changes coincide. Merely separating two simultaneous worlds can give local selection an advantage by construction. The harder case is when both decisions must influence one prediction. If different sites on that path can restore compatible operations, one population can express a function which no historical population performed. Otherwise a common date may be a better unit of memory.

## A world with a measurable missing computation

Use independent fair private signs on the existing ring. At one common forecast origin let x, y and z be signs at sites 8, 9 and 13, with the natural propagation delays to site 0. Let a and b be signs at 11 and 14 at their corresponding delays. A unit sees only its own observation and its predecessor's message.

For context bits i,j, define uᵢ to be x when the sign of a agrees with the first context convention, otherwise y. Switching i reverses this convention. Likewise fᵢⱼ is uᵢ on one sign of b and z on the other. Switching j exchanges these two branches. Neither intermediate targets nor the context bits are exposed. The only target for this path is a noisy next reading at site zero. Include the old concurrent short dependency. Expose 10, 01 and 00 as full contexts. End with 00 immediately before the first 11 so both decisions must change. Vary which single change was seen first. No archive writes or parameter changes in one diagnostic fork at 11, only switches among private historical operators. Include the currently active map among possible operations simply by keeping it. The live learner continues updating normally in a separate trajectory.

## Distinguishing composition from combining old answers

In the balanced distribution the two ideal functions for a fixed j agree on z half the time. On the other half x and y have zero expected product. Their inner product is therefore 1/2. Two functions with opposite j always use separate independent signs, and have inner product zero. The best fixed linear combination of the three old ideal outputs for the missing f₁₁ is exactly f₀₁ / 2. It explains one quarter of the noiseless target variance. Against independently flipped signs with 10% noise the best affine predictor using those ideal old outputs has population MSE 1 − 0.8²/4 = 0.84, compared with 0.36 for a predictor given f₁₁. Random overall polarity does not change either error. This comparison assumes fixed mixture coefficients without access to the gates or other observations.

This is not a bound on actual learned archives. Imperfect predictions can leave useful residual components. Give a diagnostic observer all whole-network forecasts from snapshots held just before 11 plus the active configuration. Run each from a common entry message on identical observations. Regress actual outcomes retrospectively on these forecasts and a constant, separately by block. This deliberately gives the observer the answers. It bounds a blockwise affine combination of those particular forecasts on that sample, not a nonlinear reader, a gate-dependent combination or a prequential baseline. Also compare real synchronized replay and fast learning. Test both branches separately so success on z alone cannot masquerade as the new serial computation.

## Causal evidence and alternatives

Score a frozen choice of operations on a common held-out segment. Undo only the first gate site, then only the second, then both, using pre-switch operators. Test unrelated addresses at equal intervention count. Score the resulting changes at the existing listener. A difference at one gate is insufficient. If these interventions miss a distributed role, report that uncertainty. Do not tune the address based on results. A useful complementary test is comparing output correlation with the component of the new rule orthogonal to the three old ideal functions. Only the observer knows these functions. Treat the first 64 readings and first recovery separately. Require value on the unchanged short skill and familiar returns. A gain that requires gradient learning can be useful adaptation without demonstrating reassembly of previously learned components.
