# Can the magnitude of a request regulate exploration?

Design before trials, 29 December 2026.

## A singularity in the action rule

In 110, let r be the signed request arriving at the selected private port, namely the requested sign times the derivative of the endpoint forecast at the two zeroed candidates. Apply a positive scale λ to the endpoint readout alone. For every λ > 0 the command sign and selected address are unchanged. Scaling the forecast down to almost a constant has no effect on behavior in this calculation. But it shrinks the corrections reaching the proposed action. This matters when every executed command changes the evidence used in the next update. The experiment found worlds where useful action persisted while the forecasts on independent outcomes had almost no variation.

Use a stochastic conversion for a unit whose output must be one of two signs. Let s = clip(r,−1,1). Set the sign to +1 with probability (1+s)/2. Equivalently, reverse the greedy command with probability (1−|s|)/2, with an independent fair tie convention. The expected command equals s. Its conditional variance equals 1−s². For signs this is the unique distribution with the specified mean. It has no private running threshold or tuned noise scale. The scale is supplied by unit input and output magnitude and the forecast calibration. A change in sensor units is a possible failure mode. The rule leaves the existing magnitude comparison between candidate addresses untouched.

This is randomized rounding. No novelty claim attaches to rounding. The hypothesis concerns whether an ordinary forecast derivative can do three jobs in one learner. It assigns credit, points to a useful intervention, and determines how often the learner should collect evidence against its present preference. This last interpretation is uncertain. The derivative may be small because the intervention has little effect, the unit has learned the wrong representation, or the local linearization misses a useful finite change. It is not a measure of posterior uncertainty.

## A reason the loop might work and a reason it might fail

Consider a single correctly chosen controllable sign a with outcome y = π f a and E[f] = c in (0,1). Suppose the goal is always +1, polarity is positive, and the predictor p = b + w a has 0 < w < 1. Under deterministic control a = +1, the expected update is proportional to (c−b−w)(1,1). Its expected second-moment matrix has rank one. All pairs with b+w=c predict equally well on policy. No amount of experience on that support uniquely determines the response to −1. This is a statement about possible stationary predictors, not a proof that a good deterministic controller must forget.

Under the proposed rule E[a]=w. The second-moment matrix of (1,a) has diagonal entries 1 and off-diagonal w. Both eigenvalues 1±w are positive. With updates that treat the observed action as fixed, the expected descent vector for half squared error is that matrix times (−b,c−w). It points toward (0,c) on this interior. For known polarity and correct address the unavoidable price at w=c is expected success (1+c²)/2 instead of (1+c)/2. With c=.8 this is .82 vs .90. The ordinary policy with independent sign flips of probability (1−c)/2 has the same stationary excitation. The field can saturate at unit magnitude, and if c=1 the equilibrium itself lies on the boundary. Neither independent variation nor adaptive variation then guarantees permanent coverage.

Most importantly this scalar calculation predicts a gain over deterministic behavior but gives no reason for a timing advantage over independent noise at the same rate. Even an apparently strong association between current request magnitude and the current probability of exploration is guaranteed by construction. Require evidence beyond both observations.

## What would distinguish timing from quantity?

Generate one sequence of actual reversals with the rule. At the same site during the same visit replay that sequence with its order permuted, applying it to a fresh learner's own preferred commands. Preserve all counts including rare mistakes. A second permutation within each training block preserves the slower changes of rate. These are offline controls, never live candidates. A third control uses a fixed reversal probability. Score useful control, forecast accuracy on external alternatives, and a different actuator as in 110. Test whether a change in the timing of the *same* interventions changes later responsiveness and skill. Total variation cannot win this comparison on its own.

The two controls do not reproduce a matched state after they diverge. A permutation within a visit can inherit the count of reversals that occurred later. Interpret these as constrained counterfactual comparisons, not prospective policies. Preserve the full realized streams for replay. Use common evaluation histories. A gain on the live distribution alone would repeat the mistake exposed by 110.
