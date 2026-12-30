# The same four-input unit at all rates

29 December 2026. Can predicting a local change itself be the ordinary job of four inputs? Earlier trees had 4, 16 and then 64 coordinates per physical site, with a different top in 136. Try a recursion with constant local size. Estimates are local and causal. The intrinsic objective is squared prediction error on revealed outcomes at each unit's own rate. Communication and subspace adaptation are proxies using local second moments. No global training loss, role or visit labels.

## One horizontal rule

Every site reads four values. In each neighborhood of four sites, each broadcasts a scalar s = uᵀx from its own previous completed observation x, with unit direction u. Each listener has four vector weights w, including one for itself. Its raw forecast h is the sum of w s. The base prediction p = clip(g h) uses one private gain fitted against previously seen values. Self counts as an ordinary source. Private restricts that sum to self.

Every 128 local observations replace w with sum(y s) / sum(s²) separately for each revealed output y. Use zero if no energy. At the same boundary set u to unit(u + unit(sum(x s))). This is the Own power step from 136, shared across listeners. All initial weights are zero. Start directions and basis rows independently random and orthonormal within a site. Ignore a zero update and keep the prior direction for a zero sum.

## The vertical rule

Every 32 local observations send a description of the operation that would have improved the base forecast

    M = 4 sum[(y − p) xᵀ] / sum(xᵀx).

Set unrevealed entries of y − p to zero. Use zero M for zero energy. Flatten by row. Let B have four orthonormal rows of length 16. The slower unit receives B M. Its forecast for the next such code returns as a proposed operation U by applying Bᵀ and unflattening. The local unit issues f = clip(p + a U x). At the highest level U = 0. Both clips are coordinatewise to [−1,1] only at physical sensors. At slower units use no clipping. A consumer sees a forecast before its next outcome, and the new observation updates all its levels only after use.

Update B every 128 messages, following the same power principle used by the scalar sender. Accumulate each row's vector sum M (B M)ᵢ. Add the normalized sum to that row and orthonormalize in order by modified Gram-Schmidt. Keep all prior rows on a degenerate step (length below 1e−10). Change basis after delivering the final code, before decoding the next prediction. No remapping of the consumer or rehearsal. The code can drift.

Each gain is the ratio of a sum of target times proposal to the sum of squared proposals, clipped to [0,4] with zero fallback. Use pairs (y,h) for g and (y−p,U x) for a, on revealed values. Every 32 steps retain .75 of the older sums and add the latest batch. No changes to gains within a block. Masked inputs to the next step use the issued forecast. Higher levels observe their complete codes. All counters persist through visits.

## Action

Every 32 physical ticks update the mean squared inspected surprise per sensor using the same retained sums. Initialize each at one unit over one count. Estimate the local effect of inspecting a coordinate as its variance times the squared norm of the corresponding column of the unit's current own linear operator g w_self uᵀ + a U, before clipping. Choose the larger effect with probability .75 per pair, .5 for ties. This ignores outgoing effects on other units. This action rule and the mask are supplied at the physical boundary. A top-down change can now affect both what evidence is acquired and what is propagated. No counterfactual outcomes enter fitting.

The 32:1 rates, anatomy, budget, refresh times, rank and random initialization remain supplied. Each active contact transports one scalar per local observation per sender. Each active vertical link carries four numbers up and four down per 32 steps. Fixed four-site neighborhoods do not provide long-range paths. Work and storage are bounded per unit per level. Count the frames, statistics and calibration in the implementation, including reserved storage in controls. The older reference retains the larger machinery from 136.
