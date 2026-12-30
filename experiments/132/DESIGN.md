# Do local changes tell a population when a slow step is due?

Keep the live physical population and its actual observations from 129–131. Its local proposed correction at site i and tick t is the 4×4 matrix

    D_i(t) = 2 [mask ⊙ (target − fast forecast)] previous_completed_inputᵀ.

In 130 and 131 a second tree observed each 32-tick mean and proposed a change of response for the next 32 ticks. This hand-selected step is comparable to the 43-tick advance that made 130 work. Here the unit asks whether the updates it would have taken recently tend to help one another.

## An intrinsic candidate for elapsed time

Accumulate S = sum D, E = sum ||D||² and the tick count L since the last event. The identity

    ||S||² − E = 2 sum over t [D(t) · S_before(t)]

measures how much the past change direction agrees with a later correction. The dot is Frobenius. A large positive value is evidence for a common direction. This statistic can respond to local bias and noise. It is not a calibrated likelihood or a direct measurement of predictive savings.

Close a local event after the current observation if L ≥ 8 and ||S||² > 1.75 E, or always at L = 128. Send S/L, reset S, E and L to zero. Hold the last message between events, initially zero. The thresholds limit message frequency and starvation. They do not encode visit identity, delay or switching speed. Outcomes on the closing tick are first predicted with the previous state.

## A shared population without a fixed slow period

Keep a counter of local messages received across all s sites. When it reaches at least s, subtract s once and take a slow step on the most recent message at every site. Excess counts carry forward. This is a supplied global synchronization operation with a variable period. It is a limitation. The per-site periods and the slow population interval need not agree. A site can send twice between slow steps. Only its most recent report is retained. A stale message is still an observation to this version of the tree.

Exactly as in 130, use the slow tree to predict the report at its next step from earlier reports. Half this predicted matrix times the live physical input proposes a temporary correction starting on the tick following the release. Initially zero. Hold the proposal until replaced. Use 130's gain, updated every 32 physical ticks for every comparison, irrespective of events. No effect on the fast system’s choices, learning or completed readings.

## Cost

At every site store two 16-number matrices (accumulator and held value), energy and elapsed ticks. One proposed correction, two norm calculations and at most one release per site and tick. A reduction and broadcast of a count can use the existing tree, linear work and logarithmic depth each tick. The ordinary slow calculation incurs its full cost at each shared advance. Count messages including overwritten ones, timeout fraction, site times and total advances. A variable clock can spend more or less than the old one. Exact shared-step controls are essential.
