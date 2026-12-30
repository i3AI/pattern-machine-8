# A scalar conversation between two predictive units

29 December 2026. A prediction can change an operation. Must that operation travel on the wire? Keep the 133 active tree pair. As in 135, the subsequent local observation M is the middle residual times its input, averaged over 32 middle steps, multiplied by four and divided by the mean squared length of the input. Use zero when energy vanishes. Collect the four 4 × 4 observations at a physical site into x, length 64. Its entries describe learning, not sensor values.

## Objective

On each directed contact let a sender choose a unit vector u and a receiver a unit vector v to maximize

    E[(vᵀ x_receiver(t)) (uᵀ x_sender(t−1))].

This is a lagged uncentered cross moment under norm constraints. The gradients on the two sides are local if each has just one scalar from the other side. This is related to power iteration. No novelty claim for the matrix algebra. Test whether this is enough to replace a whole third population while retaining its capacity to alter lower predictions. No hidden labels, loss from the physical outcome, or global score travels back.

## Rule

Every site has directed contacts with the three other sites in its fixed group of four. Each contact maintains a separate pair of axes. At the start of a period the sender projects its last observation onto u and sends s. The receiver adds w s to its proposed operation. Sum all three proposals. Apply the resulting four matrices through both 135 calibrated descents. After the period, send back b = vᵀ x_receiver(t). Over a fixed 128-period block accumulate

    D = sum x_receiver(t) s
    A = sum x_sender(t−1) b
    e = sum s².

At the boundary set v = unit(D), w = D / e and u = unit(u + unit(A)). If the vector to normalize is zero, keep the prior direction, or skip the A term when A vanishes. Use zero w when e vanishes. Start with independent random unit vectors at both ends, w = 0 and zero previous observations. Using an average move at the sender limits abrupt code changes for the existing reader. The receiver learns against the actual scalar sent. All updates take effect only on the next period. Clocks run across visits. No special case for who leads. A scalar is sent in each direction for each directed prediction, six scalars out per site per period including replies. For each directed contact store u,v,w,A,D and e, 321 doubles besides the shared local inputs, gains and scratch. Computation linear in the size of the local operation. No update requires a dense estimate of the cross moment.

## Comparisons

Own uses s in place of b when learning u. Fixed freezes u. All three start with the same axes and same output fitting. Stale tests the timing of Peer, applying its current axes and weights to the input from one more period back at inference only. Dense transmits all 64 values and accumulates the entire D = sum x_receiver(t) x_sender(t−1)ᵀ for each contact. It predicts with D divided by mean accumulated energy per input coordinate, with zero fallback. This inexpensive fit stores two 64 × 64 matrices and one energy per edge and takes quadratic work. Neither method fits joint weights across multiple senders. Compare with Direct from 135 and with the simpler local smoother Mean. Two and Given bracket the opportunity. Only Given knows the lagged rule and changing sign in the two challenge visits. All modes have private causal gains except for the shared base trajectory.

This is an alternative third computation, not yet a replacement for the same operation at all scales. Supplying candidate neighborhoods, the 64 coordinates, timing and the conversion into lower predictions is substantial structure.
