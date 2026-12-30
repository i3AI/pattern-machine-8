# Can a connection learn which moments should meet?

29 December 2026, before trials. In 100 a cue changed the listener's choice at short distance. At the longer distance the two distant inputs still had a large effect, while the nearby cue lost almost all of its influence. In 105, explicit search on the learned model also failed. The cue always traveled two links. The listener needed it four ticks later in the long condition. Preserve distance while changing the wait, and preserve the wait while changing distance.

## One edge as an ordinary two-input unit

Feed one of the retained outputs through a chain of local two-input maps. Every map has a single stored scalar v. Let u be its incoming scalar, o the signal leaving immediately and v' the stored value for next tick.

    o  = cos(θ) u + sin(θ) v
    v' = sin(θ) u − cos(θ) v

This is a two-coordinate orthogonal map, a special case of our existing operation without the fold. All four return edges still arrive at the next tick. Only the new cells inside the edge operate in succession within that tick. Use three per edge. They see no observations, clock labels or goals. They learn exclusively from the corrections returning through them. The complete unit still has one prediction, four outgoing and four incoming public numbers, two 9 × 9 maps and one fold. It adds twelve scalar states and twelve degrees of freedom. It also needs the cell records for the local backward sweep. There is no change to wire traffic across sites.

Write r and s for the requests on o and v'. Return the same map applied to (r,s) for u and v, respectively. The angular request is

    g = s o − r v'.

This follows by differentiating the two equations. Accumulate over the local batch. Use the existing orthogonal update in two dimensions. For a gradient matrix G formed from sums of outer products, the off-diagonal skew magnitude in G Qᵀ − Q Gᵀ is the summed g. Apply angle 2 atan(scale g / 2), with scale = 0.2 / max(64, 2 ‖G‖F). Gradients through storage stop at each local release. Cell state carries through it, just as the local Fold state does.

## A constraint that rules out a misleading diagnosis

For fixed rotations, zero initial memory and an isolated unit impulse, one cell releases cos(θ) immediately, then sin²(θ) (−cos(θ))^(k−1) at lag k ≥ 1. When |cos(θ)| < 1 the response has unit squared norm and the sum of k times squared amplitudes is exactly one. An arbitrary nonzero coupling changes the distribution, but cannot move that mean. A disconnected cell bypasses memory and the limit is singular.

In a chain the total retained energy after tick k is the remaining impulse energy. Summing over k gives the first moment of response energy. Each cell contributes exactly one to that sum. To see this, put white unit variance input through the frozen chain. An orthogonal update of independent unit covariance input and state preserves the identity covariance, including zero cross-covariance of outgoing signal with the updated state. From zero initial state the same covariance is reached in the limit, since the state transition is triangular with diagonal entries −cos(θ) of magnitude below one. By superposition each state variance is the sum of its squared impulse responses. Thus three coupled cells always give mean extra lag three. This argument applies to an isolated frozen connection, never to the whole changing nonlinear network.

Look for learned redistribution and functional reliance. Replacing only the learned cells with their initial maps on frozen probes tests reliance, including coadaptation. Comparing entire lifetimes to fixed maps tests the benefit of learning. A favorable replacement effect alone cannot show learning was needed. Include a plain bank of delay lines with equal total storage. If the bank wins, keep it as the simpler comparison. If even fully coordinated prediction fails across cue times, reconsider the assumed bottleneck.

## Scope

Lossless [allpass filters](https://www.dsprelated.com/freebooks/pasp/Allpass_Filters.html) and [learned delays](https://arxiv.org/abs/2306.17670) are established ideas. This test concerns whether the same returned requests that train a communication network can organize the timing of its memories enough for a conditional computation, with neither timing supervision nor a new objective. The number, placement and speed of the cells are supplied. A learned distribution of influence over time would be a limited step toward endogenous scales. It would not establish hierarchical concepts or a new class of filters.
