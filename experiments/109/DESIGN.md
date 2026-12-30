# How could a new path earn its first update?

29 December 2026. Design and algebra checks before performance trials.

## A neutral place to add computation

Use the simple two-tick delay of 108. After every two ticks, take the numbers just placed in that delay by two adjacent sites. The four numbers x will be returned to those sites in the same order over the next two ticks. Insert one ordinary upper Fold at this point. At first, exchange port 0 and port 4 before the absolute value and undo that exchange afterwards. The four active outputs equal x. The five unused outputs are a held number and four numbers that travel to the next site. Initialize those five numbers to zero. A warm insertion must copy the pending four numbers too. No change anywhere in the lower trajectory is required.

At every event, the five spare inputs are zero. No correction is returned to a spare output since it leads only to other spare inputs. A first-order rotation from the active to the spare coordinates sends something into the spare space but changes no active output to first order. The same zero derivative holds for rotating the other way. The Fold plane sits at a kink, so one should establish the order of the finite prediction change rather than assume a Hessian exists. Even if the active four-by-four map learns, the block structure remains invariant under ordinary Fold updates in exact arithmetic. This is a trap for a learner that adds processing while preserving function.

## A second signal in the same wiring

At each site choose a real 5 by 4 matrix A. After the neutral Fold apply an orthogonal rotation whose generator K has off-diagonal blocks −Aᵀ and A and diagonal blocks zero. Use the Cayley transform (I−εK/2)⁻¹(I+εK/2) for ε positive. This is just a change to the second orthogonal map. To select the first rotation, keep the active route at identity for the period being scored. The sites only need to observe their inputs x and the corrections g returned to their four replies, where g is the negative derivative of the half squared sensor loss with respect to that reply.

Let h be the five coefficients of ε that would arrive at a site on the spare ports. Let z replace h's first component by its absolute value (the stored port), retaining the others. With zero initial h, the following computation is local.

    u = A x
    v = z + u
    d = −Aᵀ (z + u/2)

Route v exactly as a spare message, first coordinate retained and four sent clockwise. These values exist only in the calculation of the candidate. They never enter the live computation. The real spare output under the proposed change would be εv + O(ε³) and the direct change to the four replies would be ε²d + O(ε⁴). This follows by expansion of the Cayley transform and positive homogeneity of the absolute value. At fixed finite duration the live child inputs also move by O(ε²). The ordinary returned g already includes their effects in the original network, so count only d at each event. Provided no consequential lower preactivation is exactly at a kink, the saving in downstream half squared loss is

    ε² S + O(ε⁴),       S = sum over sites and events of gᵀ d.

This formula has no term for the unobserved future outside the credit window. It holds for fixed weights, common initial state, initially silent ports and zero pending perturbations. In particular it does not assume every local contribution is positive. A source can be useful wholly because of another site's contribution. A moving learner may invalidate a proposal by the time it is used.

## Train a direction without disturbing the live learner

The sum S is for analysis. Its derivative can be learned using a return along just the candidate links. Let r be the derivative of future S with respect to v and w = A g. Accumulate

    direction update = r xᵀ − z gᵀ − (u gᵀ + w xᵀ)/2
    return to h = sign-adjusted (r − w).

The sign adjustment multiplies the first component by the sign of h₀ and keeps the others. Use the positive branch at zero. Return r by reversing the same routing. No private observation of another learner and no new target is required. Starting from empty spare ports the objective is homogeneous of degree two in the proposed direction under common positive scaling. Keep proposed size bounded. Any advantage over a random direction must appear on fresh outcomes. A learned direction requires extra traffic, an extra forward and reverse pass over the slow spare links and memory for the candidate. The clock, placement and availability of a delay are supplied.

## A distinguishing case

For a single dormant wire from sender to recipient let the sender see x, the receiver have a later request g, and all other active inputs and requests be zero. The saving coefficient from the joint rotation is −(B g)ᵀ(A x), where B is the receiver's proposed rotation. There is no saving from either rotation alone. The first derivatives vanish at the neutral map. The sign of the joint change matters. Forming two independent local correlations with simultaneous private requests would give zero in this example. Only an experiment can tell us whether discovery of this effect matters during continued adaptation.

The second-order expansion is a candidate mechanism, not evidence for new capabilities or a priority claim. Compare it with ordinary learning after random perturbation, a comparison ignoring the candidate return, a shuffled teacher, the zero rotation and the simple delay. Test joint costs and future forecasts, including both working and changing skills. An effect on the score of the candidate alone is insufficient.
