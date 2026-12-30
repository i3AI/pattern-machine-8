# What would this connection let me learn?

Design after 101, 29 December 2026. No empirical results or registered comparisons here.

## The ambiguity

In 101 the network with access to collective forecast corrections eventually predicted better than several alternatives. But the wiring it had just chosen often made the very next block worse. The comparisons differ in more than time. One compares trained populations on held-out trajectories, the other compares two wirings with identical weights. Selective survival, interaction with adaptation and changes imposed by other simultaneous trades can all produce such a discrepancy. The evidence does not yet identify the cause.

Consider a receiving unit that has not learned to listen along the right direction. Scoring what its current readout could do with a new signal can reject an input that would teach it something. We need a counterfactual about its future change. Try deriving that comparison from the existing objective rather than training another predictor of the outcome of search.

## A local differential

Use a receiving unit's actual Fold input. Separate one scalar port m from the vector w of all the other coordinates, including private evidence. Write the returned negative input gradient as (g,r). This is the full nine-dimensional vector immediately before routing the reverse signal. Retain the private component for this calculation. Give a proposed delivery v a local half squared error saving

    D(v) = g (v−m) − u (v−m)²/2

with u the 101 sensitivity. Treat the incoming coordinates as having a common local squared sensitivity u. This is an approximation even within a single Fold branch. Rotate the proposed input (v,w) infinitesimally so that

    δv = −aᵀw,    δw = a v.

This operation is already available by rotating the columns of the first orthogonal map. At a=0 the derivative of the proposed saving along a is the dot product with

    H(v) = v r − w [g − u(v−m)].

In particular H(m) is exact for a local input rotation at the original state, ignoring zero-crease exceptions. For v different from m this freezes the original trajectory, uses an approximate curvature, and does not recompute the reaction of other units. It is not an exact derivative of a changed lifetime. The true Fold update has other directions and uses clipping. Treat the resulting score as a hypothesis.

Split completed observations into two parts and average H on each, giving H₁ and H₂. The predicted first-order gain on the second part after a small step η H₁ on the first is

    η H₁ᵀ H₂.

For independent halves with common expected H, the expected dot product equals the squared length of the expected correction. A single squared sample average also rewards estimation noise. Temporal dependence and choosing the best alternative bias these comparisons. The sign-symmetric proposed input must be compared with the best incumbent signs under exactly the same rule. For zero sensitivity the isolated agreement of v r is unchanged by a sign reversal. Compare zero and nonzero sensitivity separately only if doing so changes a material decision.

The simplest proposal adds agreement to the average immediate saving. Keep the scale of the step tied to the existing rotation, not fitted on the new experiment. Compare to the exact same selection logic with the agreement term absent and to assigning a positive bonus based on within-half magnitude alone. The eight-coordinate summaries can stay at the receiver. Count their storage and operations, and exchange only the final scalar bids for the two assignments.

## A minimal separation

Let the downstream forecast be just the second coordinate of (m,w), with scalar w. Let m,w,n be independent fair signs. Let the target be n, and the available new signal v also be n. Changing the first input alone does nothing. The negative gradient at the port is zero. Yet rotating the first input toward the second gives expected saving derivative E[v(n−w)] = 1 for v=n and zero for v=m. A small rotation toward n helps even on independent examples. Under this exact diagonal example the port cost is zero. An isotropic charge can penalize an informative but presently unused direction. The companion finite calculation checks the derivatives and the distinction between magnitude and agreement. It does not test learning on data.

## What would change the architecture

First test whether information available at the two ports predicts a **causal advantage of adapting**. Start all branches from the identical state just after the block update. Cross original and exchanged wires with ordinary learning and fixed weights. Hold all routes fixed inside each short branch. Carry recurrent state in every branch. On the same subsequent observations evaluate

    L(keep,learn) − L(swap,learn) − L(keep,fixed) + L(swap,fixed).

The first forward block must give zero interaction because weights only change after the block. Positive values later mean adaptation makes the trade more favorable. They do not mean the trade itself helps. Measure both the interaction and absolute live advantages, including costs to consumers outside the traded pair. Select comparison origins and candidate pairs without using generator addresses, future outcomes or final usefulness. Include rejected proposals, preferably reweighting any stratified sampling to the defined population. Account for the substantial cost of these external branches. They are diagnostics only.

A local rule that identifies learnable but immediately unhelpful messages could also govern memory or recruitment of a slower unit. Before extending it, demand improvement in a continuing population and challenge the explanation with simpler direct comparisons. If the same advantage appears with frozen weights, do not claim value from future learning. If the new score damages useful old capabilities, do not infer that higher eventual skill justifies the disruption.
