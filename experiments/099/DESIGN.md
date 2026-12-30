# A unit that can wait

Design after 098, 29 December 2026. No performance trials. The next decision is whether the scattering unit can develop multiple useful response times without assigning specific delay lines or update rates to particular signals.

## Repeating the operation in time and space

Keep the 096–098 map and partition its outgoing vector. One part moves one site. The other part re-enters the same site on the following tick. Both are coordinates of the same orthogonal map operating on private evidence and the two incoming parts. Nothing names which observations to hold or release. There are still externally supplied ticks and a supplied partition. What can emerge is the allocation of influence across delays. A signal can travel and wait in any order. Even a site with no reason to predict its own future may learn to keep a past input around for someone else.

For a fixed sequence of private readings the maps are linear in the message. Routing is a permutation on all retained and traveling coordinates. Over the whole ring, squared change in the next message state plus squared change in exposed local coordinates equals squared change in the previous message state. Two perturbations can cancel at one site or in one particular component. A single path no longer has a separate conservation law. The reverse of routing is its inverse permutation, followed by each local transpose. Thus the correction still takes one backward sweep and uses only neighbor and private returns.

## What breaks when paths meet

097 evaluated an alternative outgoing change d with a returned correction g and a quadratic cost. If J takes d to the changes in later calibrated forecasts in the current block, future savings are

    gᵀd − ½ ‖Jd‖²,     g = Jᵀ(y − p).

For an individual change this remains exact. But a part that waits and a part that travels can meet again at a subsequent site. Treating their future costs as independent ignores cross terms. A full global matrix would be quadratic in the entire population. Do not give it to the units.

One locally computable estimate uses a second return along the actual trajectory. Each forecast chooses an independent fair sign ε. Run the same reverse operation as on the residual, replacing the residual with ε. This gives a vector r = Jᵀε at the message. A unit can score the cost of any fixed proposed difference with (rᵀd)². This is a random projection with

    E[(rᵀd)²] = ‖Jd‖²
    Var[(rᵀd)²] = 2 (‖Jd‖⁴ − Σₖ (Jd)ₖ⁴).

Use independent probes for averages if needed. Exactness in expectation is only for fixed alternatives independent of the probe. Selecting the candidate with the best estimated saving introduces optimism. Correlated errors also remain when a probe is shared across many ticks. Assess selected moves with explicit interventions or a fresh measurement. This is a proposed transport of evidence, not a novelty claim for random projections. Keep gradients and diagnostic valuations distinct. If a scalar approximation works, prefer its lower cost. Do not let the valuation question take over the test of temporal learning.

## What would count

First make the useful past change while distance stays fixed. Keep an immediate prediction alive on the same ring. Avoid an architecture with a supplied bank enumerating correct delays except as an informed comparison. Compare the unchanged traveling system, a matched model with private storage and a simple fixed memory or history reader. Test temporal specificity by changing a past reading and measuring actual change at the consumer at neighboring delays. Separate sensitivity, loss and control of a downstream decision. Report what happens when a prior delay returns and when the decision involves more than forwarding. Include raw streams where possible without interpreting their order as innate temporal structure. Check if performance scales with the number of opportunities to wait. If apparent gains arise only from an extra readout, extra state or one fortuitous resonance, change direction.

The companion algebra check uses fixed random matrices and enumerates signs on a three-site, three-tick example. It checks the reverse calculation and shows where omitting cross terms fails. There is no learned model or outcome score.
