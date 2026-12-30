# A request for a different neighbor

Candidate after 100, 29 December 2026. No empirical runs. This is a design note, not a registration.

## A possible reason for an edge to exist

Keep the Fold operator. It already receives a backward request for a change to each public input. Consider two occupied scalar wires. Let m and n be the actual signals sent during one completed block, arriving at different recipients. Let g and h be the negative derivatives of collective half squared error at those two input ports for the same deliveries. With only these four traces the endpoints can evaluate exchanging the signals. For independent proposed signs a,b in {−1,+1} the directional saving at the current configuration is

    S = Σ [g (a n − m) + h (b m − n)].

This is the slope toward the exchange, with the derivatives evaluated on the unmodified trajectory. It includes the contribution of arbitrarily many later recipients within that block through the existing reverse pass. It needs no graph search or private target at the sender. Signs can be chosen from two dot products. A local port could just as easily compare alternative delays with its own retained observations. Leave that for later. The first question is whether new partners can be learned at all.

## What this cannot tell us

At an accurate contact, the expected error derivative can be zero even when losing that contact would be disastrous. For example, if later forecasts equal the two messages and targets match the current assignment, the slope is exactly zero. The loss of exchanging independent fair signs is two units of half squared error per pair in expectation. A gradient is insufficient for protecting functioning connections.

Borrow the cheap curvature estimate from 099. Let u,v be estimated downstream squared sensitivities at the two ports. Price the exchange by subtracting

    ½ Σ [u (a n − m)² + v (b m − n)²].

The optimal signs now have the signs of the inner products of n with g + u m and of m with h + v n. In a single affine relay chain with scalar gains and separate outputs, exact squared gains give the **exact** exchange saving. In a learned graph, paths may rejoin, a Fold can change side, and changing contacts throughout a block can affect later messages. Thus this estimate is a proposal score, not a guarantee. Measure its consequences on future forecasts, including loss at unaffected sites. Compare with slope alone. Using a scalar cost from a receiver's averaged sensitivity is cheaper but less accurate than exact downstream curvature. No diagonal estimate will capture destructive or constructive interference in general.

## Avoiding a lookup solution

Propose disjoint contacts without knowing world structure. One candidate test retains three nearest-neighbor coordinates, four private coordinates and one replaceable directed coordinate in alternating layers of a ring. Limit replaceable contacts to crossing from even to odd sites. Keep odd-to-even routes local. Match even sources to even consumers by a hidden permutation with a remapping and return. Give each consumer a dependence on a sign two travel ticks in the past. Only one replaceable hop is available. The receiving relay's own next sign is independent. It has to do something useful for somebody else. This arrangement supplies relay opportunity and parity, not the partner permutation. Preserve a local prediction concurrently. Allow the same computation and communication at every site. Test distance, opportunity and cost against random permanent chords, scheduled random exchanges, direct one-hop relevance and the true permutation. An exchange control should match accepted counts without knowing their locations. A raw source is needed to measure harm or benefit beyond this graph. Increasing the number of possible contacts reduces trials per candidate at fixed practice. Report both fixed exposure and matched opportunities.

Charge comparison traffic. For example two recipients can trade the two current message traces for evaluation after the block, compute scores locally, then exchange scalar totals and chosen signs. There is one additional trace per recipient for this comparison even when no swap occurs. No new edge may teach, change the state or alter the measured forecasts before it is selected. A global scheduler that pairs ports is a supplied prior. The random comparison may use a common schedule but cannot count oracle contacts as a learned result. Record the chance that swap scores are driven only by repairing a negative sign. Check the causal value of disabling chosen chords without retraining and check whether intact gradients are needed for finding them or only for using them.
