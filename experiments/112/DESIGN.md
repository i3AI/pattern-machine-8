# One observation has two jobs

Design, 29 December 2026, before performance trials. PM8 101 changed a wire while keeping both the sensory and onward paths in place. 105 returned a derivative to a private reading to choose an action. Here a sensor can move, taking every role with it. No sensor is assigned to be a teacher, a relay or a listener.

## A vote for location

Write X for one block of observations in site order. P is the array of forecasts indexed by the time of their target. In a block of 64 forecasts consider exchanging the interior 63 readings of two sites. Hold the starting state, endpoints and parameters fixed. For any permutation of those readings at each tick, the sum of squared targets is constant. The part of negative half squared error that can change is therefore

    V = Σ (P X − P²/2).

Include the final prediction in V with its unchanged target. A perturbation dX moves evidence into the computation and ALSO moves what the unit has to predict. With R the ordinary negative error derivative returned to the input while detaching its role as target,

    dV = ⟨P, dX⟩ + ⟨X−P, dP⟩ = ⟨P + R, dX⟩.

For two sites i and j add the dot products of P_i + R_i with X_j − X_i and P_j + R_j with X_i − X_j. Both use existing trajectories. The two votes are in the same units. If their sum is positive the sites exchange sensors for the next block. The map, calibration, retained state and pending messages stay with the site. No adaptation rate for placement. A site needs one extra block trace of its private scalar request, and the two sites can exchange their 63 readings and a subtotal each. The comparison is over the completed past only. Both endpoints remain omitted even if an earlier forecast is available.

## Why the distinction matters

Taking the gradient of the unmodified loss with respect to a continuously mixed target adds a term −X. For an exchange dX this gives an artificial bonus ‖dX‖²/2 even if P is identically zero. Removing the constant over permutations avoids a preference for movement caused by the interpolation alone. When P is fixed throughout a change of target, the forecast vote alone is exact. If two candidate sites have zero forecast and one supplies evidence for a third site's later forecast, only the request can discriminate between them.

For an actual finite swap with forecast change ΔP, the discrepancy from this linear score is

    ⟨X−P, ΔP−J dX⟩ + ⟨dX, ΔP⟩ − ‖ΔP‖²/2.

The middle term can matter even within a single linear region. Thus a vote can be wrong on the same data, let alone after a parameter update on new data. Worse, a readout already fitted to a stream can resist any move. An accurate map of foreign sensors may never bootstrap. A whole network arranged by local benefit can settle into short fragments. Score adjacent physical relations as an explanation, and judge the organization by predictions on future observations. No optimality or novelty claim for sorting or for the derivative itself.

## What remains supplied

We retain a directed nearest-neighbor substrate, one scalar per site, periodic signed credit over 64 ticks, a common clock, and an external schedule that permits two sites anywhere in the system to negotiate. We test the discovery of an assignment to this substrate. There is no claim of learning the substrate, continuous topological deformation, unrestricted wiring or emergence of a hierarchy.
