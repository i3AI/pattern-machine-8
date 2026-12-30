# A local conservation test for long-range learning

Design note after 095, 29 December 2026. No run or empirical claim.

The distinction we need is between preserving alternatives and knowing which alternative matters. A bit can reach a distant reader without helping it. 095 also showed that when a local rule ignores its input, everything beyond it is unavailable for credit. Rather than enlarging the truth table, consider a unit that can spend incoming influence only by bringing it to an observation.

## A single computation

Give each unit a w-dimensional incoming message h and a private scalar x. Apply an orthogonal transformation Q to (x,h). Expose one coordinate z to the local forecast p = a z + b. Send the remaining coordinates m onward. The scale a and offset b are learned. Without calibration, energy conservation would force a population with unforecastable observations to emit overconfident predictions or accumulate energy. Q may depend on private evidence alone, e.g. one of two maps chosen by the sign of x. The same map is used for all alternative h at that instant. The construction assumes a directed path with one consumer and no feedback into the physical observations.

Write Q's last w columns as a row cᵀ above a square A. For two hypothetical incoming messages at a fixed private observation, their difference δ obeys

    ||A δ||² + (cᵀ δ)² = ||δ||².

The incoming difference can leave the passing message only in the exposed coordinate. For L links put P₀ = I, Pⱼ = Aⱼ Pⱼ₋₁. Set R's jth row to cⱼᵀ Pⱼ₋₁. Summing gives

    P_Lᵀ P_L + Rᵀ R = I.

At least max(0,w−L) independent incoming directions survive L steps with unit gain. This is a dimension bound on a subspace, not a guarantee for the relevant direction. For example if every unit diverts the first coordinate to its readout, no width can restore that coordinate at the next unit. If the exposing axis is independently uniform at every link in w+1 dimensions, the expected retained squared norm fraction is (w/(w+1))^L. This initialization calculation does not apply after the maps adapt or are reused along a path.

## Local correction and its limits

For half squared error, insert a(y−p) at the exposed coordinate and the next listener's returning correction in the others. Multiply by Qᵀ. Send its tail back to the predecessor. This is exactly the negative gradient for that input through the frozen chain, with the same norm accounting in reverse. Ordinary backpropagation still describes the calculation. Preserving influence is an explicit structural constraint, not evidence of new learning. At a local output v with correction e, the skew matrix e vᵀ − v eᵀ generates a rotation that moves v toward e. An orthogonal step can be taken by a Cayley transform of a sum of these matrices. The backward calculation must use the original Q. For a fixed block, stop corrections at the boundary and keep the actual forward state.

One critical caveat is that R measures exposed differences before calibration. If a = 0, information can be discarded into an unused forecast. Measure both the raw exposure and the calibrated change in loss. Holding out directions, changing who needs the signal, and measuring actual early return costs are stronger evidence than observing a conserved norm.

## What would change the decision

Compare with a fixed orthogonal system, independent narrower units with matched total width, a learned unconstrained mixer with comparable parameter count, a version with only immediate credit and a direct history predictor. Keep inference causal and measure performance across short and long paths on the same raw observations. Distinguish wider and deeper systems, holding exposure fixed. Look for retained short-range utility and gains from the matched earlier input over a counterfactual replacement. A score gain without dependence on distant observations would not establish long-range learning. A benefit on a specially aligned delay alone would not justify adopting it as a common unit.
