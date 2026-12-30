# Can one prediction tree account for the use of every reading by other sites?

29 December 2026. In 127 a second predictive network forecast the immediate cost of relying on the first. That policy could make subsequent predictions worse. Return to the architecture itself. Every site should be able to ask what would have happened to the other sites' next forecasts if its input had been left at the prediction. This is a counterfactual on inference. It does not measure the effect of updating weights, or a lifetime without that reading.

## One local computation for the exact finite effect

Use the single 122 tree of 127. At a bottom channel j the sensor produces an innovation d_j equal to the revealed reading less its clipped prior. An unrevealed reading produces zero. At the next tick, freeze the actual parameters, lagged inputs and decisions at issue time. In the unbounded physical forecast, before output clipping, the response to removing that innovation is exactly −d_j times the jth column of J, the linear input map of this forecast. This includes the most recent weights even if a release occurred. Holding the update fixed prevents causal claims about plasticity.

Suppose r is the difference between the true next reading and that unbounded forecast. Let O be all physical coordinates outside the bottom site of j. Error without minus error with that observation, on O, is

    V_j = 2 d_j (J[:,j]ᵀ r)_outside + d_j² ||J[O,j]||².

A derivative alone misses the second term. A well fitted model can give little first-order evidence at the solution. Strength alone misses the first term, including harmful reliance. J need never be stored. The orthonormal rows of each target projection make the squared term exactly local, with no sampling of directions.

For site s define W_s as the four-by-four current input block of its affine predictor multiplied by the live gain. Let L_s expand its four output coordinates to physical coordinates by the descending projections below s. Columns of L_s are orthonormal. Let H_s be the physical change from perturbing s's four inputs, holding all predictors below s unchanged. Let E_s insert the child's two output coordinates in the appropriate half of its parent's four inputs, A_s be the two-row upward observation projection and B_s the two-row target projection. Write F=E_s A_s. For parent p,

    H_s = L_s W_s + H_p F
    L_sᵀ H_p = B_sᵀ E_sᵀ D_p
    D_s = L_sᵀ H_s = W_s + C
    C = B_sᵀ E_sᵀ D_p F
    G_s = H_sᵀ H_s = W_sᵀ W_s + W_sᵀ C + Cᵀ W_s + Fᵀ G_p F.

At the root C and the final term are zero. Descend once. Only the appropriate two-by-two principal submatrices of D_p and G_p are sent. Values do not change within the 32-tick block of fixed gains, weights and maps. At a bottom site, the diagonal of G_s − D_sᵀ D_s gives the squared responses outside this site for all four channels. This part costs seven numbers per edge per block with symmetric packing of G.

For the other term, replace r_i by its observed value divided by that channel's actual conditional probability of inclusion, zero for missing readings. This is unbiased conditional on the entire history and physical outcomes before the fresh action draw. With one side of a pair chosen, the two terms are correlated. The calculation needs only their first moments. Ascend with b_s=L_sᵀ r using the B projections. Descend with

    h_s = H_sᵀ r = W_sᵀ b_s + Fᵀ h_p.

Subtract D_sᵀ b_s at the bottom. The result estimates the outside inner product. This adds two numbers each direction per edge per tick. No distant activity is shown directly, and no fully observed control teaches an acting learner. Ordered simultaneous deletions would have interaction terms. The sum over channels of individual deletions should not be interpreted as a joint effect.

## Decision

Each physical channel keeps a single eligibility value d and a running value of V on its own observations. At the next outcome update only if previously inspected. Inspect the channel with higher running value inside each pair with probability .75 as in 127. Update by moving 1/32 of the distance toward the returned value. Zero initialization, ties uniform. No second network, role labels, counterfactual simulations or observed task boundaries. Equivalent input code and budget to 127. Fixed affine linearization before clipping, projection geometry, short horizon, pairing, smoothing and exploration are all supplied. This is a controlled test of responsibility to other sites, not a claim that neighboring usefulness is always the right objective.
