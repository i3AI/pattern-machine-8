# A prediction changes the value of looking

29 December 2026. A unit that predicts how a neighbor will use an observation can tell the observer how much its next innovation might matter. This tests whether the same correction can serve two purposes without learning a separate policy.

Use 130 at both scales with 129's learned two-sided projections. At a site let D be the four by four local block of the fast raw response J to its last input. G is the diagonal block of JᵀJ. The downward recursion in [128](../128/DESIGN.md) computes both exactly in linear work. The slower copy predicts the next local error times input, a 4 by 4 array P. With past calibration g the local additive change is A=gP/2. The current fast output is clip(clip(p)+Ax) and unobserved readings are filled with clip(p) as in 130. Neither scale can see the result of a candidate inspection in advance.

For input j let v be the recent mean squared inspected deviation from the fast imputation. Bid

    v_j ( G_jj − ||D[:,j]||² + ||D[:,j] + A[:,j]||² ).

This is expected squared change in **all** next forecasts from revealing that innovation under current parameters and a linear response before clipping. Negative outside roundoff is clamped to zero. No residual reward, alternate forecast, enumeration or supervision. Initialize v=1 and update 1/32 toward the measured square on inspection. Each competing pair gives the greater bid probability .75, ties .5. Use current sensitivities even on the last tick of a 32-tick block, where tomorrow's weights and changes are unknown. The test can fail through timing, clipping, self-confirming selection, or simply because changing the forecast does not improve it. The bid is a hypothesis about value, not an error difference.

All policies learn through their own masks. Every policy predicts with the slow change, so measured differences come from decisions and their consequences. Score the underlying fast forecast on the same trajectories too. Computing G,D costs seven numbers per tree edge per 32 ticks with symmetric packing. Application needs four squared column lengths per site plus four private variance estimates. Additional work and state are linear in sensor count. Retain the two clocks, masking, site boundaries, paired budget, exploration, choice of temporal statistic and gains. No learned action model, arbitrary camera motion or endogenous topology claim.
