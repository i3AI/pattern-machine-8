# A unit can exchange the present with its own past

29 December 2026. Design following 116. No performance trials yet.

The 116 hierarchy can discover distant uses for a present signal. The time when evidence has that use is still supplied by every unit's one-step interface. Keep forecasting the next sensor vector. Let how long an observation takes to influence that forecast be learned.

## From a spatial choice to a temporal choice

A nonroot site receives x = (x₀,x₁) from its two children. Let a be its unit input direction, b its separately learned output direction, and b⊥ the perpendicular. Its private affine prediction of b⊥ᵀ y from x is unchanged. Its outgoing value now has a choice. Write u = aᵀ x and let h be a number retained from the preceding tick. Start h at zero. With c = cos φ, s = sin φ,

    z = c u + s h
    h' = s u − c h.

Send z upward and retain h'. A site can transmit immediately with φ = 0, wait one tick with φ = π/2, or transmit a mixture at intermediate angles. Inference costs one additional scalar of private state. The target bᵀ y travels up separately after y arrives. Synthesis is unchanged so the sensory error identity is unaffected. There is no role for an imaginary future observation. The extra state lives only on the evidence path.

There is an exact constraint, even as the angles change.

    Σ z_t² + h_T² = Σ u_t² + h_0².

This prevents increasing raw transmitted energy simply to inflate an association score. It does not ensure that useful evidence is preserved at the right time. At a constant angle the impulse response is c now and s²(−c)^(k−1) at lag k ≥ 1. For |c| < 1 the sum of k times the squared impulse response is exactly one. Thus the mean delay by energy cannot move freely with the angle. The unit can alter the relative strengths of early and late taps, including a strict bypass at s = 0. A pure delay longer than one needs more than one such site. Report this restriction even if performance improves.

## What tells the angle to turn?

Use the same measurement that taught spatial choices in 116. Let S be the exterior projection of next targets. Seek high squared lag association between z and S. Holding the received streams and other units' parameter histories fixed, track the effect of adding the same small offset to all earlier φ at this site. A scalar trace r starting at zero suffices.

    D = −s u + c h + s r
    r' = c u + s h − c r

Here D is the derivative of z and r' that of h'. Score before updating the traces, with h and r on the right referring to the old values. With two consecutive 256-origin averages Mᵢ = meanᵢ(z S) and Lᵢ = meanᵢ(D S), the derivative of M₁M₂/2 is (L₁ M₂ + M₁ L₂)/2. No parent gradient, delay labels, stored sequence or rolling simulation. This derivative treats the sequence of angles as independently specified and shifts all equally. It is not a derivative through the learning algorithm.

A second private scalar rₐ tracks the analogous perturbation of the spatial angle θ with uθ = (−sin θ, cos θ)ᵀ x.

    Dₐ = c uθ + s rₐ
    rₐ' = s uθ − c rₐ.

For learning a from the two-vector lag rule use z a + Dₐ a⊥ as the local eligibility vector. At a constant spatial angle this is exactly the current two-input vector filtered componentwise through the same temporal rotation, starting from zero. With changing maps it is an eligibility approximation. It reduces to x on a bypass. Test the two derivatives independently, including across angle changes.

## Causal exterior measurement

Integrating time raises a problem. A parent's private state may contain older signals from this very child. Subtracting today's direct contribution from a recurrent total can still leave the site's own history. Do not use this as exterior evidence.

Instead pass down a sum built exclusively from disjoint sibling subtrees. Start with e = 0 and p = 1 at the virtual sum of the two final inputs. If a parent's spatial weights are a₀,a₁ and z₀,z₁ are the children's transmitted scalars, give child 0 the exterior e + p a₁ z₁ with coefficient p a₀, and vice versa. Do not add the parent's h here. Different exterior contributions have passed through different amounts of temporal filtering. None has passed through a recurrent mixture containing the receiving subtree. This excludes direct observations and their stored mixtures, not information acquired via earlier learning. The exterior of next targets follows 116 exactly, since the target path has no temporal rotation. The evidence measurement coincides with 116 under bypass. Keep the 116 angular rule on the output side.

## Failure that would matter

The same signal may be needed both immediately and later. A scalar unit constrained to preserve energy may lack the ability to make that choice independently. It may also settle on too much lag when everyone else is simultaneously retaining information. Compare the unchanged 116, fixed mixed angles, a fixed delay allocation of equal state cost, and privileged timing. A successful control that merely waits the planted number of ticks is evidence about feasibility. For a general temporal mechanism require the learned system to use its state at the moments when it helps, preserve nearby forecasts, recover when the direction of the delay changes, and show what the same continuous history does on raw inputs. Avoid equating arbitrary phase shifts or a fitted angle distribution with emergent temporal abstraction.
