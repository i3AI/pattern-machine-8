# What should one unit ask another to predict?

29 December 2026. In 134, a third copy's poorer estimate of an update still improved real predictions. Consider a change of teaching rule. A site can tell its neighbor how it would change the *operation* that neighbor supplied, using the actual inputs it saw. No extra fitting stage or assumption about what the four coordinates represent.

## Local objective

One middle site sees four entries of a proposed lower change Z. Call its four previous inputs x and its current innovation r = Z − P, where P is the ordinary middle forecast. An upper site supplies a 4 by 4 map F for predicting r from x. It does this before the next set of 32 pairs (x,r). Define the simple local objective as mean squared error of r − F x over those pairs. This is the residual before the downstream gain, clipping or the second descent to physical sensors. It does not differentiate through any later gain or weight update.

Compute two statistics at the receiver

    Q = mean(r xᵀ)
    C = mean(x xᵀ)

For estimating a raw update in 134, Q itself was the lesson. For a unit that proposes an operation, one local step on the objective gives a different lesson

    Use = F + (Q − F C) / trace(C).

The trace bounds every eigenvalue of C. This normalizes the step without inverting a noisy matrix. When all x vanish, the lesson is F. Every vector v perpendicular to all inputs satisfies Use v = F v. An unused direction receives no correction from this local teacher. Shared parameters and other learning still can change it. This is a normalized local regression step, not an assertion of novelty for regression. The architectural question is whether the child can train a parent that predicts how to change its own predictor, retaining useful behavior through two further applications of the message.

## Separating possible explanations

Use the same normalized upper observation M = 4Q / trace(C), or zero at zero trace, for every new learned comparison. Keep this bottom-up observation separate from the target used to train an upper output. Compare the true lesson against

    Round = F + (Q − F trace(C)/4) / trace(C)
    Direct = M
    Wrong = F + (Q − F C′) / trace(C)

Round is exactly the same step for isotropic inputs. Wrong rotates C by one coordinate on both axes without changing Q. Direct tests simple normalization and a full move. At zero trace use F for Round and Wrong. Only a child's teaching target changes among Use, Round and Wrong. The upper predictor always observes M as its next input. The new teacher requires a symmetric four by four moment (ten scalars), a local matrix product and a return of 16 numbers per site per upper step. No global error, choice labels, rollouts or privileged hidden changes.

Keep the live 133 trajectory, 134 tree sizes and two calibrated descents, including the half factor. F is also evaluated outside the fitted gains. A successful local residual lesson need not help physical sensors. That distinction determines whether it is worth propagating farther.
