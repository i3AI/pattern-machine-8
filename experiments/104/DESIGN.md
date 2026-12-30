# What has to survive when a lesson arrives too late?

29 December 2026. Design calculation before trials.

A message is selected, in part, by what it leaves out. In 103 the correction for an omitted distinction could arrive after its record was discarded. Suppose a sender can predict a correction on a new example from previous examples instead of waiting for the true one. What should that prediction preserve?

[Jaderberg et al.](https://proceedings.mlr.press/v70/jaderberg17a.html) already proposed synthetic gradients for independent updates. [Czarnecki et al.](https://arxiv.org/abs/1703.00522) analyzed learning with them. We are interested in the difference between two notions of equivalence. Two experiences may produce indistinguishable messages today and require opposite changes to those same messages tomorrow. Predicting a conditional mean on the public wire can be exactly right and still lose the whole learning signal.

## A private distinction

Let x and z be independent fair signs, m = cos(θ)z + sin(θ)x, p = a m and y = a z + b x. Start at θ = 0 and a,b positive. The receiver has the optimal linear readout on the current message z. The returned request to the sender for half squared error is g = a(y−p) = ab x.

* The exact conditional mean given m is zero. The average request and the direction inferred from that predictor are zero.
* The derivative of the message with respect to θ equals x. The true expected update direction is E[g x] = ab. Keeping the component of the request along the direction of possible change retains all of this update.

This is an ordinary planar rotation inside Fold away from the folded coordinate. No noise or shortage of observations is required to produce the difference.

## A finite local summary

Write u for the nine inputs to the 100 operation, U and V for the two fixed rotations, s for the sign of the first component of Uu, D(s) for a diagonal matrix with first entry s and all others one. The output is V D(s) Uu. The outgoing public message is selected by a fixed matrix P. For arbitrary infinitesimal changes A and C in the two maps the immediate public change is

    dm = P [ C D(s) U + V D(s) A ] u .

Each component is a linear combination of the 18 numbers φ(u) = (u, s u). Using the positive branch at zero as in 100, this remains the update convention at the kink. On an observed batch form a matrix F with rows φ and G with rows the four public requests. Let Ĝ be the ordinary least-squares projection of G onto the columns of F. The normal equations give

    Fᵀ (G − Ĝ) = 0.

For every pair A,C, the sum of (g−ĝ) · dm vanishes. Thus even the unrestricted immediate map gradients contributed by these requests are preserved, hence also their rotation updates. On this batch one can discard the remaining variation in the requests without changing these particular gradients. This argument does not certify generalization to other batches, a moving basis, regularization, or the effect of those corrections through earlier retained inputs. It assumes both maps were fixed for the batch. Two separate nine-input regressions, one on each side of the plane, span the same functions. Neither an upper-level forecast nor a new role has been specified.

## Why the operation need not compose

Insert a relay that forwards z unchanged. All its other current inputs and its fold branch are independent of x. It receives ab x. The exact conditional expectation on the relay's entire current experience is zero. Projecting the requests at that relay preserves every one of its immediate gradients, all zero in expectation, but sends zero to the original sender. Directly returning the samples would transmit ab x and teach the original rotation. Equally, retaining state across a local clock boundary can hide earlier private evidence from the current basis. A correction that appears useless where it is received may be the sole teacher one more link away.

This counterexample distinguishes two design decisions. When a request is still available, let it continue upstream uncompressed. When it is late, test what can be reconstructed from local experience. Learning about late requests requires retaining enough information to match them to the right old events. Charge this memory and compare against using it simply to update the caller later. A regression on the public message and a capacity-matched private alternative test whether preserving directions of possible change matters. No reward for recovering a projected gradient if the existing consumer fails to gain. A failure to compose would be grounds to rethink the unit, not to increase regression size.
