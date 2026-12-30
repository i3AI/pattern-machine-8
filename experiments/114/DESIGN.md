# Dividing responsibility for a forecast

29 December 2026. Design before performance trials. In 108, extra objectives for predicting internal messages improved some internal forecasts and destroyed a sensor-level skill. In 113, an observation had to be treated both as a prediction target and as evidence others would use. Can the same dual role tell a unit what part of prediction to delegate while making the total objective immune to a misleading internal success?

## One pair

Two numbers arrive from the children as x. A site rotates the pair into a carrier u and a detail d. Its private, learned angle determines both. We start with a linear predictor to isolate the mechanism.

    u = cos(θ) x₀ + sin(θ) x₁
    d = −sin(θ) x₀ + cos(θ) x₁
    f = wᵀ x + b

Send u up. Keep f as the prediction of the NEXT d. The parent sees two carriers and repeats the same operation. The last pair has no parent. Use one affine prediction per coordinate there. Pass the upper forecast h for the next u down. Return Qᵀ(h,f) as the forecast of the next x. Nothing sees a new reading before its forecast is issued. One forward collection and one distribution, with no settling. The tree is supplied and balanced. All sites currently use the same external tick. This deliberately sets aside the 105 action path and the 113 placement search.

Given the next pair y, measured in the original basis, write U,D for its rotation by the same angle. The site's total error satisfies

    ‖y − Qᵀ(h,f)‖² = (U−h)² + (D−f)².

Count only the second term here. Charge the first term to the parent, where it is decomposed in turn. By induction the sum of private errors, with the two remaining errors at the root, equals the error of the issued sensor forecast. No extra internal targets or fitted decoding heads. A unit could still make its own question easy at someone else's expense. What cannot happen is a drop in the total charge for a fixed observation without an equal drop in physical error. This identity requires using the same basis for issuance and scoring. When learning, score the old prediction before changing the basis.

## A local update with two directions of evidence

Take negative half squared sensory loss as utility. Let g be the derivative of all ancestor utility with respect to this site's upward evidence u at the current tick, holding targets fixed. With e = D−f the complete local derivatives for a single prediction are

    ∂utility / ∂w = e x        ∂utility / ∂b = e
    ∂utility / ∂θ = h D − f U + g d
    ∂utility / ∂x = e w + g (cos θ, sin θ).

The last two numbers are the new g values for the children. At the root start with Wᵀ(y−p). No inspection of the parent's parameters is necessary. The derivative from changing a target is obtained from −(U−h) D + (D−f) U. The two target products cancel, leaving a comparison between downward predictions and observations. The g d term instead accounts for using the same rotation to transmit evidence. This is the actual derivative for infinitesimal rotations. It does not inherit the finite-exchange approximation of 113. All readings are revealed one tick later, making a delayed correction legal. For a set of consecutive forecasts with unchanged maps, sum these derivatives using only the appropriate incident pairs.

## An experiment that could fail despite the guarantee

Generate stationary Gaussian processes in orthogonal coordinates. Give sibling details at each spatial scale a different temporal law from the next scale. Couple the final two coordinates so that one half of the physical surface needs the other half for its forecast. In the stationary distribution each instantaneous sensor vector is standard normal whatever the hidden angles. Ordinary variance has no preferred direction. Time carries the information. A model knowing the angles can express this process. If a fitted tree uses the wrong subspace, arbitrary extra accuracy at a lower level cannot recover a cross-half prediction. Score the unchanged physical prediction in the true two-dimensional subspace, and intervene on its one cross-half path. A learned coordinate can differ by a sign without changing the forecast.

This is an architectural test, not a claim to have invented multiresolution prediction, orthogonal transforms or gradient descent. [Multiresolution forecasting](https://www.mdpi.com/2227-9717/9/10/1697) and [adaptive wavelet forecasting](https://arxiv.org/abs/2601.20409) already decompose and reconstruct signals across scales. The decision here concerns an online interface with fixed private state, exact division of a single error and enough local information to learn the partition itself. Require evidence that a more distant learner benefits, including comparisons with ordinary lag information and full prediction. Fitting the supplied family alone is insufficient to establish generality.
