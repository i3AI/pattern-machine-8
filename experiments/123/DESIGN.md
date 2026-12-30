# A temporary change to the rule as a local prediction

29 December 2026. The system has learned which spatial measurements matter. It still adapts to a change largely by refitting. Suppose that one component of the error at one time tells us how a *different* response will change later. How could we discover the variable behind those changes without naming either the components or their relation?

Keep the entire 122 Cascade population as an ongoing base. For a four-input unit let x be its current evidence, and let r be the residual of the complete issued base forecast, in that site's output coordinates. Send this residual up the same B projections used to teach corrections. The correction for a change of the current-input weights W is W x. The local observation

    G = mean over 32 (r xᵀ)

is the negative gradient of half the mean squared error with respect to W at zero. It is a measurement of how the rule would have to change. A slower process treats G itself as its sensory stream. Its unit vector u, reshaped as a 4 by 4 matrix U, maximizes

    E[(u · vec G_previous)(u · vec G_next)].

Use the leading direction of the symmetric lagged second moment. This measures repeated signed change along a common direction in weight space. It may also respond to persistent bias. Measure that alternative separately. With this direction held constant for a frame, the new state is the scalar s = u · vec G_previous. Forecast an additional g s U x, with g estimated from the actual subsequent saving for this site alone. Flipping both u and s leaves the physical response unchanged. A hidden change affecting several entries in opposite directions can thereby use observed error on one response to modify another in the opposite direction. The local objective needs no information about the identity or number of these relations.

The restriction is helpful only if the repeated direction carries useful future information. Fast uses G_previous directly as its weight change. Mean uses the unit's usual input-output association as U. It lets the whole relationship strengthen or weaken together. Fixed uses a random matrix. All have their own gain from the same evidence. If Mean suffices, a general change of strength explains the result. If Fast suffices there is no case here for a slower common direction.

## Why preserve a common base?

These are competing live corrections. They read the base error and have no effect on subsequent base learning. The error is projected upward once after the outcome. Consequently the base can be checked for identity with 122. All units use the identical rule. No second prediction about masked inputs, alternative learning history, retrospective feedback or recomputation of a forecast occurs in deployment. The corrections are added during the existing descent. All additions from the same level have disjoint supports. Different levels can overlap. An accurate estimate of a correction's value by itself can *overestimate* its value when several sites correct the same error. Measure the cost of this overlap, keep a top-only shortcut and report errors on all other directions.

This is a bounded second order extension of a predictive unit. Training stores a symmetric 16 by 16 matrix, the previous 16 increments and a current accumulator, a 16-entry direction and two calibration statistics plus frame sums. It adds a four by four product per prediction, a 16-coordinate inner product once per block and an eigensystem per 512 ticks. The implementation uses full symmetric storage and batches independent releases for efficiency. One extra two-number outcome message per upward edge for the complete base residual, no wider inference channel. Time and state scale linearly with site count at fixed width. The number of temporal levels, the averaging periods, an instantaneous linear change, and the single slow coordinate are supplied. The identity of the change and which rates move together are not.

## Intervention

Define two unit-norm physical coefficient matrices D_j = q_j p_jᵀ with orthogonal source and target pairs. Use signed q so that each normal coefficient is positive. Add a hypothetical unit change of D_j to the previous block's expected residual cross moment. At a site whose input and target maps are A and B from sensors to local coordinates, that changes the local observation by (B q_j)(A p_j)ᵀ. Since the correction is linear in the preceding observation, the induced coefficient along D_k is exactly

    T_kj = sum_i g_i <U_i, B_i D_k A_iᵀ> <U_i, B_i D_j A_iᵀ>.

Fast replaces the product of projections with the inner product between the projected changes themselves. T is symmetric. Take k different from j to measure a response to evidence in the other direction, without evidence of a change in the queried direction. This tests an intervention on a private statistic, not withholding real readings throughout the lifetime. Hold all pending maps, gains and weights fixed. Use frame-interior blocks so the same coordinate maps generated the statistic. Verify against explicit finite changes and physical predictions. For independent signs the cross coefficient should be small. In the opposite condition it should reverse, a direct challenge to one global gain. Actual improvement remains essential.
