# Can a prediction run backward to protect a useful source?

Design after 112, before new performance trials. In 112 most newly correct neighbors at the larger size separated. We cannot tell from their duration whether moving broke learning or weak learning encouraged movement. We can derive a reason an update rule might make destructive structural choices even with perfect weights.

## Two ways to return a signal

On a completed 64-tick block hold the initial recurrent state and all maps fixed. Stack forecasts p, next readings y and private input readings x. Interior readings play both roles. Write J for the derivative of p with respect to x. A candidate swap of two sensors changes x by d and y by e, the same difference shifted by one origin. Endpoints are unchanged. A local unit already computes the component of Jᵀ(y−p) at its input. This is correct for changing the model. For deciding which evidence belongs there, compare

    Error      pᵀe + (y−p)ᵀJd
    Outcome    pᵀe + yᵀJd.

Both expressions can be summed by the two sites alone, using the existing reverse path and the candidate's earlier readings. The new vote is equivalent to sending p forward as a prediction and Jᵀy backward as a reconstruction of past evidence from later outcomes. This is a score, not necessarily a calibrated estimate. Both use the unchanged residual for weight updates. The second quantity needs another transpose sweep and another four numbers back per transmitted link per tick. It does not require another forward computation, a target model or an archive.

## A finite change that breaks the error rule

For a fixed linear map p=Ax+b on exchangeable standardized evidence, suppose a swap preserves the joint input second moment and mean, including its cross moments with b. Then expected squared forecast energy is invariant. For Δp=Ad,

    E[pᵀAd] = − E[‖Ad‖²]/2.

The term −pᵀAd in Error gives a positive expected inducement to move even though expected output energy cannot improve from that permutation. The term pays most for moving inputs the model already uses. The expected improvement in negative half squared loss is exactly E[pᵀe + yᵀAd + eᵀAd]. Outcome drops only the interaction eᵀAd in this case. It is exact in expectation when the two sites' changed inputs affect only other forecasts. Nonlinear folds, temporal dependency or simultaneous interactions at the moved sites invalidate this sufficiency argument. Test these limits. White inputs here mean the inputs to a fixed linear forecast with the stated invariance, not all private histories of 112, where motion creates delayed correlation.

For a one-way example let independent unit-variance x and z compete to predict y=x. Both of their own forecasts are zero. The current prediction at the downstream site is x. Moving z into x's place has expected utility change −1. Error gives exactly zero for every trial and Outcome has mean −1. If y is instead independent and the weights are stale, expected utility change is zero, Error gives +1 and Outcome zero in expectation. If the map is equally good for both, small residuals alone cannot establish that a switch is safe.

## What could falsify this account?

Even a correct transfer of predictive evidence can turn into inertia. A learner freezing arbitrary pairs can have a high survival fraction. Require retention of correct pairs beyond a count-matched control, predictive savings and new learning when the old arrangement is reversed. A decrease in all movement alone is insufficient. The separate question of whether the second pass is necessary calls for an equal-cost control that seeds the return with the prediction rather than the actual outcome. This isolates protection by sensitivity alone. A shifted-outcome control breaks credit while keeping a comparable second pass. An informed association detector is still an important baseline. Inspect the finite change in the scores on held blocks before explaining any effect as cancellation of the energy bias.
