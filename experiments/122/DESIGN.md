# Predict everything you can. Ask for the remaining correction.

29 December 2026. In 121 the tree correctly discovered that the bottom should speak when local structure appeared. But a bottom site was only allowed to predict two of its four coordinates. The other two still had to pass through a moving frame before being predicted. A raw pair outperformed the entire hierarchy on that task. Remove the requirement to surrender a direction just because it has been sent upward.

## One site

Keep the 120 aligned input map A and target map B, each two by four with orthonormal rows. There is no private detail frame. A site receives four pieces of current evidence x. It sends A x to its parent and uses x and one previous sample to predict four numbers f. Scale the proposal by the local 121 gain g, producing c = g f. On receiving two corrections h from above, send the prediction

    c + Bᵀ h

back to the children. The top site sets h to zero and otherwise works the same way. Every forecast exists before its target arrives. The total forecast still uses a single traversal up and down.

When the label y arrives, measure f against y and update the local gain and forecast statistics. At the bottom y is the real sensor reading. Further up, y is the pair of residual messages from both children. Save e = y − c, using the proposal actually issued at this time, and transmit B e as the parent’s label. Do this before changing any maps or gains. This separates the stream of observations from the stream of unsolved prediction errors. The observation at t+1 cannot be consulted to make a prediction at t.

## A local ledger despite overlapping corrections

For any h,

    ||y||² − ||y − c − Bᵀh||²
       = (2 cᵀ y − ||c||²) + (2 hᵀ B(y−c) − ||h||²).

The first term is the private gain computed in 121. Because B has orthonormal rows, the second is precisely the gain of the upper forecast for the new target B e. Concatenating the labels of two child units adds their squared norms. Induction up the tree gives an exact sum of ordered contributions to the total physical improvement against zero. There is no need to exclude a forecast dimension from an earlier level. Setting all predictions from a given level and above to zero removes the sum of that suffix of contributions. Removing only one intermediate term while leaving its ancestors in the prediction introduces cross terms. The ordered ledger should not be interpreted as a set of individual causal deletion effects.

This identity is for issued predictions with unchanged frame maps. Training the bottom predictor to do its best locally can still conflict with what the upper system learns. In particular a lower estimate that chases noise will present a difficult learning problem to its parent. The gain is measured against the incoming target, independent of how well later corrections work. There is no retrospective recalibration of the current prediction.

## What should a site offer?

Keep the 120 disjoint exterior procedure, which sums evidence and later labels separately. Use the two input coordinates of the final pair from each side for the exterior evidence. Use the four incoming labels of the final pair for the other exterior. These labels now carry projected residuals. At every nonfinal site correlate x and previous x with the external residual label, and e with external x and its previous value. Estimate both planes with 120’s cross-window estimator and align their two-row bases to previous frames. Thus outgoing evidence can be selected for its relation to what remains unpredictable elsewhere. The same information used to choose what to predict also supplies the target for predicting it.

This costs two additional forecast rows and removes the need for two retained detail axes at each ordinary site. 121 needed 24 map coefficients and 18 local prediction coefficients. Here the analogous counts are 16 and 36. Additional vector arithmetic is local. Message width, history, traversal count, gains and angular update schedule are unchanged. Measurement maps still require two four by four symmetric eigensystems and now two small alignment problems per release. The top is a boundary condition, the tree and temporal supports are supplied.

## Why simultaneous demands?

Scattered predictive signals alone reward the top. Independent patches alone reward the bottom. A population can get through those visits by switching between two incompatible approximations. In the new setting every sensor is partially predictable locally, and two distributed effects require a further correction across the scrambled array. A successful parent should measurably improve on the issued bottom prediction while leaving the rest of the forecast useful. A direct sum of specialist outputs might accomplish the same thing. Compare a single global correction trained on the very same bottom residuals and outer features. That is a strong shortcut without a hierarchy of successive corrections. It uses the learned maps, so does not test whether those maps could have been learned without intermediate sites.

## Recheck before registration

PM7 800 has since demonstrated a new planning use for its trained camera using external search. There the true motion law permits an advantage over greedy. This reinforces the need to establish comparable headroom for a second computation. The mixed law below has an analytically measurable component left for the upper predictor. The comparison with Bridge tests the simpler account that one additional operation would suffice. No later findings were available in Eikonal or PM6.
