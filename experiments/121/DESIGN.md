# Who should contribute to the prediction?

29 December 2026. In 120 the same two-dimensional messages supported useful forecasts in scrambled worlds, yet at 128 sensors the entire learner lost to silence. Summed over the surface on A it saved .668 in two meaningful directions and lost 2.380 elsewhere. Excess error in the complement per dimension was roughly constant (.019) from 8 through 128. A fixed tax on every direction eventually consumes the entire gain when useful effects are sparse. Growth in processing power can make the collective forecast worse.

## A local measure of value to everyone

Suppose at site i the unscaled proposal is f_i, its later label is y_i and one scalar g_i sets its contribution to the returned forecast. This label is the private detail target D y in 120, or the direct four-number label at the top. The full sensor prediction is the orthogonal synthesis of these contributions. The total reduction in squared sensory error against zero is exactly

    sum_i [ 2 g_i f_iᵀ y_i − g_i² f_iᵀ f_i ].

Each term is both the value of adding just this contribution to silence and the cost of deleting it in the presence of all others. There is no need to rerun a reader or tell the sender what the other units predicted. This equality requires disjoint, orthogonal output subspaces and a common synthesis map for forecast and label at that tick. It has no automatic analogue for redundant predictions. No assumption about independent inputs, Gaussianity or independence of the terms is needed.

The same local objective can choose a continuous strength. Maintain exponentially discounted sums C of fᵀy and V of fᵀf, scored only after y arrives. Issue the next forecast with g = clip(C/V,0,1), initially zero, treating a zero denominator as silence. This maximizes past discounted utility over the allowed interval. It is ordinary scalar regression. The architectural hypothesis is that a single such decision repeated across changing private bases allocates influence efficiently, even though no unit knows which level or sensor is useful. Unlike a confidence-weighted average, there is no shared normalization or competition for a fixed sum.

The unscaled proposals continue learning exactly as in 120. This separates learning a possible useful skill from deciding when other units should rely on it. It does not save the computation of generating a proposal. Each site makes just two additional running sums and one division per update, dot products of two numbers (four at the top), and a gain applied to its own forecast before synthesis. The site has access to both the issued proposal and the later observation. No change in the evidence, private history or exterior measurement routes. No updates from hidden directions, specialist forecasts or held-out scores.

## What would count as emergent organization?

A zero gain everywhere can improve a weak population. A rule hardwired to the last site can handle a world with only distant effects. Even one gain per depth might be sufficient. Require that the entire array beats silence and pooled credit with useful effects still expressed. Then move the source of predictive structure from distant relationships to a subset of locally persistent readings, swap the subset, and return to distant demand. Ask whether the same scalar rule changes which units are effective within a level, sufficiently to outdo a rule that can choose whole levels. Raw text and ink remain checks on transfer. Do not infer a general theory of confidence or biological gating from scalar calibration.
