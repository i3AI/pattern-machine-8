# Let a parent tell its children which moments belong together

29 December 2026. If a relationship reverses with a hidden situation, averaging over all situations can make a useful measurement disappear. In 123 the final reader learned such a reversal at 32 sensors and lost the information required to do so at 128. Changing only its response rule cannot undo that loss. Challenge the separation of a readout that knows about change and a feature learner that ignores it.

## Objective

For a candidate outgoing direction v, suppose M_b is a four by eight matrix measuring its association with remote outcomes in block b. One entry of vᵀ M_b is the weight update a hypothetical remote predictor could make using that signal. For target selection use the corresponding association of local residuals with remote evidence. Both are already computed in 122. Let z_b be the scalar state of this unit's parent before the block. Fit a constant plus one response proportional to z. Under squared error with a standardized context and whitened predictors, the expected explained energy proxy for v is

    ||vᵀ E M||² + ||vᵀ E[z M]||².

The first term is the original association. The second keeps a direction that has a predictable effect of different signs in different situations. Whiteness and independence can fail. This is a choice of objective to test, not an identity for the actual prediction gain. At each edge the pair of orthonormal rows maximizing the sum of estimated scores is the leading plane of a four by four symmetric matrix. Keep alignment to the previous coordinates as in 120. Do not change the reader, inference path or message widths.

For each 512-tick release divide the 16 blocks into alternating sets. Center and normalize the 16 context values to population variance one, setting a constant series to zero. Multiply each M by its normalized context and average separately in the two sets to obtain L and R. Add (L Rᵀ + R Lᵀ)/2 to the ordinary score matrix before the .75 discounted update. Keep the original two consecutive 256-tick halves for the ordinary term. This separates persistence of the mean from persistence conditional on the context. A simultaneous sign reversal of the teaching coordinate changes neither plane. Normalization uses the completed frame for future learning only. Nearby block measurements may be dependent. Cross multiplication need not provide an unbiased estimate.

## The message

A parent already computes s = U · G_previous in 123. U is its unit direction of recurring local weight change. G_previous is the actual immediately preceding block's input times projected base error in the parent's own coordinates. Send s down one edge when it becomes available, with no site labels, sign supervision or task markers. Infer the same way as 123 using all Mode proposals, including their known costs. Every unit can receive and produce the same message except at the ends of the tree. The scalar can include earlier contributions from its recipient. No current or future outcome goes into its definition. Keep the old disjoint exterior for the association itself. The loop between slowly changing evidence and slowly changing representations is intentional.

If only one state matters, broadcasting the top scalar could work even better. If the state has no relevance then breaking the timing should not matter. If no state is needed, associating adjacent short blocks may suffice. Compare all on the same inputs with their own continually adapting representations. Training adds one scalar per edge per 32 observations, 16 stored block measurements of two 4 by 8 arrays per site in this implementation, and small sums and products. Ordinary inference remains one up and one down traversal. Time and storage remain linear at fixed width. The top broadcast is passed through the same edges. The short comparator needs no context message. Nothing in the protocol learns the clock, graph or number of latent variables.

## Why masking by time matters

A constant measurement, even if strong, does not test conditional learning. Use a world with two relationships that reverse together without an average signed effect in expectation, and another with two independently reversing halves. Separate continued use from discovery under a new scramble. As in 123 evaluate the actual physical forecast, costs outside the affected directions and what still reaches the relevant consumer. Compare the performance when the moment labels are wrong to whether the transmitted context tracks the true changes, with the latter an evaluation only.
