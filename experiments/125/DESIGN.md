# Transfer the rule a peer has learned

29 December 2026. PM8 can use another site's evidence. A different question is whether it can use another site's experience *without seeing that evidence*. If several sites encounter variations of the same problem there should be more to learn from as the population grows. If some sites encounter unrelated problems then compulsory sharing should have a cost.

## One operation

Use the continuing 123 tree. No extra conditioning of the spatial update from 124. Each site still forecasts a four-coordinate label from four inputs, their previous values and a constant. The incoming label y is the actual observation at the bottom and the residual label of 122 higher up. At the start of a 32-observation learning block a random peer at the same level offers its current 4 by 9 forecast matrix V. Freeze this copy and the receiver's own starting matrix W for the block. For local features h compare

    f = W h
    d = (V − W) h.

The forecast actually issued uses the original local computation (including the 123 gains and temporary changes). No peer observations, gains, frame maps or temporary state are imported. After the receiver learns y, it accumulates two scalars d · (y − f) and d · d. At the release, beside its normal update, it performs

    a = clip(sum d · (y − f) / sum d · d, 0, 1/2)
    W_new = W + usual clipped gradient update + a (V − W).

If the denominator is zero, take zero. This is the constrained minimizer of the sampled local error before the normal update. The half cap limits a reciprocal exchange to averaging and prevents two simultaneous acceptances from swapping the roles. This local objective is a proxy. Neither future success nor global improvement follows from the fit on this block. Changes become visible on the next block. All offers precede the outcomes used for evaluation. The test is whether using the rule learned elsewhere yields *new* good forecasts.

This deliberately reuses the same two-term estimate of usefulness used to scale forecasts in 121. A message can be an immediate proposed reading, a change in the rule or an offer to change how the next rule is learned. Distinguish an effect of selecting the right offer from mere contraction of all weights and from transfer of offsets alone. At any layer the meaning of another site's coordinates can differ. Nothing aligns them between peers. A useful result confined to physical channels would leave higher-level transfer open.

## Costs and supplied structure

One random perfect matching inside every nontrivial level, resampled every block. The final site has no partner. This gives a global contact sampler at each scale and a common clock. Constant extra traffic per site per block (36 real coefficients), a second affine evaluation per tick, two sums and one extra matrix copy, no stored examples. Work and state remain linear in the number of sites at fixed unit size. A pooled alternative uses reduction and broadcast within each level. It sees no raw observations directly. It has immediate access to every matrix at its own level.

Physical groups of four are supplied. All channels use the same numerical encoding and clock. The repeated structure in the mixed visits comes from independent sections of actual recordings in a common file format. A byte reader has the same bit ordering in each lane and pixel lanes use the same raster order. Prose and code share a format and could profitably borrow from one another. Neither text nor images are labeled for learning. These are limited sources. Blocks from one book are not independent books. No inference about semantic understanding or transfer between arbitrary coordinate systems is possible.
