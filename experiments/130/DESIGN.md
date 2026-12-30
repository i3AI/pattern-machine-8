# Make a proposed change to the rule into a new observation

A leaf i experiences a four-vector of last completed readings u and forecasts p for the next four readings y. Let b be its inspection mask. Its available innovation is r = b ⊙ (y − p). Keep all of 129's Duplex with Strength unmodified. For a temporary additional matrix A, before any final clipping, the gradient of half inspected squared error with respect to A at zero is −r uᵀ. No imputed value counts as evidence of an error. The average desired change over a 32-tick block is itself a new observation.

    Z = 2 mean(r uᵀ)    (one 4×4 per site)

Factor two sets units, not a correction for selection bias. Lay out all these observations in site, output, input order. A second ordinary 129 prediction population experiences this 4n-vector once per block. It issues a prediction of Z using its last observation and the normal history, projection, gain and learning rules. It sees all update entries. No second acquisition problem. Turn the prediction into A by dividing by two. Hold it for 32 ticks.

    correction d = A u
    issued prediction = clip(p + g d, −1, 1)
    g = clip(S / E, 0, 4) or 0 with no energy
    S ← .75 S + sum rᵀ d
    E ← .75 E + sum ||b ⊙ d||²

Each site estimates this last gain from earlier blocks only, with zero initial statistics. The same calibration applies to all proposals. The fit measures reliability on observed entries only, before final clipping. The decisive question is whether this also improves error on hidden observations. Access, imputation and ordinary learning use the original base forecast throughout. The intervention changes only what is predicted for the outside user. This isolates whether the higher process can be useful before closing a further feedback loop.

The second tree repeats the local computation of the first on a different sensory stream. No labels for situations, signs or roles, codebook of rules or explicit persistence assumption. Spatiotemporal geometry is supplied, including a block clock, multiplication as the interface and a slow unit for each group of four proposed changes. A linear predictor over changes can yield a nonlinear predictor over readings. Compare it against recent changes, uncompressed local fit, pooling, temporal displacement and raw summaries. The use of an error direction itself predates this test (123). The question is whether the same population can predict future changes elsewhere and make immediate physical use of them.

## Cost for one deployed proposal

The upper population adds 2n−1 sites on top of n/2−1, each with the same bounded forecasting, gain and two-sided projection state, activated once per 32 ticks. It stores one past update vector and history, no expanding bank. Each physical site needs one 16-number accumulator and one returned 16-number operation with two reliability totals. At most 16 multiplies each to accumulate and apply, plus gain and clipping per tick. A constant number of sweeps, linear in width and logarithmic tree depth per sweep. This is the deployed cost. Batch simulation stores full traces and uses extra populations as controls. The pooled baseline stores (4n)² weights. The private baseline uses 256 weights per physical site.
