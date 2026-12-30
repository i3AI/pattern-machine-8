# Can a unit reuse an old computation by asking what it would have done for its neighbors?

Design note after 096, 29 December 2026. Before performance tests. The key assumption to challenge is that a learning signal is only for modifying parameters. An incoming correction might instead be a compact observation of what the rest of the population needs now. Use it to decide which of the unit's own past computations to bring back. No cue reversal operator, shared task address or named memory per domain.

## What a neighbor can say exactly

On the 096 trajectory suppose the outgoing message m is changed to m+d at a single site and tick. Later private observations are fixed. If every intervening gate depends on private evidence only and its parameters stay fixed within a learning block, every later forecast on that path is affine in d. For the half sum of squared forecast errors through the end of the block, the saving is exactly

    U(d) = gᵀ d − ½ dᵀ H d

where g is the correction already sent by 096 and H is positive semidefinite. The last tick has no successor within the block, so its incoming g and H from the future vanish. At a site with exposed scalar z, prediction p = a z + b, observed outcome y and matrix Q, write cᵀ for the local row acting on the incoming message, A for the forward rows acting on it. Then the site returns

    g_prev = c a (y − p) + Aᵀ g
    H_prev = a² c cᵀ + Aᵀ H A.

A candidate local map and calibration, given exactly the same inputs, would produce p′ and m′. Its complete saving is

    ½ [(y − p)² − (y − p′)²] + U(m′ − m).

This is ordinary propagation of a quadratic form. The potential contribution is how communicating this form could turn a large set of private historical alternatives into usable evidence for each unit without querying the population separately for every alternative. In width eight, 36 independent extra numbers travel back alongside eight corrections. This is expensive. For equal absolute downstream gains α, conservation gives H = α²(I − PᵀP), where P is the product of the remaining forward maps. Generally the largest eigenvalue is bounded by the greatest downstream squared gain. Even if the traffic proves worthwhile, a scalar approximation deserves comparison.

## Why local evidence could still fail

The identity holds for one deviation at a time. Differences in a new trajectory change other units' inputs. One path can revisit the same site after 16 ticks. Adding up predicted gains ignores these dependencies and ignores future parameter updates. Even two perfect unilateral forecasts of improvement can sum to a collective loss. For instance a missing unit of output can be repaired by either of two independent shifts of 1.5. Either alone cuts squared error from 1 to 0.25. Both together increase it to 4. The actual ring has nonlinear interactions between substitutions as well. Compare the estimated savings, the realized savings on a replay with simultaneous replacements and the next observations in the actual updated system. Only the latter are predictive performance.

## Choice to test

Keep the live 096 scatter update. Give every unit the same small bounded memory of its own former maps and calibrations, sampled independently of domain, transitions and loss. Ask whether a locally evaluated alternative can improve adaptation when a hidden regime recurs without sacrificing unaffected predictions. The comparison should include a private-only selector with exactly the same alternatives, a first-order selector without H, a cheaper isotropic cost, uninterrupted 096 learning, and a test of whether the proposed switches depend on the correct time and site of the return. Measure the first block before any evidence, subsequent early blocks and late predictions separately. Include changes of source and polarity independent of cue inversion. The aim is to learn whether a population can reassemble useful computations out of its private histories. If it cannot, diagnose whether local candidates lacked useful operations, the returning valuation failed, or simultaneous use destroyed their value. Do not add a shared context label to make the effect appear.
