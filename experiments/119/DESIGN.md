# Group signals that can use the same wire

29 December 2026. In 118 a unit selected the direction that best predicted what would happen elsewhere. The identity of the two inputs it had to choose between was supplied. Can the predictive relation also determine which observations should meet?

## What one wire discards

Suppose two readings have vectors of predictive effects a and b on an audience. A single weighted sum can express their common effect if the vectors are parallel, even if the two readings themselves are independent or have opposite signs in the computation. If the vectors are orthogonal, one effect will be lost. Write M with rows a and b. For a candidate unit vector w, minimizing the squared residual over an audience response d gives

    min_d ||M − w dᵀ||² = ||M||² − wᵀ M Mᵀ w.

Thus at best the unit discards the smaller eigenvalue of its two by two row Gram matrix. This measures loss of lag associations. Interpreting it as lost prediction assumes normalized decorrelated inputs with useful, distinct audience coordinates. Count a second term in reverse, for the two inputs' need for help. They have separate projection angles in the forecast. The same leading-direction logic as 116 now determines who should be grouped before choosing the actual direction. Unlike predicting similarity, substitutability can put two statistically independent measurements together.

## A local structural decision

Each parent of two pair units can choose between three partitions of its four grandchildren. Compute the sum of four small eigenvalues for each partition, one per proposed pair and direction. Keep the present partition unless the same alternative strictly wins on two successive 256-tick estimates. Only exchange one grandchild on each side. At the end of the 512 ticks all parents act on the old tree. No two parents edit the same edge. A branch carries its descendants with it, including any simultaneous edits within it. The tree stays balanced. A pair that receives new inputs keeps its old prediction coefficients, moments and one-tick history. Any resulting error is a cost of reorganization.

Use the tree's two top evidence coordinates X and two later top targets Y as the audience. For each scalar x at the input to a pair let y be the corresponding scalar at label time through the target map. Use four components in each direction

    offer = mean[ x(t) Y(t+1), x(t−1) Y(t+1) ]
    need  = mean[ y(t+1) X(t), y(t+1) X(t−1) ].

The two coordinates stay separate. The audience includes the reporting site. This allows comparison of different assignments relative to one common reference. A predictive echo, raw mean or poor top projection could dominate it. Lagged values start at zero, then follow the actual emitted values even across edits. Keep 118 Short unchanged for the forecasts and angle learning, including its disjoint exterior totals. No access to the audience at inference except through past learning. Temporal information alone could distinguish roles in 118, so test the primary mechanism when both effects are immediate.

The idealized comparison replaces offer and need by the projections of the actual source and target frames onto each input subtree using the current learned angles. It removes measurement noise and dependence on the two learned top maps while preserving losses already sustained inside the subtree. This is privileged information only in the structural comparison. Even with it, locally favorable choices can be globally inconsistent. If it fails while the correct initial ordering works, investigate the representational criterion or the locality of moves before proposing a more accurate estimator.

## Costs

The prediction route, one-step memory and training signals of 118 Short remain. The new structural channel broadcasts four scalars per edge per tick in training. Each child endpoint tracks one previous input and the two previous top inputs can be shared. Each accumulates sixteen products across the two windows, sends those sixteen numbers to the deciding parent at the boundary, and maintains its connection index. Three partitions times four two-row problems per half-window per meeting, up to one exchange per meeting. State and arithmetic remain linear in the number of sensors with logarithmic communication depth. The existing tree, hierarchy of meetings, physical ability to reconnect, global clock, rank and query coordinates are supplied. This cannot create an arbitrary network or learn its own depth.
