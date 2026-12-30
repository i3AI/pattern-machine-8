# Changing what a message carries while preserving how to read it

29 December 2026. A limitation of 119 is algebraic. In a physical patch that contributes to two independent future outcomes, every one-number linear message has a null direction in their two-dimensional span. Moving the sensors to make the span one-dimensional is one escape. Another is to let the same units carry an entire subspace. Then they face an ambiguity that sign continuity cannot address.

## One local interface

A unit receives four numbers x from two children. At the bottom treat pairs of physical readings as children. Send A x up, where A has two orthonormal rows. At the next observation the children send four corresponding target numbers y. Use an orthogonal four-row frame with upper block B and lower block D. Give B y to the parent for learning. Locally predict D y with f from x, its preceding emitted values and a bias. Earlier, when f was issued, a forecast h of B y came from the parent. Pass Bᵀh + Dᵀf down. At the final pair forecast all four entries directly. As in 114 the squared physical error is exactly the sum of the local detail errors and the final four errors. The two input and target frames have distinct roles. The unused complement of A carries no inference signal.

## Choose the subspaces

Use the four final input coordinates X and their target counterparts Y as the measurement audience. For each subtree omit its projected contribution from each total as in 116. Start from the identity for the top four-vector, with zero exterior. For a parent output A₀x₀ + A₁x₁ and a matrix P mapping this output to the top four-vector, child zero inherits path P A₀ and exterior e + P A₁ x₁. Similarly on the other side and on the target path using B. Use actual preceding exteriors when a map changes. At each site form the two four by eight matrices of sample means

    M = mean of [ x Youtᵀ, previous(x) Youtᵀ ]
    N = mean of [ y Xoutᵀ, y previous(Xout)ᵀ ].

Estimate predictive association by the average of the two cross products of successive half-window estimates of each matrix and their transposes, then accumulate with exponential decay as in 118. Take the top two eigenvectors of the first symmetric matrix for A and of the second for B. The bottom two of the second supply D. All measurements affect future learning only. A direction may be worth transmitting at either of two times. No site receives sensor order, group labels, rank of the process or delay.

## The freedom inside the answer

Let R be an old two-row frame and U an orthonormal basis for a newly selected plane. Every O U for orthogonal O is equally good under the association objective. The least disruptive choice solves

    minimize ||O U − R||² over O orthogonal.

For centered isotropic local inputs this is exactly the expected squared change in message values. Expanding the square leaves a trace maximization. If R Uᵀ = L Σ Vᵀ, use O = L Vᵀ, including reflections. Apply independently to A, B and D. This rotates no forecast weights and gives no protection against the actual loss of a direction. When the plane stays the same, even an arbitrarily rotated basis returns to the old frame. With equal eigenvalues inside a plane a sign-only ordered basis can still change discontinuously. This rule handles continuity locally. It makes no guarantee about the accumulated drift of a long path or return after a closed loop of changing planes.

This is ordinary orthogonal alignment. The scientific issue is whether preserving this freedom locally makes collective computation feasible as every unit continuously relearns its evidence and goals. A win against a deliberately rotated frame alone does not establish that.

## What can change the decision?

If all two-wire methods win over one wire, attribute the gain to capacity or the changed learning interface. If alignment improves actual error over ordered eigenvectors with matched signs, compare it with doing the best signed permutation and with the immediate intervention. If only the supplied ordering works, abandon width two as sufficient under this learning rule. If the effect vanishes as soon as more than two directions matter, bound the claim accordingly. The test is about learning and continued use of a shared representation. It does not demonstrate new action, autonomous rank selection or general time discovery.
