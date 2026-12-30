# How to ask a question before a route works

29 December 2026. Proposed mechanism before trials.

A subtree receives a pair of scalars x from its children and later a target pair y. This is the same interface as 115. To decide what to send upward, ask which component of x predicts outcomes *outside* the subtree. To decide where to receive help, ask which component of y can be predicted from earlier evidence outside. Private lag moments cannot answer those questions in general. Nor can a chain of already successful predictors be presumed.

## Temporary measurement

Let X and Y be the current and next raw readings outside this subtree. Define the two rectangular lag moments

    A = E[x Yᵀ],    B = E[y Xᵀ].

For unit covariance the directions maximizing unnormalized external lag strength are leading eigenvectors of AAᵀ and BBᵀ. The first serves as 115's upward input direction and the second as its upward target and downward synthesis direction. Nothing changes in the actual forecast and loss. Outside the white process, means and variances can dominate this statistic. Even in a white process lag strength need not give a causal interpretation or indicate benefit conditional on the receiver's existing predictor.

Draw one independent fair sign per sensor. With the same signs r held for an interval, accumulate the two-vectors

    g = E[x (rᵀ Y)],    h = E[y (rᵀ X)].

Over random signs, E[g gᵀ] = AAᵀ and E[h hᵀ] = BBᵀ. This is a population statement with the directions of the children held fixed. Only one projected number for current evidence and one for later target are needed. Measuring the outside of every subtree does not require an all-pairs channel. A leaf sends its signed reading up. Every unit adds its two partial sums. Returning the total from outside a parent, plus the other child's subtotal, gives the exterior for each child in a single downward pass. The root starts with zero. This is an additional route available to every learner during training. No exterior measurement is allowed to enter the current forecast.

## Avoid learning noise energy

For each projection take two consecutive windows. Form the symmetric outer product of the first and second estimates, (g₁g₂ᵀ + g₂g₁ᵀ)/2, and likewise for h. Use the leading directions of the exponentially averaged matrices. Under independent windows with a fixed representation these are unbiased estimates of the population matrices. A continuous time series only approximates this independence. Child maps remain fixed within each double window. No centering, clipping of moment matrices or assumption that finite estimates are positive. Charge four running two-vectors and two symmetric matrices per site apart from maps and route working scalars.

## The scale question

For independent standard Gaussian surroundings of dimension m, a sign sum has variance m. An empirical coordinate of g from L independent samples has variance m/L under independence of local and exterior readings. Splitting windows removes diagonal noise bias but cannot remove its variance. A different obstruction arises if only a single distributed direction spans two halves of a world with n sensors. In the balanced case the squared signal in a two-sensor patch is proportional to 1/n. A typical random measurement then needs L of order n² to hold its signal-to-noise ratio fixed. A single well-directed probe with unit norm can instead have noise of order one and require L of order n. A random unit-norm probe alone reduces signal and noise equally. These are scaling arguments for the local estimator on a specified process, not bounds for all distributed learners.

## Competing mechanism

Can a route become its own measuring device? Use the two actual top input coordinates summed together, and separately the two top target coordinates summed together. For each site exclude any part contributed by its own subtree. For a weighted upward sum w₀u₀+w₁u₁ the downward pass carries an exterior sum e and a path coefficient p, starting from (0,1) at the virtual sum of the two top coordinates. Child 0 gets (e + p w₁u₁, p w₀) and child 1 the converse. Use current evidence angles for X and target angles for Y. A site can receive a distant measurement even if its own path coefficient is zero. This rule sees the other side's chosen projection without scaling it by one's own influence on the root. It might align two initially weak routes, or reinforce irrelevant directions. True directions in this measurement route only give a privileged positive control. Inference in all cases uses the same trained tree.

No claim that random projection, cross moments or singular directions are new. The architectural question concerns discovering a useful message in a continuously changing hierarchy while separating measurement for learning from transmission for inference.
