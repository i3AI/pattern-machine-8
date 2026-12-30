# Can every edge learn both sides of a predictive relation?

The old rule (116–128) computes evidence about a site's relevance by subtracting the site from a single common projection of the world. Even an immediate neighbor can be invisible through all the intervening projections. Change only how the 122 predictor measures the outside world for learning. It still uses its actual resident forecasts and calibrations. No oracle measurement of relevance, global loss, extra predictor or inference pass.

## One operation on a cut

For each nonfinal site call the four incoming evidence coordinates x and its four remaining forecast errors r. The exterior has four coordinates for each stream. Put the two siblings' outputs (two numbers from the one sibling, after its own projection) first, then two numbers summarizing the parent's exterior. At the top pad the last two with zeros. Thus top-down transport needs two numbers per stream plus a sibling relay. Work down the tree only after observing the label. Denote the two exterior vectors by X and Y. No self path in this measurement at fixed frames. Histories are the real previous values.

In each 256-step half of a frame, estimate four oriented 4×4 moments

    M₀ = mean x Yᵀ       M₁ = mean previous(x) Yᵀ
    N₀ = mean r Xᵀ       N₁ = mean r previous(X)ᵀ

For any moment family H form G(H) = sum over lags of sym(H_first H_secondᵀ). Smooth by retaining .75 and adding .25 G. Align the leading two eigenvectors to the previous pair by the 120 rule. Keep the old pair on exact zero. Apply this same rule to M and N for the two upward projections and to Nᵀ and Mᵀ respectively for the two downward projections of X and Y. The lag blocks are transposed separately. This reverses which end of a relation is compressed. For a single matrix with equal half estimates the two sides select matched singular subspaces. With unequal windows and lags they need not match.

The parent supplies its compressed exterior to both children, each of which also sees its own sibling. A unit can prioritize a relationship before a larger unit has learned to recognize it. The risk is reciprocal blindness when neither endpoint can see the other's signal. Distant dependencies provide a direct stress test. The root still makes predictions. Only its role as sole source of measurement coordinates is challenged.

## Cost

Two new 2×4 frames and two smoothed 4×4 matrices per nonfinal site, 48 doubles in this implementation. Same half estimates, two extra small eigensystems and alignments per 512 observations. Exterior construction takes at most 16 multiplies per site and tick for both streams, as in the old two 4×2 transforms. The old path compositions per frame are unnecessary. Count four exterior numbers for each stream received per child in either case. Constant per-site storage, linear total work and logarithmic depth. No change to admission, forecasting or calibration. The reference code may allocate unused slots for comparisons. Leaf return projections have no children and need not be computed in deployment.
