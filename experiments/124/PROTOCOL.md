# 124 · Can an inferred change guide what other units learn to transmit?

29 December 2026. Registered after 123. PM7 808's target-specific choices tied one pooled preference. One shared hidden change could explain that result. Keep the top broadcast comparator here and require a benefit where changes differ across locations. See DESIGN for assumptions, equations and costs.

## Experience

Independent worlds k=0…11 at 8, 32, 128 sensors, jobs 3k + width index. Keep the complete eighteen visits of 123, same initializations and order, using default_rng([260000+k,n,key]). Follow with five visits. No boundary signal or resets. Target crossings continue training and stay excluded from external losses.

* Reacquire uses the signed source and target pairs p and q of 123 in the A layout, at coefficient +.8 for 32,768 ticks.
* Vanish continues that layout with both coefficients .8 times the same hidden sign for 49,152 ticks.
* Move changes to the B layout (reverse the source order and negate target row zero as for A) with a new sign shared by both relations for 49,152 ticks.
* Halves has one source and one orthogonal target within each physical half. Draw two independent Gaussian (n/2,2) arrays in one batch using key 192 and take the columns of reduced QR in order. Set both coefficients +.8 for 32,768 ticks.
* Diverge retains Halves, using independently varying signs for 49,152 ticks.

All five use 123's Gaussian generator with key equal to zero-based visit index j. Each new observation on target h is .8 times its signed current source plus independent noise of standard deviation .6. Sign sequences follow 123 using key 100+j, fair initialization and independent 1/192 flip probability every tick, taking the first for both in shared visits. Initial observation unmodified. Conditional on signs the one-time covariance is identity. An ideal signed law saves 1.28 summed squared error per tick against zero. Verify before running. The old raw visits stay as in 123. No optimization or seed selection.

## Methods

Five complete Mode populations trained separately, with 123 inference, clocks and initial weights and only the following differences in representation learning.

* Parent adds the conditioned term from DESIGN. For the context of site i, take the parent at (n+2i)//4 in bottom-up order. Compute s using the current U and actual previous G without its gain.
* Plain is original 123 Mode. Check equality on prefixes.
* Broadcast uses the final site's s everywhere.
* Broken permutes each parent's 16 scalars using one common permutation per frame, successive default_rng key 182. No changes to the mean term or to the prediction process. This is a training control using only completed frames.
* Short adds no conditioned term. Replace the full association estimator by the mean of the 15 symmetrized products of adjacent 32-tick block estimates within each frame, same .75 discount and alignment. This tests the simpler possibility that a slowly changing association is enough.

Also score Pair, Full, Zero and Parent's Base without any temporary Mode corrections, using the maps from Parent. Retain squared sensor losses and projected errors in blocks of 32, matched forecasts on five standard samples per visit as in 123, physical maps at those samples, and per-frame projection diagnostics and context readings sufficient to evaluate the following.

## Criteria

Primary measure is summed physical squared error per tick saved by Parent over each comparator, late (last 8191 scored observations) on Vanish, Move and Diverge. At both larger widths require positive paired bounds over Plain, Broken and Short, positive savings vs silence and lower error on the two true directions vs Plain. Require a benefit over Broadcast on Diverge before adopting direct parent feedback over a common state. Report any loss relative to Broadcast elsewhere. A benefit on Vanish alone is continuity, not discovery. If Broadcast works but Parent does not, retain the shared reference as a diagnostic and reconsider the direction of communication. If Short suffices, drop the case for an additional feedback channel.

Track per frame the average squared length of the sources and targets retained at the final site (at the respective half-site for Halves and Diverge). For final and both half sites measure the absolute correlation of s and the matching fraction of positive signs by block within frame, discarding frames with no sign change and scoring zero for a constant estimate. On shared visits compare all three against the common sign. On Diverge compare each half-site against its own sign and average the two absolute correlations for the final site. At n=8 the two half sites receive physical input directly. These evaluation quantities alone cannot pass. Report costs on other directions and contribution of Mode vs Parent's Base. Compare change from 8 to 128, early 512, first and late 8192 excluding crossings, whole visit and lifetime as in 123. Require maintenance of positive savings against silence on A, B, Again, Both and Reverse at both larger widths and report differences vs Plain and controls on Shared, Separate, Opposed and all earlier visits. Native transfer requires improvement over Plain and Pair on both second raw visits at both larger widths.

Use unadjusted paired 95% percentile intervals for means with twelve independent whole worlds per width, 20,000 resamples from default_rng(926). Include median, wins and worst. Check release timing, mean-term equivalence, invariance to sign and constant state, single-step context alignment, direct slow score, forecast causality and generator before trials. Audit replay, counts, controls, saved measurements, examples and paired calculations. Record deviations and separate any exploratory work.
