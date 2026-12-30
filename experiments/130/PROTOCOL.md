# 130 · Can predicting changes in one rule prepare another rule for its future?

29 December 2026. Before runs. Decision and derivation in DESIGN. Test whether an instance of the same repeated spatial computation on the slower stream of proposed local changes can acquire a new capability, anticipating a changing relationship elsewhere when individual sensor marginals give no clue. A clean test of a higher representation before closing a further feedback loop.

## Life

36 jobs, 12 groups by 16/32/128 as 129, key default_rng([320000+k,n,key]). Reuse 129 streams, exposures, effective wiring and order. Insert Lead just after Need, and Turn just after Switch, each 131072 ticks. No reset, no flags. New draws for inspections on those visits at keys 730+j for j=0,1. One uninterrupted Duplex with Strength, all policies share its actions, completed input and base forecasts. Prior unchosen readings are never supplied later.

Use a common hidden sign H, product of successive independent signs with switch probability .02, fresh each visit. Each adjacent pair of four-sensor sites has one early site (key 700 integers(2,size=n//8)), the other late. Swap in Turn. A late site follows the same sign with a 43-tick delay. In each site, first two readings are fresh independent fair signs. The other two each copy one of the two signs from one tick earlier, multiplied by the current site sign, a fixed random output sign, and independent reliability noise (+1 with probability .70). The assignment within a site is a random permutation. Key 700 draws site swaps and then two signs per site after drawing early roles. Keep permutations and negate both fixed signs in Turn. For each visit use key 710+j to draw 131072+43 switches by uniforms <.02, then choice([-1.,1.],size=(131073,n//4,2)) and finally noise via uniforms <.70. No alignment between sign changes and learning releases. Evaluate the last two readings of late sites as the primary response. The experimenter supplies common modes and direction of passage, never their identities to the model.

## Controls

Common 32-tick update vectors and calibration as DESIGN. A forecast for a block is always made before its observations arrive. Start from zeros, use the standard 129 frame initialization with the upper width 4n and keys 870 and 871 for both upper trees. Train on every completed block. The final incomplete 512-block frame may be zero-padded after scoring.
- Change is the repeated spatial computation predicting Z.
- Base is unchanged 129 Duplex.
- Last uses Z from the last block, Smooth exponentially averages Z retaining .75.
- Private and Pool are online linear least-mean-squares forecasts of Z from the last Z. Use respectively disjoint 16 to 16 maps and one full 4n to 4n map. Start zero, update after each block by .5 times error outer product input divided by (1 + squared input norm). These first-order controls deliberately get more frequent updates.
- Raw uses the upper tree to predict Z from the four consecutive eight-tick means of completed sensor readings from the last block per site (time then sensor). Same dimensions and time history as Change.
- Stale returns the Change proposal from 16 blocks earlier, same site, learning its own gain.
- Cut removes contributions to Change from above the subtree of 16 coordinates serving one site at inference. Same learned maps, shared training. This measures immediate spatial communication. A matched copy can compute it by stopping the prediction descent at that boundary and starting there with only the resident forecast.

## Interpretation

Report squared error per reading before inspection, per hidden reading, and mean squared forecast error on Z (Base predicts zero), per group. Primary window last 65536 ticks of each new visit pooled equally, and each separately, first 16384 and whole visits. Keep all boundary ticks. Measure late responders and early separately. Use 20k paired percentile resamples of 12 groups, seed 932, 95% unadjusted intervals. Count failed seeds, never silently discard. No tuning.

For collective anticipation require positive paired savings on late responders' prior MSE over Base, Cut, Last, Smooth, Private, Raw and Stale at 32 and 128 in pooled late windows, positive over Base in each visit and on pooled hidden readings. Check whether predicting Z actually improved on silence. Report Pool regardless. If Pool is stronger, retain it as evidence for the information and qualify the architecture. Test growing benefit by comparing savings vs Base and Cut at 128 minus 16. Check costs in earlier environments including late 8192 target error in Need, Switch, Return, Switch distant pairs, Risk hidden responses, and returning recordings grouped as bits and ink. Report supported losses. No claim of autonomous clocks or fully integrated learning on the strength of a read-only correction.

Preflight review. PM7 832's global selector lost to recent statistics on some comparisons. Preserve both recent-change controls. Here the new population predicts signed changes of a live rule rather than selecting a stored expert. Use default_rng([320000+k,4*n,key]) for upper initialization only. Report errors on Z over all 16 entries of each site, even where physical evaluations select a subset of its readings. Pool, Private and all proposals read the current Z only after predicting it.


Before trials the delay check caught a buffer holding old observations instead of old proposals. Corrected to the registered Stale comparison. All widths passed before release.
