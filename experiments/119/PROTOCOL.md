# 119 · Can a hierarchy discover which signals should share a wire?

29 December 2026. Before performance trials. Decision, argument and costs in DESIGN.md. Test structural discovery in the 118 Short population. No optimization on these worlds.

## Life

Use jobs 3k+s for worlds k=0…11 at n=8,32,128. Use 118 basis, initialization and generator with keys [210000+k,n,key]. Visits A, Text1, B, Ink1, Return, Text2, Ink2, Delay, Intact. Keep 118 raw data and lengths, and 32768 origins per controlled visit with the visit number as normal key. A, B, Return and Intact use the 118 Fast law with both effects immediate. Delay uses the 118 A law with sender k mod 2 delayed by one additional tick. Each physical stream in A uses the canonical columns in order default_rng(key 40).permutation(n), B uses 41, Return and Delay use 40 and Intact uses identity. Raw visits keep native physical order. Keep A's mapping for ground-truth controls during Text1, B's during Ink1 and Return's during Text2 and Ink2. No reset between visits. Score on actual physical columns and permute the hidden evaluation directions with the data. Exclude the last scored crossing per visit as before.

All trees use 118 Short in place with persistent per-site parameters. Keep the 32-tick forecast and 512-tick angle updates. Structural updates follow these, with all quantities computed on the old tree. In a quartet [a,b,c,d] formed from the two children in order, alternatives swap b with c or b with d. On a tie keep the present grouping. Implement strict improvement on each half and require agreement. Store the full wiring at each 512-tick start, example forecasts and level losses. Evaluate the following.

1. Share follows DESIGN.
2. Still uses fixed physical order, identical to Short.
3. Traffic makes the same number of exchanges per level at each boundary as Share, with uniformly permuted meeting sites and fair choices between the alternative pairings. Use key 50. This is an offline matched comparison.
4. Echo uses the same structural calculation with same-tick audience for each side. Use [x(t) X(t), x(t−1) X(t)] for offer and [y(t+1) Y(t+1), y(t) Y(t+1)] for need. The previous y message starts at zero.
5. Clear uses the two true source and two true target frame projections described in DESIGN for structural decisions alone. Both windows coincide. No phase, role or lag information goes to the forecast coefficients or angles.
6. Ordered assigns the canonical sensor ordering at the start of each visit, privileged during controlled visits, carrying it through the following raw visits. No other edits. No knowledge of the true angles.
7. Pair and Full as in 118.

## Tests

Primary is mean squared error of issued sensory forecasts projected on the two true output directions, averaged together, late A and B (last 8192, omit crossing). Require a positive paired advantage over Still, Traffic and Echo and a positive cost of cutting both cross terms at the final pair at both 32 and 128 for scalable structural usefulness. A cut tests use of the top connection, not whether it is the only possible solution. Also report ordinary sensory error, full and pair controls, early 512 and first 8192, late and whole visits, lifetime, fraction of meetings edited and fraction of sensors belonging to the majority true half in each top subtree averaged over late windows, up to exchange. Chance purity can exceed .5 so require a positive difference against Still for a grouping claim. Compare gain at 128 vs 8. For release report change from early to late B and Return, and losses relative to Ordered. Test retention on Delay and Intact against Still and Ordered. For raw usefulness require improved sensory error relative to Still and Pair on Text2 and Ink2 at both larger widths. No general claim if gains only appear with true measurements or addresses.

Use unadjusted paired 95% whole-world percentile intervals from 20,000 resamples with default_rng(924). Use positive lower bounds for named advantages. Include wins, worst and median. Preserve individual failures. Verify all three pairing scores by SVD, hierarchy and crossing chronology, forecast identity and causality, structural updates, unchanged 118 equivalence, cuts and timing before trials. Replay all jobs, audit samples, edits, directions, primary scores and contrasts independently. Report deviations and exploratory work separately.

Numerical convention before trials. In a comparison count losses within 1e−12 times the sum of squared entries of the quartet of signatures from the minimum as equal. Set these stored entries to the same minimum. This handles exact collinearity in Clear up to subtraction round-off. History of a moving wire is its previously emitted value. The old exterior sum and weights stay at the receiving unit.
