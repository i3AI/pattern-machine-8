# 097 · Can neighbors tell a unit which computation to bring back?

Registered 29 December 2026 before runs. See DESIGN.md for the motivation and derivation. Decision between a historical choice made from downstream evidence, ordinary gradient adaptation, and coordinated recall. Discriminate a missing candidate, an unhelpful estimate, interference and short-lived benefit. No parameter search or post hoc changes to decision thresholds.

## History

12 independent worlds k=0…11, each in both orders o=0,1, sharing initial weights and controlled noise. Keep the 096 16-site ring, one tick per link, width eight, 64-tick learning blocks and Orth updates. Each controlled visit draws fresh fair signs with eight ticks of prehistory and the same 10% independent noise and two fixed random polarities as in 096. Site 6 always needs the sign from 4 two ticks ago. At origin t the next observation at 0 uses the following earlier readings, with site numbers and delays in parentheses.

* A uses (8,8) if (12,4) positive else (9,7).
* B reverses A’s choice.
* C uses (10,6) if (13,3) positive else (11,5), with the opposite polarity.

Schedule A B C X A C Y B A Y B C X. Each first controlled visit has 128 blocks, later controlled visits 32. X and Y are text and handwriting in order o, then swapped in the second order. Each raw visit has 64 blocks, continuing through the 089 source used in 096. No reset, no task, source, time-of-change, visit or reward labels. Boundaries align with the externally fixed learning clock. Learn across crossings and exclude the final origin of each visit from reporting prediction losses, repeating the last reading for the final unscored target. As in 096 use NumPy default_rng, [89700+k,visit index within full schedule] for controlled signs and flips, [89700+k,20] for both polarities and [89700+k,21] for the 16 Gaussian QR matrices. No recurrent state derivatives across blocks.

## Rule

Store a circular archive of eight pre-update snapshots per site (two 9 by 9 matrices, gain and intercept), one every 79 blocks, starting after block (17k+11) mod 79 with zero-based indexing. Sampling is synchronized for the coordinated control. Exclude the new sample from that block's decisions. All forecasts are made on the live trajectory before observing their outcomes. Apply the 096 learning step, except that a selected site starts the next block with its stored operator instead of the gradient step. Carry forward actual final messages in either case.

For each archived computation, sum the single-origin savings in half squared error from DESIGN.md over the block on the live inputs. Include all 64 targets used for learning. Choose the largest score strictly above log(16×8), otherwise use the normal update. Ties go to the lowest slot. This is an imposed switching penalty in unit-variance Gaussian loss units. No fitting or tuning it. One synchronous choice per block, without communicating votes. The same correction drives gradient learning in all messaging arms. Vary only the valuation of historical options.

* Full uses the returned vector and symmetric matrix from DESIGN.md. Use the current readout's actual gain at every site when propagating curvature.
* Slope drops the quadratic cost of the outgoing change, still evaluating own forecast differences exactly.
* Scalar uses the isotropic approximation H = λI. Start λ at zero at block end. Propagate the trace of c cᵀ a² + λ Aᵀ A divided by 8 as the next scalar.
* Own uses only the private prediction comparison.
* Shift uses Full with the incoming vector and matrix supplied by the site eight addresses away at the same tick for selection only. True gradients and local forecast comparison stay intact.
* Adapt runs unmodified 096 Orth without selection.
* Joint uses each archived ring as a whole to replay the block from the same live incoming state. All sites take the same snapshot if total half squared error savings exceed the same penalty. This specialist uses centralized evidence and up to eight complete alternative sweeps.
* Private uses 096's scalar gain and intercept on x alone.

Store losses by site, block and method, matched examples including failures, decisions with archive ages, values and replay diagnostics. For Full, compare the sum of proposed benefits to the actual savings of making all selected substitutions throughout that same block (others unchanged). Replay the next block from the same live messages using all normal updates instead to isolate the one-block effect of those decisions. Include all 64 terms per diagnostic block, report separately from valid forecast MSE. No replay teaches, except the Joint control’s retrospective selection. For Full also record the best whole snapshot's replay benefit as a check on historical availability. Verify the quadratic expression by explicit one-tick substitutions. Distinguish the effect of simultaneous changes from repeated application at the same site.

## Decisions and analysis

Report per-seed mean squared errors across both orders before ratios, first block, early recovery (blocks 2–8), final 16 blocks, and all valid origins. Primary is early recovery at site 0 over the six returning controlled visits. Compare paired savings in points of Private error, 100 × (other − Full) / Private. Require lower 95% bounds above zero vs Adapt, Own and Shift pooled, and vs Adapt separately in A/B and C. Require positive lower savings over Private during early recovery and less than 2 points of possible harm relative to Adapt at unchanged site 6 on returns (lower bound above −2 over whole return visits). First-block competence and later recovery are separate claims. Require positive lower savings vs Slope and Scalar to justify full curvature. Compare Joint without requiring a win over it. Check operating cost, initial controlled visits, intervening sites, whole controlled population and each raw stream. Require positive lower savings vs both Private and Adapt on each raw stream to adopt generally. Report matched 95% percentile intervals with 20,000 whole-seed bootstraps (RNG 897), wins, medians and weakest seeds. No multiplicity correction, no treating origins as independent samples. Judge archived usefulness on actual future errors. Count same-block valuation as a diagnosis only. The experiment concerns a fixed population and a supplied archive clock, not autonomous discovery of lifetime or wiring.

## Exploratory attribution after reading the scores

Full selected at least two units on all 144 first blocks of controlled returns, and its all-site next-block diagnostic was positive on all of them. Some visits followed raw streams where a simple calibration reset could dominate. Isolate the far endpoint on the second block of each return. Start from the actual incoming state after the first block and compare Full with all normal updates, restoring only the listener at site zero, restoring only the other sites, and restoring the single best synchronized snapshot on the first block of the same Full history (apply threshold as in Joint). Use the actual Full decisions for all subset interventions. Compare squared errors and paired savings vs ordinary updates on that same trajectory. Split controlled-to-controlled from raw-to-controlled changes, record the distinct chosen snapshot dates, and check whether live local choices outperform a single whole snapshot. No fitting, no new training criterion. This isolates short-term effects conditional on the learned history. It cannot establish how a different long-run policy would behave.
