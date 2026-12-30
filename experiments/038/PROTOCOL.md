# 038 · Can a population choose its own evidence without losing earlier skills?

28 December 2026. Registered before execution after rereading the guide and cumulative review of 037. Decide whether to let the learner control the data that train it, and whether a chosen sensor needs feedback from another unit to make that decision. In 006 and 013 upstream sensors kept running. Here the selected reading is the only B measurement that ever trains the model. A competent policy must preserve useful skills when deprived of its preferred view.

## Worlds and observations

Use 037 Ordered on 20 fresh seeds 83800–83819. Intact is unchanged. In Fault during ticks 4096–12287 exactly one randomly selected B sensor follows an independent fair sign rather than either common one. Keep its magnitudes, inputs, baseline, noise and underlying hidden signs fixed. Restore its original coupling at 12288. RNG [seed,38] chooses fault index 0–3, then 16,384 fair signs, a uniform permutation of the four B indices per four ticks and independent one-in-four exploration flags. Hold all draws fixed across worlds. The learner gets no flag of the fault, laws, change times or sign assignments. Both worlds have 037's timing changes at 4096 and 12288, and A disconnects at 4096 and returns at 8192. Phase and symbol inputs, two latent coordinates, bilinear coupling, schedule and clock are supplied.

At each tick the four B sensors can each see their current two-vector x and submit one bid, before any outcome. The winner alone obtains its outcome. Then predict four readings of the active endpoint. The uniformly chosen endpoint reading from 037 arrives afterward for training. All paths have the same endpoint exposures and active group. The other three outcomes never reach a learner. Each of six paths has its own instance of 037 Teach. Initialize all the same. Until 4096 all use 037's random B exposure to establish the same capability and train their selection scores. At 4096 freeze a copy of each original A and C readout for evaluation only. Then let each policy control all subsequent B exposures and learning. The onset of autonomy is supplied. All learning continues.

## Policies and local credit

* Random uses 037's uniform choices throughout. Cycle uses a new random permutation in every four-tick block after the common period.
* Strong chooses the largest squared norm of the learned B sensitivity W x. This costs no extra learned coefficients.
* Surprise predicts its own squared error before measurement, (y_B − u·x − h·F)² where h = W x and F is Teach's calibrated temporal prior.
* Benefit predicts reduction of the **one observed endpoint's** squared error from correcting F with the acquired B reading. The realized scalar returned to the winner is (y − forecast using F)² minus (y − forecast using corrected F)². Both forecasts precede that endpoint outcome. Rewards can be negative. Neither the three unobserved endpoint outcomes nor the evaluator's alternate view is available.
* Greedy uses Benefit without a random reserve. Strong, Surprise and Benefit use 037's random choice when the exploration flag is set. All other choices are argmax with first index breaking exact ties. Each learned bidder uses only its own three features (x₁², √2 x₁x₂, x₂²) and three coefficients initially zero. After scoring update only the chosen row using the normalized delta rule at .16 with coefficient clip ±2 as in the lower predictor. No unchosen score update or extrapolated label. No temporal or downstream weights shared between policies. Compare the return message's cost to the purely local scores.

## Measurements

Score actual choices on the same three unrevealed active readings, the one later revealed reading and the active group. Separately test every path with the same exogenous B choice (the current Random draw) at the same tick, read-only. Apply this common measurement through each path's current weights and history and through the original frozen A and C maps. This is a one-step probe, not a retrained policy. Also measure the two endpoints with no current measurement. Test A in the last 1,024 ticks of its absence and on return. Use 037's windows including both first 128-tick disturbances, plus autonomous lifetime (4096–16383) and late fault (11264–12287). Report selection frequencies, concentration and fraction selecting the designated B index in both worlds. Distinguish selection from retained skill.

For every window use 1 minus summed squared error divided by summed Local squared error with matched targets, then average seeds equally. Local is the private predictor alone, identical across paths since the endpoint inputs and schedule are identical. Report per-sensor MSE, fraction of group queries worse than Local and pooled first-return error ratio. Use paired 95% descriptive percentile intervals on differences from 20,000 seed resamples, RNG 838. No seed exclusions.

## Decisions

For each of Strong, Surprise, Benefit and Greedy, require in **both** worlds

1. Autonomous unrevealed savings at least 3 points above Random with positive lower bounds vs Random and Cycle. Over the first 128 ticks of each disturbance trail Random by at most 10 points.
2. Final common-view savings on A and C each within five points of Random or better. At least 20% saved by each old reader on that common view. Require ≥20% common-view A savings late in absence and ≥10% pooled at its first return tick. Require ≥10% on blind A over the last 1,024 absent ticks.
3. At least 16/20 seeds jointly beating Random on autonomous unrevealed outcomes, positive on the first four A return probes under common evidence, positive on both final old readers and within ten points of Random or better on both final common-view readers.

If none passes keep independent exposure. If several pass use the simplest successful signal (Strong, then Surprise, then Greedy, then Benefit), unless an alternative beats it by ≥3 points with a positive paired lower bound in the worse world for each method (use each seed's lower autonomous savings over worlds). Prefer a return message to local selection only when downstream policies qualify and local ones fail, or under that stronger gain rule. Compare Benefit vs Greedy on final common skill, old readers and acquired reward even if a policy fails. Do not assign a cause to the reserve without that matched contrast. To claim selective avoidance of Fault require ≥10 percentage points less sampling of the designated sensor than in Intact over late fault and a positive paired lower bound for the reduction.

Archive schedules, choices, bids, forecasts, probes, outcomes and checkpoints. Verify early information barriers, common training prefix, branch isolation, sparse budgets, Random equivalence to 037 Teach, independent replay, scores and decision. Charge for candidate computation, routing and credit. Register post hoc checks separately.

## Exploratory check after scoring

Benefit missed the Fault common first tick threshold. Test whether one Random draw per seed and a narrow transfer problem give different pictures. Use saved pre-update states at 8192 to query A once with each of the four B readings separately, without updating or selecting the best. Pool squared errors across all four draws, the designated B only and the other three only. Record the actual designated count in the registered draw. Also split the registered common probes for the final 1,024 ticks of absence by whether Random selected the designated sensor, compare with blind forecasts, and show all policies. Preserve all criteria. This distinguishes conditional harm from a generally weak reader. It cannot establish why the maps changed.
