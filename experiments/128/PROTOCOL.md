# 128 · Can other sites return the value of opening a connection?

29 December 2026, registered before trials. Test the single-tree rule in DESIGN.md. The decision is whether to return the finite prediction benefit to other sites as an intrinsic signal for admission of evidence. The key challenge is distinguishing it from strength of a connection, mere surprise, local choice and benefit anywhere. This is an architectural test of analytic feedback, distinct from learning a delayed reward function from randomized experience.

## Life and access

12 paired groups k=0…11 and widths 16,32,128, job 3k plus width index. Keep 127's timing, action budget, encoding, paired uniforms (key 343), 122 initialization, mixed(i) in 125 order and permanent missing values. For fresh random worlds use default_rng([300000+k,n,key]) in place of 290000. No resets. Keep four mixed visits of 2,048 observations. Interleave four 32,768-tick artificial visits Need, Switch, Return and Risk, in order Mix1, Need, Mix2, Switch, Mix3, Return, Mix4, Risk. Risk is the 127 Signal generator with keys 380 and 400. Score it to test loss of prior capability. Include all boundary ticks. Start at zero, with no pending eligibility.

In Need, Switch and Return, adjacent bottom sites form pairs in the tree. Within each pair use the first four channels as sources and next four as targets. Label the two disjoint physical pairs at each site 0 and 1. These roles and permutations are unknown to learners. Using key 501 draw source side indices in {0,1} via integers(2,size=(n//8,2)), then independently draw four target signs per pack via choice([-1.,1.],size=(n//8,4)). For Switch flip the source sides and negate the target signs. Restore both for Return. For each visit j=0,1,2 draw independent fair signs (32769,n) with key 510+j. In source pair 0 the effective side has amplitude .6, other side 1. In pair 1 both have amplitude 1. Every source has the corresponding fresh sign at t+1. The two readings of target pair b copy the effective source sign from time t in pair b with their own fixed target signs. Thus a noisy distraction in source pair 0 has more immediate risk than its useful neighbor. Source pair 1 removes that shortcut. A policy with direct knowledge of the wiring can observe a useful source with probability .75. Constant random signs at targets are not provided as inputs. This geometry supplies a favorable local bottleneck and grows the number of simultaneous independent problems with width. No claim of increasing required depth.

## Policies

Every method runs on its own history with one inspection per pair, higher bid chosen with probability .75 and ties uniform. All use the identical first tree, missing values filled with clipped prior, and fresh full-precision probabilities. Readings, revealed costs and bids may not leak to the current choice. Use these model names in order.

1. Outside per DESIGN. Feedback arrives at t+1 after action and the revealed observation. It can first affect the choice at t+2.
2. Random bids zero.
3. Strength uses only the quadratic term outside.
4. Slope uses only the linear term outside.
5. All uses the complete expression without excluding the local site.
6. Inside uses just the effect within the four-reading site.
7. Wrong routes the Outside value estimates to opposite bids within a pair. Keep all update identities intact.
8. Surprise uses a moving average of squared innovation on inspection with the same rate. Update after the current outcome.
9. Cost runs both trees of 127 exactly, bidding immediate risk.
10. Direct runs 127's raw input cost predictor.
11. Wire is a privileged control bidding 1 for effective sources, 0 elsewhere, fully uniform outside those source pairs. No such labels in other methods.

Physical forecasts clipped to [−1,1] for decisions, completed input and all evaluation. Feedback uses unbounded next forecasts to preserve the exact affine effect. No credit for a withheld observation. Never divide by the preceding action probability when updating the moving mean on inspected channels. Use the actual inclusion probabilities of the subsequent observation to estimate the returned residual. Update right through visit changes.

## Analysis and audit

Save matched inputs, forecasts, bids, masks and targets for every policy at first, 31, 32, middle and last origin in every visit. Keep 32-tick sums of prior squared errors, error on hidden readings, selection, measured influence ingredients for Outside and configuration sufficient for regeneration. Before trials verify forecasts against 122 and 127 on matched histories. Verify adjoints, Gram matrices, local subtraction, dense one-input deletion, probabilities by summing over both possible outcomes of each action draw, no look-ahead, exact hidden replacement and tick order. Replay every job. Inspect counterexamples. Preserve failures.

Primary score is MSE of target forecasts before measurement. Report both source-pair types separately and combined. Compare effective source fraction and actual remaining loss on the same windows. Require positive paired lower bounds for target improvement and effective sampling vs Random, Surprise, Wrong and Cost in late Need, Switch and Return at 32 and 128. Require improvement in target error over Inside for an external responsibility claim. Require improvement over Strength and Slope before adopting both terms, and over All before preferring exclusion. If a simpler measure suffices, keep that alternative. Report remaining loss on source and target separately so an adverse immediate trade is visible. No adoption as a universal objective unless prior MSE also improves over Random, Cost and Direct on returning bits and ink and the upper bound on cost vs Cost on late Risk response hidden loss is below .01 (about 4% of the previous hidden MSE). Separate an intrinsic cost for opening a channel from the immediate error on its hidden mate. Test growth of advantage over Random from 16 to 128 on pooled late targets and combined returning raw priors. Require positive lower bounds on both for a scale claim.

Show whole visits, first 512, last 8192 of synthetic visits, lifetime, pooled late Need/Switch/Return and pooled Mix2–4 with prose and code also separated. Report paired mean, median, worst, positive counts and unadjusted percentile 95% intervals using 20,000 draws over whole groups, default_rng(930). Reused raw archives are not independent corpus replications. Any subsequent diagnostics must be marked exploratory.
