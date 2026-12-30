# 131 · Can changes to predictive rules organize their own connections?

29 December 2026. Registered before trials. Test the structural intervention in DESIGN.md. The most threatening alternative to 130 is repeated estimation of one global variable. Ask whether the same architecture can host independent simultaneous causes as their number grows, and whether moving connections using rule changes improves actual forecasts.

## Experience

36 jobs 3k+s, 12 paired groups and widths 16/32/128. Reuse 130 with fresh default_rng([330000+k,n,key]), including the 4n upper convention of 130. Before Mix3 (after Turn) insert Split and Regroup, each 131072 ticks. No resets or announcements. Keep Lead and Turn as single-cause checks. Earlier recordings, Need, Switch, Return and Risk remain. No feedback to base learning or selection. Keep block, gain and calibration timing, Z and error definitions, late windows, prefix and exposure conventions from 130.

Each new visit j=0,1 uses n/16 independent signs. Permute all n/4 physical sites uniformly with key 740+j. Each consecutive four in that permutation forms one independent group, with early, late, early, late roles. Use 130's assignment of inputs to outputs and fixed signs from key 700, with Turn's negated signs in both. For visit j use key 750+j to draw independent switches (131072+43,n/16) via uniforms <.02 and cumulative products along time. Then draw signs and reliability noise as in 130. Keep 43-tick delay for late sites. Inspection uniforms use 760+j. Only evaluators and the privileged layout control may see membership. At width 16 this remains one cause, at 32 two, at 128 eight. Pressure from more competitors changes with width while the amount of evidence per cause stays fixed.

## Algorithms

All methods share the running 130 base, 16-entry observations and separate per-site gains. Compare these eight predictions.

1. Exchange per DESIGN, initially identity. Run after every completed 512 slow steps from the very beginning, key 800 random permutation of current pairs reshaped as quartets in order. Match choices (AB,CD), (AC,BD), (AD,CB) by first maximum. Retain old slot histories above the moving subtrees. No access to membership or visit boundaries.
2. Base is 129 without the additional correction.
3. Physical is unchanged 130 Change.
4. Random keeps one upper permutation sampled with key 801 throughout.
5. Blind uses the same random quartets as Exchange and makes a swap in each quartet where Exchange does, instead choosing a random nontrivial pairing with key 802 (draw all quartet choices every release). This intervention shares the schedule, not the moved identities after divergence.
6. Given uses physical order except on Split and Regroup when it receives the true permutation. To preserve frame timing, apply the new order at the first complete slow release at or after entry into the visit, including restoration to identity after Regroup. Use the same migration rule. This is a diagnostic, not an upper bound on prediction.
7. Global predicts Z by a single rank-two linear regression using the two latest Z vectors as input. Start with zero predictions. After each 512-origin frame form the uncentered cross-product of past and desired vectors over the frame divided by 512. Take its leading two right singular vectors, project the two-step input onto them and fit all outputs by a two-variable least squares solve with 1e−6 diagonal added to the mean projected Gram. Use this fit for the next frame. This is a compact predictor at inference, with quadratic dense fitting, advantaged by full access. Report memory separately.
8. Cut is 130's immediate omission above the 16-entry site from Physical, with its own gain as before.

## Decisions

Primary prior and hidden mean squared error per late response in the last 65536 ticks per inserted visit separately and pooled. Report the first 16384 and full visits, early sites, group agreement (fraction of current sibling pairs sharing a cause) per half, swap fraction, and errors in original environments. Check whether late savings occur even when early performance is damaged. Use 12 whole groups, 20k paired percentile resamples with seed 934, unadjusted 95% intervals.

At 128, require Exchange savings over Base, Physical, Random, Blind and Global on pooled prior error with intervals above zero and positive performance against Physical and Blind in each inserted visit and on pooled hidden responses. Check association with membership vs Physical and Blind but do not treat that as a substitute. Look for loss on Lead/Turn and earlier skills. Report 16 and 32 regardless. If Given beats Physical and Exchange does not, diagnose a geometry opportunity but reject this structural rule. If even Given cannot sustain performance vs Base or Global, challenge the shared spatial computation, never use oracle grouping as a model. If Physical matches or beats Given and beats Global, drop further structural churn. No tuning.


Before launch PM7 836 has a negative result for returning mean signed errors and proposes a restricted form of 130's update prediction. Keep this study of spatial competition, distinct from their real-stream test of temporal corrections.
