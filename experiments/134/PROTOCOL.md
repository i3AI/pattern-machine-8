# 134 · Does predicting a proposed change work a third time?

29 December 2026. Registered before trials. See DESIGN.md. Decide whether the same predictive unit and message can be composed recursively, whether the new scale contributes collective information, and whether it improves the original forecasts without adding a fitted translation.

## Life

Use 133 Live on all eleven visits. Keep clocks running. Add two visits of 1,048,576 ticks each. Use jobs 3k+s, k=0…11, widths 16/32/128, default_rng([360000+k,n,key]) including inherited generators, with 4n and 16n replacing n for the upper initializations. Same source material. Sample the same inputs under every comparison. No cue, labels or resets.

At site i the first two inputs are fresh independent signs. During each 32-tick period b, the mean of each binary response at time t is

    .45 * polarity * (A[i,b] x0[t−1] + B[i,b] x1[t−1]).

A is an independent fair sign per site and period. B[i,b] = direction[i] H[i,b] A[i,b−1]. Polarity is a random sign per response. H is a shared hidden sign with probability .02 of flipping each 1024 physical ticks. One site per adjacent pair experiences the process one 1024-tick step early. In the second visit reverse the roles, redraw A and H, reverse direction per site and keep polarities. Across the boundary use fresh initial inputs and previous A. The evaluator knows the roles, polarity, direction and H. The shared cause, aligned boundaries, correlation lag, high contrast and site arrangement are supplied opportunities. This test cannot show the discovery of a clock.

## Comparisons

- Stack, as derived. U from the complete third tree.
- Two, replay 133's prediction exactly. Clip uses only the new middle clipping.
- Last and Smooth, U from the preceding Q or its moving average (.75 retention).
- Cut, same upper weights and calibration but only upper proposals within each 16-entry Q site, with the rest of the descending tree removed. Independent readout gains. Tests inference, not learning without other sites.
- Stale, the upper forecast from 16 upper ticks ago, initially zero.
- Given, diagnostic upper operator with one entry per physical response row, mapping the first input coefficient to the second using twice the true signed relation direction times H. Zero elsewhere. Knows the latent sign in advance and the structure. Same calibration. No claim that it is optimal.

Report MSE on Q vs zero (for Clip and Two), on Z across all coefficients for each response and on actual responses before inspection and on the hidden half. For Q score all 16 entries per corresponding middle site. Attribute each coefficient to the physical row that produced it. Primary measure is prior MSE on delayed responses in the last half of each added visit, pooled equally. Also show early sites, visits separately, first 131072 ticks, first 1024 ticks starting at each H change excluding initialization vs other ticks, prior visits (Lead, Common and Many late delayed responses, Need, Switch, Return late targets, returning bits and ink, Risk hidden), lifetime.

## Decisions and checks

Positive paired savings for Stack against Two, Clip, Last, Smooth, Stale and Cut on primary physical error at 32 and 128 support useful collective recursion. Demand improvement vs Two on Z as well. Report Q forecast advantage over zero, savings against Two on each visit, hidden costs and paired 128 minus 16 differences. Identify whether Given can drive the original forecast and where information fails to propagate. If a cheap comparison matches or wins, withhold the collective claim. If Given also fails, this interface or setup cannot establish that the higher learner is the bottleneck. Use 20,000 paired whole group resamples, seed 937, unadjusted 95% percentile intervals. Report failed seeds and deviations. Check chronology, perturbations, calibration, lower trajectory, budgets, stream design, scores and exact replay. No tuning.

Preflight review. PM7 868 has now recovered directions of change without isolated changes. Aggregate variation was close and the bank remained frozen. Here the question is prediction and application of a rule change through a third instance during continuous learning. Keep the inexpensive recent-statistic comparisons. No change to the plan.

Immediately before launch PM7 869 showed that a second regression on changing slopes can select an operation before an error on a supplied clock. That strengthens the case for testing an additional scale in a continually changing, partially observed system. No change to the registered comparisons.
