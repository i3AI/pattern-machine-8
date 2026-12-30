# 132 · Can local evidence decide when a slower learner should advance?

29 December 2026. Before trials. Decision in DESIGN.md. Test whether the agreement of proposed changes produces informative events for the upper population or just redundant smoothing. Preserve the fixed Physical model of 131 as the reference. Do not tune the event rule.

## Life

36 new jobs 3k+s, 12 groups and widths 16/32/128. Reuse the 131 life in order, all 12 visits, lower observations and actions, with fresh default_rng([340000+k,n,key]), retaining the 4n width convention for upper initialization. Append Pace and Reverse of 131072 ticks each. All state continues through these transitions without flags. Score all ticks including boundaries. Preserve the two-site early and late assignment and per-site signed permutations of 130 Lead in both final visits. No learner receives these roles.

Each consecutive pair of sites in the two new visits has its own independent hidden cause. Alternate short and long processes over pairs, with starting parity chosen by key 900 integers(2). In Reverse exchange short and long assignments, drawing fresh states. For visit j=0,1 use key 910+j. Draw (131072+97,n//8) uniforms for independent switches. Short uses .05 probability and 17-tick delay. Long uses .007 and 97 ticks. Use cumulative products as in 131. Read early sites from offset 97 and late sites from 97 minus the corresponding delay. Draw signs and then reliability noise as in 130 with the same .70 fidelity. Inspection uniforms use 920+j. Pace, delay and persistence covary. This probes temporal heterogeneity, without identifying which of these properties the learner detects.

## Models

1. Event as DESIGN.
2. Base, unmodified 129 fast tree only.
3. Physical, intact 130 with regular 32-tick means and predictions.
4. Yoked takes exactly the same population steps as Event. At each step every site reports its average D since the last population step. This isolates any benefit from site-specific timing.
5. Foreign uses the same event indications at the same ticks, reassigned cyclically so site i closes when site (i+1) modulo s does. Each computes its own averages. Exactly matched message count and population steps. No access to foreign values.
6. Delayed closes on that site's indications 512 ticks ago. Use no events in the first 512 ticks, then replay all event indications delayed, maintaining the same counting rule. The first mean includes the initial silent period. Compare costs explicitly.
7. Last uses the site's latest closed message immediately on the following tick without the slow population, with common gain. A cheap smoothing control.
8. Cut reads the same slow tree as Event but omits all contributions above each physical site's 16 coordinates at prediction, as in 130. Give this alternative its own gain.

Use identical upper starting maps in all trees. A control's clock may be replayed from the actual base evidence as it arrives. Final unfinished intervals may be padded only after scoring. Save enough records for causal audits including release times, examples, proposals, costs and direct checks against Physical.

## Decision

Report prior and hidden MSE per delayed response, final halves of Pace and Reverse separately and equally pooled, broken out by short vs long and combined. Also show first 16384, whole visits, early sites, and previous tasks (last 65536 in Lead, Turn, Split and Regroup, 8192 elsewhere in artificial visits, returning bits and ink). Compare mean rates (events per physical tick) between the same sites when long vs short, measured in each final half, and actual timeout fractions. Bootstrap 12 paired group means 20k times, seed 936, unadjusted 95% percentile intervals.

For useful site timing require positive Event savings in combined pooled prior error over Yoked and Foreign at 32 and 128, along with savings vs Base, Last, Cut and Delayed. Check each speed and hidden responses for reversals. Require supported site rate differences that follow the reversal to infer sensitivity to temporal structure. A rate change by itself is insufficient. Compare Physical on quality and cost separately. Retain no general recommendation if Physical wins on both, or if gains erase established behavior. A result confined to Yoked suggests population-level timing or smoothing, while a win only over Delayed does not exclude simple rate adaptation. No claim of fully autonomous time with a global count, forced limits and fixed gain clock.

Preflight. PM7 839 reports that accurate context forecasts did not preserve fast skills. 840 found an advantage for retrospective repair with a supplied upper statistic. Keep the prospective test of timing here. A first preflight process exited while evaluating an incomplete upper frame. The temporary state is now kept alive through the call. All widths passed segmentation, prefix, clock and Physical checks before any scored runs. Timeout means a forced release at 128 without crossing the agreement threshold. When both conditions hold on the final tick count that as an evidence-triggered release.
