# 125 · Can a population share learned rules without sharing current observations?

29 December 2026. Registered after rereading the 124 audit, goal and sibling results. Test the transfer rule in DESIGN. No tuning. The main question is whether selective sharing among heterogeneous learners is better than ordinary pooling at the same exposure per unit. This is a new test of the common 123 architecture. Do not carry forward extra spatial conditioning from 124.

## One uninterrupted lifetime

Twelve source groups k=0…11 at n=16,32,128 sensors, jobs 3k + width index. Use at least four bottom units so that every width includes both written sources and two image streams. Use default_rng([270000+k,n,key]) unless otherwise specified. Retain 123's initialization and 122's first scrambled A law, second scramble B and return to A (new noise on return using visit key 4). Use the A and B generators from 120 with coefficients ±.8, visits keyed 0, 2 and 4 respectively. Use this order with no learner resets or task indicators.

    Mix1 2048, A 32768, Mix2 2048, B 32768, Mix3 2048, Return 32768, Mix4 2048.

Each Mix is the next 2048 samples of every selected real stream. At each origin four consecutive observations in each lane form a physical site. For source group k take disjoint bytes [k*32768,(k+1)*32768) from PM7 experiments/618/corpus.txt and 434/code.txt respectively. Split each into eight contiguous 4096-byte lanes and unpack bits MSB first, scaled to ±1. For ink use the original 581/digits.txt archive decoded as in 089, 3072 by 196 bytes per group. Permute the digits once per group using default_rng([125,k]), take the first 524288 flattened pixels, scale by /127.5−1 and split into sixteen contiguous lanes of 32768 pixels. Save extracted numerical source and original hashes. Do not use the digit labels. Each group of four sites receives lane i of prose, lane i of code and lanes 2i and 2i+1 of ink, in an order independently permuted within the group by default_rng([125,k,100+i]). Use the first n/16 groups. This keeps the streams of smaller populations as exact subsets and gives every unit the same exposure. Keep the layout across visits. As in 123, all crossings are learned, excluded externally, with one copy of the last sample as final label.

## Models

All tree methods start from 123 Mode and train continuously on their own trajectories with the same spatial and temporal settings. Exchange affects only base W of tree sites. Do not change the separate Bridge control weights in the 122 implementation (discard its forecasts).

1. Trade as in DESIGN, every nontrivial level. For each 32-tick block, visit levels bottom first, pair neighbors in a random permutation of sites in that level, key 183 as a single advancing generator. Simultaneous release from the starting weights.
2. Private has zero peer learning, identical to 123.
3. Blind uses strength .25 for every contact.
4. Pool moves halfway toward the level's mean starting matrix each block, alongside the usual local update. This gives the average offer immediate access to the whole level.
5. Bias uses Trade on the last column only. The evaluated difference d is the offered bias minus own bias.
6. Shuffle transfers the Trade strengths computed in its own population to random receivers at that level in the same block (separate key 184, same traversal). Each receiver still takes its own offered matrix. Measure whether the match between the current proposal and its test matters.
7. Floor uses Trade at bottom sites only. No peer mixing higher up.
8. Also evaluate a copy with only Trade's issued bottom forecast, zero, previous reading, Pair and Full as in 123. No feedback from these readouts into Trade.

Save per-32-step sensor losses by domain in mixed visits, overall and hidden target errors in spatial visits, matched samples at first, 31, 32, middle and last scored origin per visit for every method, maps and sums needed to reconstruct sampled Trade predictions, offers and chosen strengths by site and block. Check gradients, clock, causality, identical Private, group sampling, hashes, normalization and contact schedule before trials. Verify direct minimization against candidate values, actual weight updates and sample forecasts. Replay every job.

## Decision

Primary is reduction of physical MSE in Mix2–4 pooled by observation separately for prose, code and ink, with paired positive lower bounds vs Private, Pool, Blind, Bias and Shuffle at 32 and 128. A benefit only against Private is consistent with regularization or sample size. A benefit only against Bias does not establish transfer across domains. Require a gain over Floor for a claim about exchanging rules above physical sites and over bottom-only Trade to claim that spatial corrections help this natural task. Report contribution separately. Assess selectivity by comparing mean Trade strength for same format (prose and code versus ink) against other format, overall and by recipient type. Match is measured after learning using evaluator labels. Require positive paired separation at both larger widths. Do not infer learned group structure from selectivity on its own.

Report the 128 minus 16 change in advantage over Private at constant per-lane experience for all lanes and the common first four lanes. Require an increase on both measures for a population-size claim. Check first visit, first 512, final 512, whole visits, combined returns and lifetime. On A, B and Return require continued late improvement over silence and report costs vs Private and all alternatives, including projected MSE on both hidden directions and cost outside them. Late spatial means last 8191 scored origins. Report paired mean, median, worst, wins and unadjusted percentile 95% intervals over twelve source groups with 20,000 whole-group draws, default_rng(927). Treat them as within-source stability checks, not independent document or domain replications. No added tasks or criteria based on observed scores. Record deviations and label follow-up diagnostics explicitly.
