# Can the correction itself organize learning in time?

29 December 2026. Before empirical trials.

A site can record its own inputs and transmit corrections without a central optimizer. Yet in 095–102 every site had to stop at exactly the same time, and each reverse step depended on the synchronous retreat of every other site. Giving each unit an independent buffer is a strong intervention even with identical memory, computation and physical connections.

## A physical constraint

Number forecast origins by t, and let F(i,t) be the last origin of the batch containing t at i. Its outcome is known just before forecasting F+1. During this local flush, i can send corrections for the preceding site. Delivery takes one more tick. The path from i at t through its successor at t+1 can return a correction only if

    F(i,t) ≥ F(i+1,t+1) + 1.

Retention from the same site instead requires equal batch endpoints. The synchronous reference grants cost-free waiting for all intra-batch steps and requires equal endpoints on either kind of edge. A path with zero correction values can satisfy these tests. The tests measure a structural opportunity, independent of message contents.

For independent uniform phases of period L on a chain of d external edges, each waiting time F(i,t)−t is independent uniform in 0,…,L−1. A return needs a descending run with gaps of at least two. Subtract the forced unit gaps from the ordered sequence to count strictly ordered draws. The survival fraction is choose(L−d,d+1)/L^(d+1), zero if 2d ≥ L. Even a single intervening violated inequality destroys the contribution. This result concerns one path, not the ability of alternative delay paths to compensate. A conventional synchronized reverse pass keeps (L−d)/L of these paths for d<L.

## One rule

After a local update, wait for half a buffer of completed records. Then flush as soon as a packet arrives from the immediate consumer, or at capacity. Send the packet even if every correction is zero. At the flush, return through retained coordinates within this private batch and use already received corrections for transmitted coordinates. Drop late contributions. The packet's arrival is itself the trigger. There is no extra computed score, address list, chosen oscillator phase or globally announced batch end.

A pulse moving one site upstream per tick can close a loop unassisted if the circumference lies between half capacity and capacity. With multiple pulses, all separations must lie inside that interval. A shorter ring cannot sustain such a loop without timeouts. For one pulse of period L, the receiver for an external edge closes its batch one tick before the sender. The two newest sender origins can miss the downstream return. More exactly, backtracking a no-wait path from a destination at age a (zero-based since its previous flush), the upstream record is a−2d steps into its local batch if there is no wrap. Thus max(0,L−2d)/L of these paths survive. A time-reversed wave with the same intervals cannot return even one external step when downstream closes one tick later. This is a statement about schedules. The proposed rule need not reach that solution.

## Limits and costs

Keep one scalar observation, four retained and four transmitted numbers, the two orthogonal matrices with one fold, one exposed prediction, squared private error and the old update per 64 examples. A variable batch contributes its actual sum with divisor 64, retaining the old clipping convention. Each site still has a common physical tick, a local buffer, release thresholds and a neighbor at a prescribed distance. Each private reverse computation may traverse up to 64 records between ticks. Four numbers per completed record travel back in bursts of up to 256 numbers plus origin bounds, with one tick of assumed latency irrespective of length. It is crucial to charge the peak work and bandwidth even if amortized loads are small. No claim of biological hardware or a discovered time scale of the external world. Use fixed links here to isolate the clock, relinquishing the search in 101. A successful test would remove an assumption from the repeated mechanism, not solve the emergence of abstract concepts.
