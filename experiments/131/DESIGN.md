# Can the need to change a rule organize the graph that predicts it?

130's success might only require a shared average. If changes are independent across causes, a two-number wire between any two large regions can be insufficient even though the total tree has ample capacity. For example, if eight independent linear effects have sources entirely on one side of a cut and destinations on the other, a two-dimensional linear transmission cannot simultaneously identify them all. A reordering of the sites can make the same computation local. The actual experimental cuts need not realize this extreme case.

## Proposal

Keep the 129 physical system running. Change the topology of the 130 slow population only. Each physical site supplies 16 entries of a desired weight change Z. Their existing 16→8→4→2 computation is a private subtree. A neighboring pair of these subtrees can predict relationships through a shared parent even if the rest of the world is poorly aligned.

Two randomly paired neighborhoods (two sites each) exchange their most recent 512 Z vectors. For each ordered pair i,j compute 16×16 matrices of lagged association E[Z_i(t) Z_j(t−l)ᵀ] at l=1,2 over each half independently. Drop the first l times per half and average over the rest. Add the two Frobenius inner products between corresponding half estimates and then add directions i→j and j→i. As in the projection rule, ask how much predictive association repeats. Of the three pairings, choose the maximum sum, keeping the current one in a tie. Leave the first site in place and swap its neighbor with the chosen partner, if different. No reset or relocation of sensors. This operation has no clue whether signs agree. It can still fail if measuring association is easier than preserving an active computation.

Carry the moving subtree's three internal levels of local state (projection frames and their statistics, response maps, calibration, actual input histories, previous outside measurement). The parent and above stay at their positions, including their own old histories. Crossed connections can therefore have incompatible coordinates temporarily. Read and write through the same permutation for the entire next 512 steps. Prior released predictions and 130's per-physical-site gains stay intact. The operation cannot alter the underlying selection, imputation, fast prediction or learning of the fast system.

## Resources and limits

A per-site buffer of 8192 doubles per frame for movement, exchange with three peers, twelve directed constant-size lag estimates per quartet at each lag and half. With uniform random pairing across sibling pairs, growth in work and storage is linear, though the constant and exchange are substantial and random global matching is supplied. A permutation could move addresses instead of copying subtree memory. Upper forecast widths and the inference pass are unchanged. Treating 16 entries as one location, the levels at which exchange is allowed, the release clock and candidate formation are priors. The ranking mirrors the association criterion in the tree. It is a test of topology learning outside the base learner, not an emergent decision to grow edges.

