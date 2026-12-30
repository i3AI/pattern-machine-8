# Memory at the point of prediction

29 December 2026. The 117 failure was not that an angle could never express a delay. At the starting rotation a chain of L sites passed only 2^(−L) of its squared response at the current tick. The directions to be retained had to be discovered through that chain. What if every consumer can ask its own temporal question without changing when evidence travels?

## Move the filter

For a fixed mixing vector a and a linear temporal filter H, H(aᵀx) = aᵀH(x). This does not authorize commuting arbitrary different filters through one another, or commuting changing weights with history. It suggests an architecture. Preserve the tree of immediate scalar evidence from 116. Place memory in the computation made by each receiver. There is no temporal transformation between instantaneous spatial inputs and the root inputs. At fixed angles, the gain from a correctly aligned unit direction to its corresponding root coordinate can be one at any depth. Whether a learner actually finds this direction remains an empirical question.

At a site with two inputs x, keep two numbers m. Use the same learned scalar r for the two inputs here. Different sites can set different r. Before the observation changes these numbers, form

    f = wᵀx + vᵀm + bias
    m_next = r m + sqrt(1−r²) x.

The root makes two forecasts from the same inputs and state. It also has only one r. At zero the memory records the preceding input exactly. A positive r favors smooth histories, a negative r alternating ones. Squared impulse weights in each memory sum to one for a fixed r. This is a constrained family with an explicit present and a single shape for the past. It cannot represent arbitrary delays. The time evolution does not alter the sensory loss identity.

The derivative d of memory with respect to a common additive offset to the sequence of r values, holding observations and received messages fixed, obeys

    d_next = m + r d − r x / sqrt(1−r²).

For local error e = target − f, the direction of improvement for r is e vᵀd, summed over the two root predictions there. Use that derivative only at the site that made the forecast. No differentiation through spatial changes or through the learning algorithm. This leaves open the possibility that an uninformative local predictor will fail to choose the timescale that would help distant consumers.

## A history can matter even to an instantaneous message

An ordinary site chooses its two angles using the same disjoint exterior measurements as in 116. Let Y be the other sites' projected next target and X their projected present signal. The unit receives its target pair y after predicting. Keep a third memory M using the same filter as m on X. Accumulate two columns of lag products per spatial decision.

    evidence direction from [ x Y, m Y ]
    target direction from   [ y X, y M ]

Use the sum of the two symmetric cross-window products for each matrix. If W and V are the two window averages, take (W Vᵀ + V Wᵀ)/2 and otherwise keep the 116 update. There is no cross term between the two columns. This allows a direction to be selected for either immediate or delayed consequences. The history in this teaching rule changes only the *subsequent* spatial maps. The transmitted scalar itself has no direct time filter. A comparison retaining prediction memory but dropping the second column distinguishes the role of time in deciding what to send.

## What would change the architecture?

First check whether the unit regains 116's seven-level skill on the same changing delays as 117 while using its memory when necessary. An ordinary preceding sample may be enough. Test temporal adaptation separately using a signed finite window the unit is not told about and cannot fit exactly. Make the useful window reverse sign without a label. Compare to both signs of fixed retention and to a rule with no history in its spatial learning. Because a smoothed target can be forecast partly from its own past, require that removing the path across the two halves costs real accuracy. A favorable result still leaves one supplied spatial grouping and only two outer effects. It would not establish autonomous event segmentation.
