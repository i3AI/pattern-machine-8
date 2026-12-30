# When prediction changes the data

Design check, 29 December 2026. No scored trials. The central uncertainty is whether the same predictive circuit can train on the experience it chooses and remain useful when its options change. Keep the sensor objective and the existing operation for sending changes backwards. No added policy or reward model.

## A tempting experiment with a false positive built in

In the simultaneous four-link task of 105, a hidden sign x or y is selected by a visible cue c. A fixed polarity π and a fresh noise sign f with mean 0.8 multiply the chosen sign. To request goal g, set the available source with largest absolute forecast derivative to g times the sign of that derivative at the origin with both sources zeroed. No intervening observations are available. Let j be the truly selected source and s the sign of the chosen derivative.

For a fixed network, state and cue, the address is identical for g and −g. Conditional on choosing j, success has probability (1 + 0.8πs)/2, independent of g. If the wrong address is chosen, success has probability 1/2 for either goal. On a paired observation with the same independent noise, reversing g reverses the commanded value exactly. Thus success on opposite signs is not independent evidence that another ability survived. Different streams of goals can nevertheless change what is learned. A persistent successful action can bring the expected goal-aligned outcome close to 0.8. Even the best constant fit then has mean squared error near 0.36 on that distribution without knowing anything about the cue.

## A stronger change of affordance

Remove control over x and y. Now make both visible and allow only c to be set. The controller must infer which direction to change c from x and y together. Use informative cases x ≠ y, and report all cases too. A constant action gets half of the informative goals. With the correct relationship and no noise information the ceiling is 0.9. This query is available in 105. No learner sees the identity of the selected source as a target. In a common diagnostic run evaluate both interfaces from *identical preceding sensor data* for every model, with each network's own learned maps and calibration. Also test prediction on randomly drawn new examples from the same law, including predictions for the less familiar sign combinations. A different goal sign alone counts as one test.

## Separating policies from evidence

An action that brings the actual world closer to a fixed goal changes how often different observations and outcomes occur. The goal is external to the learner, so learning from a diverse sequence of goals may be a simple way to keep the stream informative. Compare control from one's own predictions under repeated and independent desired signs. A passive comparison learns on unaltered observations. Another can replay the address and sign chosen by the persistent controller in the preceding block of the same world and section, breaking the tie to the current independent cue and keeping command frequencies closely matched. Recompute all outcomes from the *executed* actions and the same underlying noise. That comparison preserves action statistics with a lag. It changes the relation to the cue and the resulting outcomes. It is not an exact matched distribution of every input.

One further control leaves the working controller intact but substitutes independent choices at randomly selected times. Before adding a mechanism that regulates exploration, check whether ordinary goal diversity already suffices. Use all other readings and the live maps exactly as in 105. Never use a future outcome for a decision. If all choices are made at every tick, several commands can be pending, and a likely source of apparent gains is leakage from the previous prediction's target at the boundary. Resolve a pending consequence, expose only available measurements, choose an intervention, then use the final reading vector to settle the previous step and issue the next forecast. Keep the chronology check by intervention at a release boundary.

## Cost of asking

A forward and backward query over the supplied horizon at every tick could be substantially more expensive than a normal predictive update. The gradients for all sections can be evaluated in parallel because the query's directed receptive field is shorter than the spacing between endpoints. This is a test of whether a common rule can sustain continued use. It does not solve amortization, discovery of action coordinates, choice of a goal, or choice of horizon.
