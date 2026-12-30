# What objective does a unit without a sense organ need?

29 December 2026. Before trials.

The 105 and 107 units receive both a private next observation and messages about their effects on their neighbors. They can be evaluated against an outcome they do not control. An upper unit sees only messages from below, and it can affect the very evidence on which it is evaluated. Does predicting those messages teach a useful abstraction, or do we need to judge an upper unit by what the recipient of its downward message can do?

## A hierarchy with the same nine coordinates

Keep the existing Fold transformation at every site. At the bottom, coordinates 0 to 3 are the external scalar and three retained values. At an upper site these four inputs instead carry the previous two child ticks from two adjacent children, one number each. Output positions 0 to 3 are the bottom predicted scalar and three returns, or four numbers sent back to the children for their next two ticks in the same order. Two children are consecutive sites starting at an even position. The order within each group of four is earlier left, earlier right, later left, later right.

At **every** site 5…8 travel one site clockwise on that layer and arrive at its next tick. Coordinate 4 is offered to a parent, and the reply arrives at the same phase of the next two-tick group. At the top it returns privately after one local tick. With zero upper layers this is exactly the original synchronous Fold. Compute a parent immediately after its second child tick and before the first tick of the next pair. A parent never changes an already issued child forecast. This idealization assumes a cascade of up to the full height at some boundaries. The spatial grouping, orientation, order and two-to-one clock are supplied, not learned.

For n sensors and h upper levels the layer l has n/2^l sites operating once per 2^l ticks. Relative to n Fold transformations at the bottom the mean count per tick is

    sum from l=0 to h of 4^(−l) < 4/3.

The number of distinct sites is less than 2n. There are four horizontal numbers per operation and one offered scalar plus one returning scalar per non-top operation. The same order of traffic returns in the backward calculation. This count excludes calibration and clocking. The total number of events in a synchronized 64-tick backward block is less than 64 × 4n/3. Extra levels require parallelism or more peak time. No communication crosses a layer instantaneously except aggregation just after the second child tick. No efficiency conclusion follows from the count alone.

## A trap for local prediction

Let y be the four numbers sent down after one parent event and u' the four inputs received at its next event. The local objective fits a separate affine prediction of each u' coordinate from the corresponding y coordinate. Because u' includes the effects of y, accurate internal prediction can be entirely uninformative to the sensors.

For example, choose each child Fold plane on coordinate 0 and leave coordinate 4 invariant. Then u' = y exactly for arbitrary parent messages, including a changing stream. With unit gain and zero bias the parent has zero prediction error. Yet silencing it changes no private prediction. A different child permutation can place the incoming parent number on the exposed output rather than returning it. If the child needs an earlier unavailable input from its sibling, then the parent's value for the child's forecast may be high while the next incoming number is unpredictable. Thus optimizing agreement with the next message and optimizing external predictive usefulness are different operations, even without finite sample error. This is a possibility result. Better agreement in a run does not demonstrate echoing.

## Measuring self-influence

Let a sender at level l issue y at event p. In the next two ticks of its children perturb y and hold unrelated input coordinates fixed. The upper-left 2 × 2 block of ∂u'/∂y is diagonal, each term the child's instantaneous Jacobian entry (4,4). The lower-right block has the same form one tick later. The upper-right block is zero by causality. Only the trace is needed to diagnose direct copying. For a calibrated predictor with diagonal gain G, the directional effect of a small random perturbation on its own target has expected inner product tr(Gᵀ ∂u'/∂y) for independent zero-mean unit-variance perturbations. A near-zero average can hide cancellation. Also measure mean squared diagonal response without gains. Neither statistic measures usefulness to the original consumer. Score that separately by suppressing only the downward messages in a matched frozen replay.

## Which objective?

For a coordinated comparison, retain the exact reverse of the causal event graph over one 64-tick block. All models keep bottom next-observation loss. In the first candidate a higher unit receives only corrections caused by later forecasts below it. In the second, a higher unit also tries to predict its own next four inputs. Treat observed inputs used as targets as constants. The third cuts corrections across downward transmissions but trains the local prediction everywhere, returning its corrections through the evidence from below. Local targets at the top of each time series omit the final unresolved next event. Count the loss terms. Compare to untouched horizontal memory, a pure fixed delay, frozen upper maps and a single upper level. A backward cut and a frozen map answer different questions. A trained lower unit can still exploit a fixed transformation. A sweep of memory length would miss this distinction entirely.

## Removing immediate self-influence

In the next two child ticks, each of the four replies is formed from a child Fold with the matching downward number on input 4. Recompute just output 4 of this Fold, with input 4 replaced by zero and all other inputs held as observed on that tick. Return that single scalar as a counterfactual training target to the parent. This removes the direct effect of the individual downward number, including the effect of crossing the fold. It leaves indirect effects from other ticks, including those from the first half of the pair to the second. It cannot certify causal independence.

In the exact copy example the counterfactual is always zero. The prediction score can then be perfect with zero gain and zero bias. Thus a low counterfactual loss still has no value on its own. Track the mean square of the observed input and of the counterfactual, and the effect of physically cutting the downward path on original predictions. Evaluate the counterfactual on every method for diagnosis. Only the designated treatment learns from it.
