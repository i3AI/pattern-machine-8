# When a message can change the computation

29 December 2026. Design before runs. The question is whether a distinction learned elsewhere can play the same computational role as a reading sensed here. The 099 unit cannot do this in general.

## A missing operation

Hold weights and all other observations fixed. Intervene jointly on three independent signs x, y and c at distinct sites on the same tick. At that instant each site's output can depend on at most one sign, even though the sign can select the whole matrix. At every subsequent tick each matrix is determined by a fixed private observation. Transmitting, retaining, combining and reading out are affine in the incoming state. Induction gives a forecast of the form

    p = b + u x + v y + w c.

This restriction holds at every width and lag for these interventions. It does not cover paths through intervening learning or changes in later private observations. The experiment will measure the interaction entirely within an update block. With independent signs and target x if c is positive and y otherwise, the conditional mean in the presence of 10% flips and unit polarity is

    0.4 (x + y) + 0.4 c (x − y).

Purely additive prediction has best expected squared error 0.68, while the conditional mean gives 0.36. For unchanged other inputs these are reference risks under fresh independent draws. They do not bound a finite sample or a learner that updates between the interventions and prediction.

## One reflection

Keep the 099 split, forecast and update. Replace private map choice with two orthogonal maps U and V applied in succession. Between them replace just the first component with its absolute value.

    z = U input
    output = V (|z₀|, z₁, …, z₈)

Equivalently a unit learns a plane through the origin and reflects an input on one side through it before a common rotation. The plane can include both incoming and private evidence. The 162 matrix entries match those of the old candidate, with redundant directions, and two matrix applications cost more than one. The operation is continuous. The Jacobian V diag(sign z₀,1,…,1) U preserves lengths off the plane. Choose the positive branch at zero by convention. Return the transpose acting on the nine local and downstream corrections. Energy in each forward vector and the length of each infinitesimal correction including readout are preserved. Gain, stopped gradients and the block boundary still matter. For two different inputs with opposite first signs, squared distance **lost** is exactly 4 |z₀ z'₀|. The loss is zero otherwise. A network can discard distinctions even as a gradient check succeeds. There is no claim that the activation, orthogonality or backpropagation itself is new.

## Can one such operation per site suffice?

Suppose a path carries three signs together. Orthogonally transform them into

    s = (x+y)/√2,    r = (x−y)/√2
    m = (r+c)/√2,    n = (r−c)/√2.

One site folds m, the next folds n. An exposed coordinate aligned with (1,1,−1)/√3 and gain √(3/2) gives

    (s + |m| − |n|)/√2.

If x=y, the folds cancel. If x and y disagree, their difference controls whether the cue survives with positive or negative sign. This realizes the exact choice. Identity or permutation of other coordinates can carry the values between sites. On a directed ring a closer source may use a private return to align its tick. Unused folds can operate on irrelevant coordinates. This is a constructive example, not an initialization or a guarantee of learnability. Test the distinction between finding the circuit and being able to represent it.

## A readout-independent diagnosis

For equal probability over the eight triples, examine the existing forecast's coefficients on cx and cy. Multiply their difference by correct polarity and divide by two. The ideal noisy predictor gives 0.4, any additive model gives zero. Project the forecast on this two-dimensional interaction space and remove just that component. Measure the change in risk over all eight configurations using the same polarity and expected flip rate. This distinguishes a statistically detectable interaction from a useful interaction. A separate fitted head would change the question. Also track when flips of a single source cross a learned plane and the finite distance they lose on the way to the forecast. The same comparison on a rectifier checks whether the unit needs to transmit corrections across both sides.
