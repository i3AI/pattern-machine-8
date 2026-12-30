# What does this wire mean to somebody who never used it?

29 December 2026. Design before trials. A local orientation problem can masquerade as a failure to discover a common computation. Conversely, exact success on an artificial rotation can masquerade as a common computation. Separate the two.

## The ambiguity

Let m_i be site i's four public outputs. Insert an orthogonal map R_i on those outputs and R_iᵀ on the corresponding inputs to site i+1. Rotate the stored outgoing state too. Forecasts and behavior are identical, including the Fold operation. With a general change of transmitted coordinates and a fixed unmodified receiving unit, they need not be. Thus neither equality of forecasts nor a unit's sensor prediction objective identifies the basis of a message. At an unfamiliar boundary, matching independently sampled public vectors by their covariance alone can leave all signs undetermined, and even every rotation when the covariance is isotropic.

## A local description in terms of interventions

Each site already knows its 9 × 9 instantaneous Jacobian J = V diag(sign(z₀),1,…,1) U. Split its output rows into public m and retained h, and its input columns into retained h, private scalar x, and public input p. During the unit's ordinary history consider an infinitesimal pulse on either x or one of the four p coordinates. Record the effect on m immediately, and at later lags through h only. No actual pulse, goal or new private target enters the stream.

For input block a = (x,p) at tick t the response at lag 0 is J_ma(t). Initialize H = J_ha(t). At lag l > 0 the response is J_mh(t+l) H. Then replace H with J_hh(t+l) H. Average these responses over local history separately by lag. Write A_i(l) for the first column and B_i(l) for the four remaining columns. These are local linearizations evaluated on actual trajectories. A scalar forecast readout never recurs. Only the hidden four coordinates recur locally.

Use two integer indices for a description F. Depth d counts earlier public edges and lag l is the additional private wait beyond travel. Start at F_i(0,l) = A_i(l). Repeat one operation, sending only fixed-size descriptions one neighbor forward.

    F_i(d,l) = Σ over u=0…l of B_i(u) F_{i−1}(d−1,l−u)

The mean of products need not be the product of means. A conditional distinction may have a zero mean derivative. This describes a unit's responses in a coordinate system grounded in past sensor changes. It is deliberately an approximation to the full path derivative. A depth-zero comparison keeps only the private pulse. No identity, task label, population statistic, shared samples or orientation is used by the recurrence. It does assume corresponding direction of travel, positive sensor orientation and a common tick and lag range.

## Why compare descriptions?

A rotated copy has A'_i = R_i A_i and B'_i = R_i B_i R_{i−1}ᵀ at every lag, by cancellation through local history. The same statement therefore holds for F'_i = R_i F_i by induction. Stack the columns in the same order. Given descriptions of a donor D and the old sender L, compute the orthogonal T minimizing ‖T F_D − F_L‖². If F_L F_Dᵀ = U Σ Vᵀ use T = U Vᵀ. Do not exclude reflections. The four directions are identified for exact copies if F_D has row rank four. This follows by multiplying the zero residual on the right by a right inverse. At lower rank arbitrary rotations on the unused subspace also fit. Report rank and conditioning. No exact-copy guarantee exists for independent trajectories. A sign reversal of all local sensors is different from changing the basis of the public message.

A relay with A_i = 0 and B_i orthogonal cannot align itself from private effects at any lag. If its predecessor has a full response basis, one propagation supplies a full basis to the relay. A chain of three such relays needs three steps. Conversely, a pure interaction m = xy between independent symmetric inputs can have zero mean derivative with respect to either one. This is a limit of the proposed description even with unlimited training. The registered evaluation should include behavior that requires a nonlinear relationship as well as immediate evidence transfer.

## Decision

Orthogonal alignment and impulse responses are ordinary tools. The candidate mechanism is to exchange local response descriptions recursively so an unfamiliar neighbor can interpret a learned code without examples shared between the two networks. Keep the original forecasts and action interface fixed. Directly exchange a section, score the original living reader before it can adapt, then compare to a privileged orientation from true message pairs on a separate common sequence. Matching predictions only on a new fitted head would leave the question unanswered. In a ring, exchange both boundaries and isolate which one affects the tested forecast. Charge the signaling and computation required to maintain the descriptions as well as the four-by-four conversion.
