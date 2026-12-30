# What is left over after a local prediction?

29 December 2026. Design before performance trials.

The 114 hierarchy forced the same direction to carry evidence out and receive help. Consider a unit with two internal readings. One reading drives a distant change. The other is driven by somebody else. Why would their directions coincide? Ask a unit to perform the strongest predictive transformation it can locally, spend one input and one output on it, and delegate what remains on both sides. The parent's experience is itself a pair of such unanswered questions.

Let x be the pair received now, y the target pair revealed later. At a sensor y is the next reading. Inside the hierarchy it may differ from the next x. For unit covariance and zero mean, a unit making a single scalar prediction with gain s wants to minimize

    E[(lᵀ y − s rᵀ x)²] = 1 + s² − 2 s lᵀ C r,   C = E[y xᵀ].

The best unit vectors l,r are leading left and right singular directions. Instead of communicating those, the unit sends the orthogonal residual coordinates aᵀ x at forecast time and bᵀ y when targets arrive. Keep predicting the retained detail lᵀ y with the 114 affine fit on x to match controls. Synthesize l f + b h with the parent's forecast h. Whatever a, the squared sensory error equals the squared detail error plus the squared delegated error, by orthogonality of l,b. This is true even if x and y have completely different orientations. No need to send a reward, peek at another site's weights, or solve a global matching problem. Relative to 114 Private this costs a second angle, four decaying products, and a later target scalar per link since today's target can no longer be reused as tomorrow's evidence.

## Why should the unused input help anyone?

For stationary white sensors driven by y = ρ O x + independent noise with O orthogonal, consider the full lag matrix ρ O and its local diagonal block C. Write E for its block from local evidence to external targets and F from external evidence to local targets. Then

    Eᵀ E = ρ² I − Cᵀ C,     F Fᵀ = ρ² I − C Cᵀ.

Exactly the local input that forecasts least inside gives the greatest squared lag response outside. The hardest output to forecast locally receives the greatest response from outside. No knowledge of ρ or O is needed to estimate those directions. For 114's tree with distinct input/output rotations and common gain magnitude, the first local C has one singular value ρ and another bounded by ρ. The second is strictly smaller whenever some coupling actually escapes that pair. Removing the correct local direction on both sides leaves a smaller scaled orthogonal transport on the remaining coordinates. By induction a stationary population with exact moments can recover a full distributed transform up to signs when each gap is strict. Online estimates on moving coordinates may still fail. The proof assumes a correctly grouped tree with one private mapping at each node. It does not imply this works on arbitrary orthogonal dynamics.

## Boundary

Remove transport conservation. A weak private detail with gain .08 can now be less locally predictive than a projection of an upper detail with gain .8, even though the former helps no other unit. More generally identical C is compatible with no external interaction at all, by taking independent subsystems with transition C and compensating noise. A purely private observation can never settle that distinction in general. Measure the failure on the same architecture and on two raw streams. A negative result would motivate actual neighbor evidence for the division of work. SVD is standard. The architectural hypothesis concerns passing both complements as a new prediction problem and learning across the resulting moving interfaces.
