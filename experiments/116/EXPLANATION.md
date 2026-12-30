# Why could two weak routes help each other?

Exploratory calculation after the registered 116 trials. This explains an advantage available to both measurement rules in the sparse process, and the noise penalty of the random route. It is not a convergence proof for the online learner.

Consider one site in the left half during A. Let a be the true input direction of the left half and b the true output direction of the right half. Let P project the current left sensor vector onto this site's two inputs. Its rows have support only inside this site. Let w denote the current top target direction of the right half and v the part of the top left target direction supported outside this site. In Reuse the measurement of future observations is

    s = wᵀ Y_right + vᵀ Y_left.

The sparse process has no within-half lag and the left-to-right lag matrix is .8 b aᵀ. With fixed maps at stationarity this gives

    E[(P X_left) s] = .8 (bᵀ w) P a.

All the remote uncertainty about which direction matters is in **one scalar**. Unless that projection vanishes, the two-coordinate direction of the answer is already correct in the available input span. The estimator uses an outer product, so even the sign does not matter. For the target side, interchange input and output and use the reverse leg, which changes the sign. The same argument holds in the opposite half. This explains why the site does not need the other half's coordinates or a good existing forecast, although it still needs a measurement path.

With exact fresh moments, nonzero overlaps throughout, and no carryover from earlier maps, lowest pairs can recover their correct directions in one simultaneous update. At the next update each pair above them already receives the span needed to do the same, up to signs. After depth minus one rounds the correct span reaches the top. This idealized induction does not describe the empirical update count. The trial uses noisy half windows, shared observations and .75 retention of older moments expressed in moving coordinates.

For Reuse, the stationary variance of s is ‖w‖² + ‖v‖², between one and two. As the right route improves, the squared signal multiplier (bᵀ w)² can approach one without increasing that bound. For Random the expected squared multiplier over signs is already one. But variance of s is the number of exterior sensors. Most of that measurement can be unrelated noise. Normalizing both signal and noise by the same factor cannot close the gap.

Two limits matter. A learned route exactly perpendicular to the needed direction produces no clue in that direction. And if there are multiple independent outgoing effects, E[(P X) s] is a **sum** of differently weighted directions. Matching one projection does not give the whole external covariance. This rank-one explanation is sufficient for the clean case. B and Even contain other couplings and the proof for A does not establish their behavior. The changing text and handwriting streams offer no such guarantee.
