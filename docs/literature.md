# Literature audit (2026-12-04, Asia/Shanghai)

Reading scope is explicit; downloaded does not imply read in full.

| ID | Verified source/version | Read | Consequence and experiment |
|---|---|---|---|
| L1 | Stelter, Wilde, Roessl, Theisel, Anchor Flow Maps; first published 2026-06-11, DOI https://doi.org/10.1111/cgf.70474 | Publisher abstract and introduction | Decomposes the space-time-time flow map into lower-dimensional maps. Not identical to steady 2D streamline rectification. R3 representation comparison is optional and must use equal memory. The program omits three coauthors. |
| L2 | Herkert, Ehring, Haasdonk, https://arxiv.org/abs/2601.18364v1, 2026-01-26 | Abstract | A learned scalar potential enters a symplectic Euler update. This motivates derivative/structure constraints, not a guarantee for arbitrary interpolation of T. R4-01/02. Journal DOI in program not yet independently verified. |
| L3 | Driscoll, Nakatsukasa, Trefethen, https://arxiv.org/abs/2305.03677v1, 2023-05-05; program cites SISC 2024 DOI https://doi.org/10.1137/23M1570508 | Abstract | Adaptive discretization of continuum domains; pole-free rational output. Does not prove monotonicity of a bivariate interpolant. R3-02, only after LUT validation. |
| L4 | Ni, Xing, Li, Wang, Chen, https://arxiv.org/abs/2504.01913v1, 2025-04-02 | Abstract | Wendland C4-derived divergence-free kernels for reconstruction. Changes to compact support remain outside this round. R4 mask diagnosis and next-round note only. |
| L5 | James and James, Mixwell, TOG 45(4), article 79, https://doi.org/10.1145/3811312 | Main sections 3-5, 7.5, conclusions; supplement sections 1.1-1.4; official GLSL; selected figures visually inspected | The regularized invariant and conjugated analytical solution are already published. R2 is independent verification; speedups must be compared with the published Newton path and strong numerical integrators. |

Official paper URLs, downloaded through the workstation proxy:
https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-paper.pdf
and https://graphics.stanford.edu/~djames/wp-content/uploads/mixwell/mixwell-2026-supplemental.pdf.

## Additional search and limits

Searched the terms regularized potential flow brush (2024-2026), Hamiltonian
flow rectification, area-preserving flow-map approximation (2025-2026), and
monotone rational approximation/time of flight. Broad search returned many
unrelated neural flow maps and geometric curvature-flow papers; these are not
evidence of novelty or relevant competitors. No claim of an exhaustive
literature search is made. Primary older sources explicitly cited by Mixwell
include Maxwell's 1869 drift formulation, Lee's *Introduction to Smooth
Manifolds* (2013) for the volume-preserving pullback, and Carlson's elliptic
integrals (1995) for the analytical solver. Those original books/papers have
not yet been read here. Stream functions, time of flight, flow rectification,
and symplectic coordinates are established tools, not new inventions.

The most important novelty constraint already follows from L5 itself: the
same regularized flow admits the published semi-analytical solution. Any
useful result here must be a measured numerical representation, stability or
cost improvement, not discovery of an invariant or existence of a time map.
