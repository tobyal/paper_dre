# Framework correction before continuing candidate search

Version 1 had two independently demonstrable evaluation defects.

1. The CPU sweep applied GPU-derived area limits. The bitwise-identical CPU
   `midpoint_0.1` control failed those limits, although its displacements were
   exactly the CPU baseline. CPU limits now use the same-backend B0 and the
   already frozen floor/rho rule; no floor is enlarged. An identical-control
   acceptance assertion prevents recurrence.
2. Reference finite differences on q=(10,0), ell=20 produced determinants
   3.2634e-5, 3.3280e-5, 3.5229e-5 at h=.003/.001/.0003. These form an
   apparent plateau, but the exact unmasked flow has determinant one.
   The original refinement-only reliability criterion was insufficient for
   strongly stretched trajectories. Reference validity now also requires
   agreement with the exact unmasked determinant and convergence at the
   actual scoring step. Both mask modes use the same paired unmasked
   validity mask. All excluded points remain in position/invariant metrics
   and in raw geometry output; no candidate-specific sample is removed.

Old framework files are preserved under `experiments/framework_v1/`, Git
tag `replication-v1` remains intact, and all old candidate runs remain on disk.
The new manifest is `replication-v2`. The CPU sweep is rerun in full, and GPU
evaluation starts only against the corrected framework. This correction is
not a change in the physical model, error targets, or test inputs.
