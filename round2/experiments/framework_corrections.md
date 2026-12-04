# Framework corrections and provenance

1. Pre-freeze pilot root bracket: see failures.md. The independent h solver now
   brackets y in [0,Rc] to avoid a rounded positive residual at y=h. Reference
   source hash invalidates every affected cached solve. No candidate result from
   the failed pilot is used.
2. Manifest v1_initial recorded initial numerical inputs, reference, tests and
   thresholds. Version 2 completed the evaluation-driver and scene-protocol hashes
   **before formal search**. The initial file remains in configs. No candidate
   thresholds were relaxed, no new heldout output was viewed.
3. The supplementary finite-displacement integral initially sampled x in [0,40]
   for L=20, Rc=10; that omitted the rear cap. This domain is invalid for the
   claimed zero-total-displacement check. The entire old output is retained as
   conservation_v1_partial_domain.json and excluded from scientific conclusions.
   Version 2 uses the complete rectangle [-10,30] x [-10,10], adds a 512²
   quadrature and adaptive boundary subdivision, and reevaluates all three models.
   This supplementary driver was not in the core frozen acceptance manifest;
   its correction does not change the position/geometry/behavior acceptance tests.
   Both evidence versions are retained; artifact hashes identify the final driver.

No modification has been made to any Round 1 frozen file, result, tag, or official
upstream source. Candidate build artifacts are isolated in round2/build. Experimental
driver extensions preserve the version-2 core manifest; changes to a frozen file
require a new manifest and reruns of every affected method.

4. Geometry manifest v3: independent scalar DOP853 plus variational J reproduced
   the non-unit coarse finite-difference determinants near the cusp even for the
   continuum flow (geometry_v2_defect_evidence.json). The former error-relative
   convergence allowance was invalid. Reference-only qualification now checks
   condition number, reference FD-vs-variational agreement and distance to the
   cusp; actual candidate FD spread must be below an absolute .02. All promoted
   numerical methods were reevaluated under v3, with v2 results archived. Frozen
   acceptance tolerances were not relaxed.
5. C02 cubic variational qualification ran beyond 15 minutes on four owned workers.
   The branch already failed the frozen >=10% design-improvement challenge. Its
   geometry remains UNRESOLVED; cubic/septic position sweeps are retained without
   claiming full structural acceptance. The stopped jobs were verified to belong
   exclusively to this project (c02_reference_budget.json).
6. Uniform finite-map quadrature and the 18-level adaptive curve can miss extremely
   thin near-axis features. These are retained as underresolved measurements.
   conservation_refined.json adds the same-domain y=+/-10t^4 quadrature, smaller
   RK4 steps, independent near-axis probes, and adaptive subdivision with an
   explicit 42-level/representability stop reason. It does not alter the frozen
   core-mixing floor or select on heldout data.
7. The F04 variants are optional arithmetic paths. Generated shader source for the
   original C1, C3 and Bernstein baselines is byte-identical to commit 807b9b4;
   baseline_implementation_unchanged.json records the hashes. No hidden baseline
   replacement was made when adding precision options.
