# Mixwell Round 3: rotated near-axis accuracy and exterior-tail cost

User request, 2026-12-10: continue the next experimental round. The newly attached
Round 2 task sheet is byte-identical to the previous attachment (SHA256
f663fecc6b65dcf5d7ec37e953dfc8e3fcbcc51b7a828b752c3800b4a3727e44).
This round continues its research question from the actual negative results,
rather than repeating the completed kernel-design search.

Base: 6e39ef5c52275d9469ffd20f544d00ffdb894e7b. Branch:
research/round3-20261210. All new code and evidence live in round3/. All tracked
pre-existing files are hashed in configs/inherited_manifest.json and must remain
unchanged. Experiments run only on ubuntuA6000, using the project .venv. Downloads
use the existing workstation proxy at remote 127.0.0.1:17891. Existing explicit
authorization to publish from the server remains in force.

## Questions and bounded scope

1. Does precise double coordinate construction repair rotated near-axis error
   without confusing already quantized inputs with arithmetic error?
2. How much additional accuracy/reversibility comes from double internal state
   and double world input/output, and what are their actual GPU costs?
3. Can a conservative double capsule predicate enforce zero exterior output?
   Its rounding band must be documented, including any negligible interior
   numerical truncation; it is not a claim of exact real-arithmetic classification.
4. Can the exterior tail be skipped after an ordinary RK4 step has already
   reached the rear exterior, eliminating the expensive 22-step exit refinement?
   The interior step remains approximate. No claim of exact exit localization.
5. Does the frozen Bernstein physical model retain its design advantage when
   evaluated with a solver that passes the new numerical gates?

The continuous models stay fixed: C1 quintic and the Round 2 Bernstein weights.
No new kernel search, support enlargement, midpoint sweep, generic LUT, or
post-heldout tuning. At most 8 primary hypothesis groups. Failure is a valid
outcome; report unresolved references and incomplete requirements explicitly.

## Protocol before candidate search

Verify both previous frozen manifests and rerun the 37 inherited tests. Use the
published Round 2 worst inputs only as disclosed regression/pilot data. Create
new development/validation/heldout data with all-region rotations and seeds
202612101/102/103. Freeze reference, evaluator, data, scenes, thresholds, and
candidate scope before formal comparisons. Only changes fixing an independently
demonstrated framework defect may version the manifest and reevaluate affected
results. Never overwrite earlier manifests/results.

Fresh development/validation each contain 22528 samples; final heldout 24640.
Quick is 2816, smoke 352. Same-model scalar DOP853 remains independent of the
candidate code. Cache keys separate physical model from arithmetic flags, and
include reference and coordinate-transform source hashes. Tightened references
and worst-point checks certify any promotion. Old heldout is not a fresh holdout.

Position limits are inherited unchanged: each region/length P99 <=2e-4,
max <=.002, no invalid/fallback/step failure; zero exterior leakage. Geometry
uses independently qualified finite differences and same-precision naive RK4
alpha=.1 controls. Area <=1.1 baseline plus .01 for float32 output or .0001 for
float64 output; reverse P99 <=1.1 baseline plus .0002; zero trusted folds.
Report excluded geometry and whole-set errors without hiding failures.

Candidate precision modes: coordinate64 + compensated float32; all internal64
with float32 I/O; all internal64 with float64 I/O. Events: naive -1, entry 1,
post-step exterior tail 3. Alpha: .05/.1/.2, fixed bounded grid. A naive control
at .1 exists for every promoted model/precision. No parameter selection using
new heldout. Accuracy and speed conclusions remain separate.

Performance: one EGL context, precompiled shaders, persistent buffers, 5 warmups,
15 randomized alternating rounds, output consumed; sizes 65536/262144/1048576.
Include old E2 and strong original baselines, active/mixed/exterior/ordered/
shuffled/near-axis workloads. Report double I/O costs explicitly. Speed challenge
is 1.5x against same-model same-precision naive control, never weaker B0 alone.

Promoted candidates: independent long sequences (3 seeds, sparse/cluster/cross/
reversal/near-axis, 100 and 1000 strokes; 4096 points, reference subsets >=100),
fixed scene/image comparison and persistent-frame timings. If no candidate
passes, retain a diagnostic choice with failure status and stop optimization.
Lock selection before one new heldout and unseen sequence seed. No reselection.

Deliver code, raw runs, grouped TSV, plots, Chinese report, limits, single-command
smoke/standard/fixed-candidate reproduction, independent worktree verification,
checksums, and direct-server GitHub publication on this branch. Large reproducible
caches stay on server. Preserve all earlier scientific outcomes.
