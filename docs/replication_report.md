# Replication report

This is a numerical replication using the pinned official source. Exact
interactive-demo captures and published-figure parameter matching are PARTIAL.
Every image under outputs/baseline is labeled an official-library reconstruction.

| Stage | Status before freeze | Evidence |
|---|---|---|
| P0 source/environment | PASS, interactive demos PARTIAL | source_audit.md; environment.json; unchanged official GLSL and MIT license; paper/supplement downloaded |
| P1 velocity kernel | PASS | independent ideal formula, limits, covariance, eigenvalues, divergence, scales, CPU/GPU tests |
| P2 finite stroke/reference | PASS with explicitly reported f32 failure domain | 24,576 standard cases; 2,162 unmasked tighter solves; all checked uncertainties <2.36e-10; max 2D-vs-quadrature difference 1.23e-12 on 80 independent cross-checks |
| P3 RDF/composition | PASS | mask boundaries, reverse order, independent infinite-series/comb/TriWave ports, commuting parallel shears |
| P4 images | PASS for reconstructed scenes; exact figures PARTIAL | S0-S5, 512x512, 4 fixed samples/pixel; finite coordinate fields and linear RGB saved |
| P5 gate | FROZEN_NUMERICAL_BASELINE, replication-v2 | 44 frozen hashes verified; v1 preserved; independent framework corrections and full affected reevaluation documented |

## Numerical findings and limitations

The initial uncapped DOP853 cache was invalid on long positive-axis paths.
It and the dependent runs are preserved with superseded identifiers; they
are not the accepted baseline. A step cap and smaller absolute tolerance
were required to resolve tiny but nonzero streamline labels. The final
reference uses 2D DOP853, rtol=1e-10, atol=1e-22, max_step=.5; the tighter
subset uses 1e-12/1e-24/.1. Unchecked samples are explicitly identified,
not claimed to have individual convergence certificates.

The float32 official world-coordinate integrator can become effectively
stuck to the brush for tiny initial offsets during very long strokes.
CPU and GPU reproduce this behavior. A maximum normalized displacement
error around 82.61 was observed in G1 at ell=100; this existing baseline
failure must not be hidden or used to permit new candidate failure modes.
The faithful f64 port has maximum error around .0303 in this standard set.
Per-group values and actual worst inputs are stored in the run JSON files.

CPU/GPU float32 port agreement: P99 about 1.53e-5 over all points, maximum
.004883 on near-axis long paths. On the declared normal diagnostic domain
|canonical y|>=1e-5, maximum .000725, within the original 1e-3 diagnostic
gate. Near-axis cases remain in every position benchmark and are separately
reported. They are sensitive to small inverse-square-root/FMA/rounding
differences; cross-device bitwise equivalence is not asserted.

For regular G0/G3 reference geometry samples, unmasked area errors converge
toward the finite-difference floor (P99 ~8.3e-9 at h=1e-5). The same reference
with the official displacement mask has P99 area error ~.0171 and nonzero
reverse error. This demonstrates a mask effect even with a converged solver.
Near the cusp and strongly stretched trajectories, finite-difference
Jacobians can fail to converge. P5 flags these using the independent
reference before any candidate is tested; raw values remain available.

The GPU source's zero-length masked case returned finite zero on the tested
NVIDIA driver, despite a zero denominator in sdSegment. The shared wrapper
returns identity before that computation and does not assume portable
behavior of the original division. Radius<=0 and nonfinite input are rejected.

The source audit corrects the task's B3 model distinction: the published
insertion/cylinder/removal map is conjugate to the same continuous Sharp
Mixwell flow. Its patched, finite-precision Newton implementation is still
reported separately and is never used as B2 ground truth.

## Final delivery addendum

Research and final diagnostics are complete within the documented scope. See research_report.md. The final suite passes 22 tests with one recorded SciPy long-axis error-norm warning. High-quality output includes 1080p/16 spp and 64/256/1024 spp crops. Exact official figure/demo matching remains PARTIAL. The v2 correction and 690/768 reliable structural subset are documented in experiments/framework_corrections.md. No positional input was removed.
