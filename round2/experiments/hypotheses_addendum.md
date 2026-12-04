# F04 precision ablation, preregistered before execution

The B03 stress data (diagnostics.json, generated before any heldout run) show
rotated L/eps=500 float32 error up to .00232, while the same kernel and RK4 .1 in
float64 are below 1e-5. This motivates one bounded F04 group, not a change to
continuous kernels, benchmarks or acceptance thresholds.

Compare three arithmetic variants of the provisional Bernstein kernel:
(a) float64 initial coordinate normalization and final drift rotation only,
(b) compensated elapsed-time and world-drift accumulation in the float32 solver,
(c) both. Keep alpha=.1 and E2; compare against the existing unmodified baseline.
CPU compiled and actual GPU paths must agree with the independent same-model
reference. Run the same quick gate plus the existing B03 stress cases. Promote
the combined variant to standard development/validation only if quick passes.
If all three fail, stop this arithmetic branch. This does not promise a cure for
world-position rounding between 1000 strokes, input quantization, or chaotic
error amplification. No heldout result has been used or viewed.

If retained, measure its GPU overhead and repeat sequence/render diagnostics;
do not extrapolate old timing or long-sequence results to this variant.
