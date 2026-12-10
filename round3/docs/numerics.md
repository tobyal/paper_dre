# Arithmetic and exterior-tail semantics

This round keeps both physical kernels fixed. A positive model-design result from
Round 2 is not a numerical acceptance. A full64 interface changes arithmetic
precision and memory traffic, not the continuous velocity; its cost is explicit.

With q outside the rear of a compact circle (qx<0 and |q|>=Rc), v=(-1,0) and
u=0. Every future ordinary RK4 stage remains in the exterior. Returning the
accumulated drift at that point is equivalent to evaluating the remaining zero
world-velocity stages, up to finite accumulation. This does not identify the exact
interior exit time; the accepted last step retains ordinary RK4 truncation error.
The comparison to entry-only RK4 tests this specific discrete equivalence.

The double capsule predicate uses a conservative inward band
32*epsilon64*(1+|rx|+|ry|+L/eps). The band is a declared numerical truncation near
the support boundary, not exact geometric arithmetic or a changed radial model.
It returns zero on the estimated exterior and a tiny adjacent interior strip.
The velocity and its first derivatives vanish at Rc for the quintic/Bernstein
models, so this is tested against same-model reference error and boundary probes.
Its guarantee is limited to the finite declared input domain; overflow, excessive
translations and hardware underflow must not be silently treated as solved.

The coordinate dot products use GLSL precise double intermediates to reproduce
the independent non-fused float64 transform. This targets consistent coordinates;
it does not mean disabling FMA universally improves accuracy. NVIDIA's official
[floating-point guide](https://docs.nvidia.com/cuda/floating-point/index.html),
read 2026-12-10, sections 2.2, 2.3 and 3, explains rounding/order differences and
why a fused multiply-add can reduce cancellation. Compiler choices are not novel.
The Khronos wiki precise-qualifier page was inaccessible through the web reader;
do not claim its full text was verified. Actual GLSL compilation and GPU probes
are recorded separately.

Reversibility can still fail when the final world position loses the tiny
transverse offset required by an ill-conditioned inverse. Promoting only internal
arithmetic cannot restore bits discarded in a float32 inter-stroke buffer. Even
double I/O is finite and offers no global bijection or arbitrary-sequence proof.
