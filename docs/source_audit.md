# P0 source audit

Authoritative checkout: `upstream/mixwell-2026`, commit
`33d1a1c305628511510e1b7340652b8919c93e34`, MIT; original copyright headers
retained. Sources: https://github.com/dougjam/mixwell-2026 and its REPLICABILITY.md.
The published GLSL path is `public/code/glsl/`, not a top-level code directory.
The original source is included unchanged at compute-shader compile time.

## Material correction to the supplied program

Main paper section 4.1, equation (24), identifies Sharp Mixwell body velocity
as the pullback of cylinder velocity under the area-preserving insertion map.
Its stream function `h = y R / sqrt(R^2+1)` is explicitly printed on page 7,
above section 4.2. This invariant is **already published**.
Supplement page 1, section 1, explicitly states that Newton-based Mixwell
advection evaluates the same underlying flow as the Sharp Mixwell brush.
Thus the program's blanket classification of B3 as a different continuous
physical model is incorrect for the insertion/advection/removal combination.
Untransformed cylinder flow is different; the published conjugated flow is not.
Finite precision and the singularity patch do change the numerical result.
We keep B3 in a separate technical table and do not use it as the reference,
but do not claim that its discrepancy proves a different physical model.
R2 must be presented as independent verification of published mathematics;
time rectification and analytic-flow existence are not novel contributions.

## Call graph and source details

In `public/code/glsl/MixwellBrush.glsl` (468 lines):

- `sdSegment` line 15 computes a projection with no zero-length guard.
- `rdLine1DS` line 200: three fitted regions; near-axis height is regularized
  with 0.002, breakpoints 0.8220844420096408 and 6.50416858646776.
- `rdNonpareil`, `rdGelGit` compose infinite parallel shear displacements.
- `getMixwellBrushMatrix` starts at line 314: inverse-square-root implementation,
  absolute `max(R2,1e-20)` guard, `R=R2*invR`; inputs are world coordinates.
- `rdMixwellBrushAdaptiveMidpoint` starts at line 342: reverses b to a,
  uses alpha=0.10 and `min(distLeft,alpha*max(eps,R))`, two matrix evaluations
  per iteration, updating world point and moving brush independently.
- `rdSegmentMBrush` calls the unmasked midpoint; `rdSegment` applies the
  original 5r-to-10r displacement mask and early rejection beyond 10r.
- `rdTriWave` visits segments in reverse order and updates the query point.
  This revision includes explicit checks for invalid influence bands and
  degenerate wavelengths. `rdTriWaveComb` also guards nonpositive comb gaps.
- Full `Mixwell.glsl:880` `rdSegmentM` rotates the point, calls
  `mxwAdvectPointScaled` with `insertRemoveTine=true,applyPatch=true`, rotates
  back, and adds the brush movement. No candidate modification is applied.

The C++ port preserves scalar arithmetic and uses f32/f64 template types,
no fast math, FMA contraction disabled. NVIDIA GLSL uses driver arithmetic,
including its inverse-square-root approximation and permitted contraction;
bitwise CPU/GPU identity is not assumed. Iteration counts come from the
uninstrumented algorithm's CPU profiling output, not GPU profiler measurements.

## Access and reproduction scope

Main paper and supplement downloaded through the workstation SSH proxy and
extracted with system Poppler. Read main sections 3-5, 7.5, conclusions and
supplement sections 1.1-1.4; page 7 visually checked for the formula above.
Shadertoy URLs sfGGzV, WcdXDn and NfK3RK failed the web fetch on 2026-12-04;
the exact browser demos and camera/interaction parameters remain unverified.
Our offline scenes use official GLSL and explicit deterministic parameters;
they are labeled **reconstructions based on the official library**, not
pixel-identical reproductions of published figures.

## Environment

Remote Ubuntu, Xeon Platinum 8352V, 144 logical CPUs, approximately 503 GiB RAM,
four RTX A6000 48 GiB. EGL selects a real NVIDIA RTX A6000, GL 4.3 NVIDIA 595.84.
Other users have GPU workloads; no clocks or global configuration is changed.
See `experiments/environment.json` and install log for exact versions.
All installs were confined to `.venv` (inheriting pre-existing site packages).
The parent directory has an unrelated Git repository; this project has its
own repository and branch `research/round1`.
