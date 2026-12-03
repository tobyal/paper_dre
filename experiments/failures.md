# Failures and corrections

## Initial DOP853 long-axis reference (prefreeze)

The first reference implementation used uncapped max_step. On a positive
axis trajectory approaching the center, an absolute tolerance can permit a
large step to cross the equilibrium and then diverge on the negative branch.
Example: q0=(1,0), ell=100 produced x1=-27.87057, whereas max_step=.5/.1
produced x1=4.66333695e-44 / 4.66333682e-44. This is a reference defect, not
an official-solver error. Those initial numerical scores are superseded.
Reference generation was corrected **before P5** to cap all steps at .5;
near-axis samples and a stratified subset use .1 and tighter tolerances.
Previous cache and run logs are retained. No candidate was evaluated.

## Shell transport

PowerShell stdin added a final carriage return to initial multi-line SSH
scripts, producing a final-command exit 1 after the computations had succeeded.
The transport now strips CR before bash. This is recorded separately from
experiment process failures; the old shell exit is not represented as success.

## Research and delivery findings

- Framework v1 used GPU geometry limits for CPU and accepted a false finite-difference plateau. Independent reproductions, version bump and all 24 reruns: framework_corrections.md. Both versions remain available.
- All world-coordinate midpoint/RK/Ralston changes except the identical control violated one or more fixed constraints. Projection also failed; body-frame RK4 was retained. Parameters and all violations remain in run metrics and results.tsv.
- Linear LUT64/128/256 violated 386/378/220 constraints, derivative-constrained cubic 60, and hybrid 34. Rejected despite CPU throughput gains. No failed LUT was promoted to GPU.
- Native libraries named lut.so/cubic.so shadowed Python wrappers in a new process (hybrid_import_failure.log). Renamed to _native_lut.so/_native_cubic.so and preserved legacy binaries; fresh-process import regression now passes. This did not change algorithms.
- Original guarded stress diagnostic subtracted nearly equal A and 1 at an extreme tolerance, causing numerical noise/stalled work. Only this project's verified stress workers were stopped. The stable independent guarded RHS lives in scripts/stress_and_composition.py; ideal frozen B2 and standard caches were unchanged. See stress_guard_diagnostic.json and stress_guard_interrupted.log.
- Initial large GPU workload run used separate context objects. Reran in one shared EGL context with CPU output spot checks; gpu_workloads.json is authoritative, gpu_workloads_initial_contexts.json remains historical. Shared-host time drift remains visible in samples.
- 100-stroke compositions still amplify finite-precision error; the official displacement mask itself is not area preserving or reversible. Extreme absolute-guard results disagree with the ideal scale-invariant model and are reported separately.
- 64/256 spp crops were not fully converged at sharp boundaries. Added 1024 spp; decreased differences indicate a trend, not exact color ground truth.
- One SciPy warning in the ell=500 axis test is retained in pytest_final.log; independent axis checks and all 22 tests passed.
