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
