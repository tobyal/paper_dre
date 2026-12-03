# Registered hypotheses (after replication-v1)

H1 / R1: standard integration can change the cost/accuracy tradeoff without
changing the physical kernel. Sweep midpoint alpha .025/.05/.1/.2/.3/.5;
RK4 .1/.2/.4/.8; Ralston2 and RK3 .05/.1/.2/.4. Compare the same compiler,
precision, workload and mask. Each sweep is one registered experimental group;
every parameter gets its own result row. No expected speedup is guaranteed.

H2 / R1-05: evaluating the body-frame derivative without subtracting two
nearly equal floats avoids the world-coordinate sticking observed in B0.
Test body midpoint .025/.05/.1/.2 and body RK4 .1/.2/.4/.8. Costs include
the world-drift accumulator. Preserve the absolute official guard after
normalization. Risk: far-field cancellation and accumulation roundoff.

H3 / R2-05: projecting the final y onto the initial invariant reduces
cross-streamline error. Test only after ordinary integrators; projection is
not presumed to preserve area or improve position. All same acceptance rules.

H4 / R3-01: a general 2D table of the independently sampled time function,
monotone interpolation and inversion of the same interpolant may amortize
long-stroke integration. Test fixed grids 64/128/256 with recorded domains,
bytes, offline cost and fallback. No online reference lookup is permitted.
The same continuous solution is already published; this is a numerical
representation experiment, not an analytical novelty claim.

H5 / R4-01/02: derivative errors j=V*T_x explain area distortion of the LUT.
If table interpolation fails accuracy or structure gates, reject it and
record the failure; do not relax limits. Optional higher-order fits depend
on the observed error mechanism and remaining budget.

Stop/change route after three ineffective configurations where they test
the same hypothesis. Preserve each result and its failure reason. Final
heldout is used only after choosing a fixed finalist; no subsequent retuning.
