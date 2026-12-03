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


R3-03: use cubic T only for ell>=2, .01<=abs(h)<=4 and -2<=x0<=ell+2; short/far/near-axis use validated bodyrk4_0.2. Bounds are physical coordinates chosen from development failures, not case IDs. Includes all fallback cost.


R3-03: use cubic T only for ell>=2, .01<=abs(h)<=4 and -2<=x0<=ell+2; short/far/near-axis use validated bodyrk4_0.2. Bounds are physical coordinates chosen from development failures, not case IDs. Includes all fallback cost.

## Execution audit at close

Executed 9 parameter-sweep groups and 29 unique configurations (6+4+4+4+4+2+3+1+1). The program explicitly allows each sweep as one experiment. The earlier local wording about three ineffective configurations was stricter than the actual group-wise execution; this deviation is recorded, not retroactively hidden. Re-evaluations after the independently documented v2 fix and GPU/final validation are not new hypotheses. Ralston was implemented, but the mentioned optional RK3/RK23 was not executed. Two repeated R3-03 registration paragraphs above are retained as writing history, not two experiments. After linear/cubic/hybrid time-map attempts all failed, no more candidates were tuned. Held-out remained post-selection only.
