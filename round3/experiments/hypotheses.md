# Pre-registered Round 3 hypotheses (2026-12-10)

- H00 inheritance/reference: old hashes and tests remain valid; reproduce published
  near-axis failures before changing candidate code. Old heldout is regression only.
- H01 coordinates/support: precise double transforms, compensated float32 drift,
  and a conservative double capsule guard eliminate rotated coordinate cancellation
  and exterior leakage within frozen position limits. Compare old robust variant.
- H02 internal precision: double state with float32 I/O reduces solver error but
  cannot recover world-coordinate bits lost between strokes. Compare H01.
- H03 world precision: double I/O plus double state improves actual composition
  reversibility; cost and output semantics must be measured, not hidden.
- H04 exit cost: an ordinary accepted RK4 step followed by rear-exterior analytic
  tail skipping avoids the 22-step exit refinement cost. Compare naive/entry/old E2
  at identical model, precision and alpha. It is not exact interior event solving.
- H05 model transfer: fixed Round 2 Bernstein weights retain their physical design
  behavior under any numerically passing solver. No weights/Rc/R0 optimization.
- H06 sequences/application: accuracy advantages survive fresh 100/1000-operation
  paths and fixed-scene rendering; preserve all failures and no real-time promise.
- H07 final: lock selection before the new 202612103 heldout and unseen paths;
  report all failures without retuning, reproduce in an independent worktree.

Bounded grid: 3 arithmetic modes x events {-1,1,3} x alpha {.05,.1,.2};
screen C1 first, transfer only passing Pareto implementations to fixed Bernstein.
At most 8 primary hypothesis groups. Stop a branch after 3 equivalent failures
with no new mechanism. Reference/measurement work is not a hidden candidate search.
