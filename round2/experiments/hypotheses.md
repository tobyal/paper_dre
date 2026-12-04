# Round 2 preregistration (2026-12-04, before candidate screening)

Budget: at most 24 hypothesis groups; no more than three consecutive failures without a new mechanism. Initial groups below; results and deviations are append-only. Reference construction and inherited verification do not count as candidate groups. No selection using heldout.

|ID|Hypothesis and falsifiable comparison|
|---|---|
|B01|Absolute guard is radial time rescaling, with nonzero divergence inside its radius. Compare original expressions and analytic derivative with finite differences.|
|B02|Stable body and separately accumulated world drift remove arithmetic cancellation, but cannot recover quantized input. Same RK4/coordinates/step sequence ideal vs guarded.|
|B03|Scaling g with eps explains some, not all extreme failures; float32, FTZ and world updates must remain separate diagnostics.|
|C01|Quintic streamfunction localization has zero exterior velocity and divergence, but changes full-trajectory behavior. Pilot before acceptance freeze.|
|C02|Cubic/septic seam regularity trades kernel cost against solver error at fixed Rc/R0.|
|C03|Wendland DFK is a smooth conservative baseline, with a different center and stagnation law. Pilot before freeze.|
|C04|Rc in {3,5,7.5,10,15}, R0/Rc in {.25,.5,.75} changes core/compensation tradeoffs; no changing primary Rc=10.|
|D01|Finite compact flow has zero integrated displacement over the complete support capsule; nested quadrature must converge.|
|D02|Full crossing drift has compensating negative mass equal to positive mass; h near zero requires transformed quadrature.|
|D03|Compensation width/peak/energy bounds follow from equal masses; do not claim original theory.|
|D04|Monotone Bernstein weights (m=2/3/4) may improve a frozen Pareto objective at Rc=10. Uniform reproduces C1.|
|D05|Independent validation lengths/h samples may reject apparent design improvements.|
|E01|Capsule culling returns exact zero, saving sparse GPU work at the same model.|
|E02|Analytic entry removes exterior steps without changing drift.|
|E03|Bracket-refined exit removes long exterior tails but adds cost and numerical event uncertainty.|
|E04|Fixed-step implicit midpoint may reduce discrete area/reverse error, but finite iteration and cost may defeat RK4. One bounded step sweep only.|
|F01|Conservative models may improve accumulated geometry versus displacement mask; long-sequence rounding and conditioning can dominate.|
|F02|Equivalent scene wrappers preserve original infinite comb semantics; image differences across models are behavior differences.|
|F03|Persistent GPU buffers/frame loop may expose an application benefit absent in offline pipelines; compare separately.|
|F04|Final combination retains the same-model numerical gate and practical mixing floor.|

Implemented APIs may exist before these groups are run; this is not evidence that their hypotheses passed.
