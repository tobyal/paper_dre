# Failures and unresolved requirements

2026-12-04, pre-freeze pilot: the independent h-quadrature root bracket [h,Rc]
failed near the support boundary because the residual at h rounded positive.
The mathematical root lies in [0,Rc], so the lower bracket was replaced by zero
and xtol tightened to 1e-24. No acceptance thresholds or candidate were changed.
The failed pilot log is retained as pilot_failed_bracket.log. All affected
reference caches are signature-invalidated by the source hash.

Literature access: Pixar Kelvinlets and SharpKelvinlets paper.pdf URLs redirect
to an HTML technology page; not counted as full-text reading. UCL download10.pdf
returns HTTP 403 via the required proxy; indexed original pages can be read on
the search service, but a local complete copy has not been verified. Lu et al.
2012 publisher full text is not yet acquired; the coauthor's formula exposition
and Oseen 2018 full text are read separately, not substituted silently.


## Final measured acceptance audit

The locked simple C1 is a diagnostic fallback. No optimized candidate passed all local hard gates. The model-design improvement is not a complete-method acceptance.

- **REJECT_FULL_ACCURACY** {'family': 'bernstein', 'rc': 10.0, 'r0': 5.0, 'a': [0.13437948281744821, 0.04548825115246455, 0.8201322660300873], 'coordinates': 'float64', 'compensated': True}: ['development:reverse', 'development:support leakage', 'validation:support leakage']
- **REJECT_FULL_ACCURACY** {'family': 'bernstein', 'rc': 10.0, 'r0': 5.0, 'a': [0.13437948281744821, 0.04548825115246455, 0.8201322660300873]}: ['development:reverse', 'development:support leakage', 'validation:reverse', 'validation:support leakage']
- **REJECT_FULL_ACCURACY** {'family': 'quintic', 'rc': 10.0, 'r0': 5.0}: ['development:support leakage', 'validation:support leakage']
- **REJECT_SPEED_CHALLENGE** C1 E2, active, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** Bernstein robust E2, active, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** C1 E2, mixed_lengths, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** Bernstein robust E2, mixed_lengths, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** C1 E2, compact_mixed, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** Bernstein robust E2, compact_mixed, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** C1 E2, spatial_sorted, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** Bernstein robust E2, spatial_sorted, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** C1 E2, spatial_shuffled, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** Bernstein robust E2, spatial_shuffled, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** C1 E2, near_axis, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT_SPEED_CHALLENGE** Bernstein robust E2, near_axis, 262144 samples: Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.
- **REJECT** Fixed-step implicit midpoint: All three quick alpha=.05/.1/.2 position gates failed; not promoted using area alone.
- **UNRESOLVED_REFERENCE_GEOMETRY** C02 cubic/septic structure: Independent variational qualification exceeded resource budget for a design branch already rejected; positions retained, missing structure not accepted.
- **REJECT_FULL_ACCURACY** Final diagnostic C1 heldout: {'position': 'REJECT_POSITION', 'structure': True, 'operation_support': False, 'retuned': False}
- **REJECT** Unconditional long-sequence reliability: Dense/near-axis 1000-stroke errors remain material; inspect independent reference subsets and all three seeds.
- **INCOMPLETE** Full-text novelty clearance: Kelvinlets/Lu full texts unavailable; Darwin complete local copy not verified. No exhaustive novelty claim.
- **UNMEASURED** Hardware occupancy/register/branch counters: No hardware profiler measurements; GPU timer queries are measured separately.

Additional retained failures: uniform finite-displacement quadrature missed the thin near-axis contribution; v1 partial domain omitted the rear cap. Both are superseded with explicit records. Geometry v2 incorrectly qualified cusp-crossing secants; v3 independently qualifies and reevaluates affected promoted methods. The final adaptive boundary check converged with up to 40 levels; old 18-level output is not a converged result.

Independent crop references and some geometry calculations exceeded the screening time targets. Actual time/process budgets and aborted own-job metadata are retained. Exact original Figure/Demo matching remains PARTIAL.
