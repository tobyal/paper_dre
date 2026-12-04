"""Produce explicit acceptance/failure records from immutable measured results."""
import json
from round2 import ROOT

def read(name):return json.loads((ROOT/'experiments'/name).read_text())

def main():
    selection=read('final_selection.json');heldout=read('final_assessment.json');perf=read('performance.json')
    decisions=[dict(scope='Continuous compact kernels C1/C3/C4',status='PASS_PHYSICS',reason='Analytic streamfunction construction under documented Lipschitz/weak-divergence conditions; independent tests. Not a discrete conservation guarantee.'),dict(scope='Bernstein physical design at Rc=10 R0=5',status='KEEP_DESIGN_PARETO',reason='10.65% core drift improvement with frozen behavior floors in independent validation; solver hard-gate failures remain separate.')]
    for r in selection['candidate_gates']:
        decisions.append(dict(scope=r['kernel'],status='KEEP_ACCURACY' if r['gate']['passed'] else 'REJECT_FULL_ACCURACY',reason=r['gate']['reasons']))
    for w in ['active','mixed_lengths','compact_mixed','spatial_sorted','spatial_shuffled','near_axis']:
        rows={r['method']:r for r in perf['throughput'] if r['n']==262144 and r['workload']==w}
        for label,a,b in [('C1','quintic_naive','quintic_exit'),('Bernstein robust','best_robust_naive','best_robust')]:
            speed=rows[a]['device_ms']['median']/rows[b]['device_ms']['median'];decisions.append(dict(scope=f'{label} E2, {w}, 262144 samples',status='KEEP_SPEED' if speed>=1.5 else 'REJECT_SPEED_CHALLENGE',speedup=speed,reason='Same model, alpha=.1, frozen inputs, alternating GPU timer queries. No precision downgrade.'))
    decisions.extend([dict(scope='Fixed-step implicit midpoint',status='REJECT',reason='All three quick alpha=.05/.1/.2 position gates failed; not promoted using area alone.'),dict(scope='C02 cubic/septic structure',status='UNRESOLVED_REFERENCE_GEOMETRY',reason='Independent variational qualification exceeded resource budget for a design branch already rejected; positions retained, missing structure not accepted.'),dict(scope='Final diagnostic C1 heldout',status='KEEP_ACCURACY' if heldout['heldout_local_hard_gate_passed'] else 'REJECT_FULL_ACCURACY',reason=dict(position=heldout['position_status'],structure=heldout['structural_gate_passed'],operation_support=heldout['operational_gate_passed'],retuned=False)),dict(scope='Unconditional long-sequence reliability',status='REJECT',reason='Dense/near-axis 1000-stroke errors remain material; inspect independent reference subsets and all three seeds.'),dict(scope='Full-text novelty clearance',status='INCOMPLETE',reason='Kelvinlets/Lu full texts unavailable; Darwin complete local copy not verified. No exhaustive novelty claim.'),dict(scope='Hardware occupancy/register/branch counters',status='UNMEASURED',reason='No hardware profiler measurements; GPU timer queries are measured separately.')])
    (ROOT/'experiments/decisions.json').write_text(json.dumps(decisions,indent=2))
    path=ROOT/'experiments/failures.md';marker='\n## Final measured acceptance audit\n'
    original=path.read_text().split(marker)[0]
    lines=[original,marker,'The locked simple C1 is a diagnostic fallback. No optimized candidate passed all local hard gates. The model-design improvement is not a complete-method acceptance.\n']
    for r in decisions:
        if r['status'].startswith(('REJECT','UNRESOLVED','INCOMPLETE','UNMEASURED')):lines.append(f'- **{r["status"]}** {r["scope"]}: {r["reason"]}')
    lines.extend(['\nAdditional retained failures: uniform finite-displacement quadrature missed the thin near-axis contribution; v1 partial domain omitted the rear cap. Both are superseded with explicit records. Geometry v2 incorrectly qualified cusp-crossing secants; v3 independently qualifies and reevaluates affected promoted methods. The final adaptive boundary check converged with up to 40 levels; old 18-level output is not a converged result.','\nIndependent crop references and some geometry calculations exceeded the screening time targets. Actual time/process budgets and aborted own-job metadata are retained. Exact original Figure/Demo matching remains PARTIAL.'])
    path.write_text('\n'.join(lines)+'\n')
    print('Explicit acceptance and negative-result audit written')

if __name__=='__main__':main()
