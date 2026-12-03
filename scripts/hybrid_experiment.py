import json
from datetime import datetime,timezone
from mixwell import ROOT
from mixwell.bench.acceptance import measure,decide
from scripts.evaluate_gpu_and_lut import cpu_limits,save
from scripts.research_integrators import verify_frozen
from mixwell.candidates import run
from mixwell.bench.data import load

verify_frozen()
hypothesis='R3-03: use cubic T only for ell>=2, .01<=abs(h)<=4 and -2<=x0<=ell+2; short/far/near-axis use validated bodyrk4_0.2. Bounds are physical coordinates chosen from development failures, not case IDs. Includes all fallback cost.'
with (ROOT/'experiments/hypotheses.md').open('a')as f:f.write('\n\n'+hypothesis+'\n')
b,_=measure('baseline','quick',backend='cpu');q,_=measure('hybridcubic256','quick',backend='cpu');dec=decide(q,b,cpu_limits(b,'quick'));_,fb=run(load(suite='quick')[0]['cases'],'hybridcubic256')
m=dict(run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-hybridcubic256',experiment_id='R3-03',method='hybridcubic256',backend='cpu',dtype='f32',quick=q,decision=dec,status=dec['status'],hypothesis=hypothesis,fallback_count=int((fb!=0).sum()),fallback_fraction=float((fb!=0).mean()))
if dec['pass_correctness']:
 bs,_=measure('baseline','standard',backend='cpu');s,_=measure('hybridcubic256','standard',backend='cpu');sd=decide(s,bs,cpu_limits(bs,'standard'));m.update(standard=s,standard_decision=sd,status=sd['status'])
save(m);(ROOT/'experiments/hybrid_search.json').write_text(json.dumps(m,indent=2));verify_frozen()
