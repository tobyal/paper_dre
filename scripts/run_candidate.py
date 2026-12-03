import argparse,json
from datetime import datetime,timezone
from mixwell import ROOT
from mixwell.bench.acceptance import measure,decide
from scripts.research_integrators import verify_frozen
from scripts.evaluate_gpu_and_lut import cpu_limits,save

p=argparse.ArgumentParser();p.add_argument('--method',default='bodyrk4_0.2');p.add_argument('--suite',choices=['smoke','quick','standard'],default='quick');p.add_argument('--backend',choices=['cpu','gpu'],default='gpu');a=p.parse_args()
verify_frozen();base,_=measure('baseline',a.suite,backend=a.backend);result,_=measure(a.method,a.suite,backend=a.backend)
limits=cpu_limits(base,a.suite)if a.backend=='cpu'else json.loads((ROOT/f'configs/acceptance_{a.suite}.json').read_text())
d=decide(result,base,limits);meta=dict(run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-reproduce-'+a.method,experiment_id='REPRODUCE',method=a.method,backend=a.backend,dtype='f32',quick=result,decision=d,status=d['status']);save(meta);verify_frozen()
