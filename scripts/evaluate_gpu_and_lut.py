import json,time,hashlib,subprocess,sys
from datetime import datetime,timezone
import numpy as np
from mixwell import ROOT
from mixwell.bench.acceptance import measure,decide,METRICS
from mixwell.bench.metrics import distribution
from mixwell.candidates import run
from mixwell.bench.data import load
from scripts.research_integrators import verify_frozen

def cpu_limits(base,suite):
    limits=json.loads((ROOT/f'configs/acceptance_{suite}.json').read_text())
    for key,g in base['groups'].items():
        f=limits['floor_evidence'][key]['position_floor'];limits['position'][key]={m:1.02*g['position'][m]+f for m in METRICS}
    reliable=np.array(limits['geometry_limits']['reliable']);c=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases']
    d=np.array(base['geometry']['area']['0.003']['det']);r=np.array(base['geometry']['reverse_values'])
    for mask in [0,1]:
        sel=reliable&(c[:,3]==mask);gl=limits['geometry_limits'][str(mask)]
        gl['area']={m:1.02*distribution(abs(d[sel]-1))[m]+gl['area_floor'] for m in ['p95','p99']}
        gl['reverse']={m:1.02*distribution(r[sel])[m]+gl['reverse_floor'] for m in ['p95','p99']}
    return limits

def save(meta):
    path=ROOT/'experiments/runs'/meta['run_id'];path.mkdir(parents=True)
    meta.update(git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),benchmark_sha=hashlib.sha256((ROOT/'configs/frozen_manifest.json').read_bytes()).hexdigest(),upstream_sha='33d1a1c305628511510e1b7340652b8919c93e34',command=[sys.executable]+sys.argv,exit_code=0)
    (path/'metrics.json').write_text(json.dumps(meta,indent=2));print(json.dumps({k:meta[k]for k in ['method','backend','status','decision']}),flush=True)

def main():
    verify_frozen();rows=[]
    baselines={suite:measure('baseline',suite)[0]for suite in ['quick','standard']}
    for name in ['bodyrk4_0.1','bodyrk4_0.2','rk4_0.2']:
        q,_=measure(name,'quick');lim=json.loads((ROOT/'configs/acceptance_quick.json').read_text());dec=decide(q,baselines['quick'],lim)
        m=dict(run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-gpu-'+name,experiment_id='R1-GPU',method=name,backend='gpu',dtype='f32',quick=q,decision=dec,status=dec['status'])
        if dec['pass_correctness']:
            s,d=measure(name,'standard');sd=decide(s,baselines['standard'],json.loads((ROOT/'configs/acceptance_standard.json').read_text()));m.update(standard=s,standard_decision=sd,status=sd['status'])
            path=ROOT/'outputs/best'/name;path.mkdir(parents=True,exist_ok=True);np.savez_compressed(path/'standard.npz',drift=d)
        save(m);rows.append(m)
    (ROOT/'experiments/gpu_search.json').write_text(json.dumps(rows,indent=2))
    baseline_cpu=measure('baseline','quick',backend='cpu')[0];limits=cpu_limits(baseline_cpu,'quick');lut_rows=[]
    for n in [64,128,256]:
        name=f'lut{n}';q,d=measure(name,'quick',backend='cpu');dec=decide(q,baseline_cpu,limits);c=load(suite='quick')[0]['cases'];_,fallback=run(c,name)
        info=json.loads((ROOT/f'data/lut/time_{n}.json').read_text());idx=fallback!=0
        start=time.perf_counter();run(c[idx],name);fallback_ms=(time.perf_counter()-start)*1000
        m=dict(run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-'+name,experiment_id='R3-01',method=name,backend='cpu',dtype='f32',quick=q,decision=dec,status=dec['status'],table=info,fallback_count=int(idx.sum()),fallback_fraction=float(idx.mean()),fallback_subset_wall_ms=fallback_ms)
        save(m);lut_rows.append(m)
    (ROOT/'experiments/lut_search.json').write_text(json.dumps(lut_rows,indent=2));verify_frozen()

if __name__=='__main__':main()
