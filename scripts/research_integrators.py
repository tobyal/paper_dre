import json,hashlib,subprocess,sys,time,traceback
from datetime import datetime,timezone
import numpy as np
from mixwell import ROOT
from mixwell.candidates import run
from mixwell.baseline.cpu import run as base_run,cases_from_points
from mixwell.bench.acceptance import measure,decide,METRICS
from mixwell.bench.data import load
from mixwell.bench.metrics import distribution

def verify_frozen():
    manifest=json.loads((ROOT/'configs/frozen_manifest.json').read_text())
    bad=[name for name,sha in manifest['files'].items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    if bad:raise RuntimeError('Frozen files changed: '+repr(bad))

def main():
    verify_frozen()
    baselines={suite:measure('baseline',suite,backend='cpu')[0] for suite in ['smoke','quick','standard']}
    lims={suite:json.loads((ROOT/f'configs/acceptance_{suite}.json').read_text()) for suite in baselines}
    for suite,base in baselines.items():
        for key,group in base['groups'].items():
            floor=lims[suite]['floor_evidence'][key]['position_floor']
            lims[suite]['position'][key]={m:1.02*group['position'][m]+floor for m in METRICS}
        reliable=np.asarray(lims[suite]['geometry_limits']['reliable'],bool)
        gc=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases']
        det=np.array(base['geometry']['area']['0.003']['det']);reverse=np.array(base['geometry']['reverse_values'])
        for mask in [0,1]:
            sel=reliable&(gc[:,3]==mask);gl=lims[suite]['geometry_limits'][str(mask)]
            gl['area']={m:1.02*distribution(np.abs(det[sel]-1))[m]+gl['area_floor'] for m in ['p95','p99']}
            gl['reverse']={m:1.02*distribution(reverse[sel])[m]+gl['reverse_floor'] for m in ['p95','p99']}
    (ROOT/'outputs/baseline/cpu_search_baselines.json').write_text(json.dumps(baselines,indent=2))
    smoke=load(suite='smoke')[0]['cases'];original=base_run(smoke)[0];control=run(smoke,'midpoint_0.1')[0]
    np.testing.assert_array_equal(original,control)
    control_metrics,_=measure('midpoint_0.1','quick',backend='cpu')
    assert decide(control_metrics,baselines['quick'],lims['quick'])['pass_correctness'], 'Identical B0 control must pass'
    families=[('R1-01','midpoint',[.025,.05,.1,.2,.3,.5]),('R1-02','rk4',[.1,.2,.4,.8]),('R1-03','ralston',[.05,.1,.2,.4]),('R1-05a','bodymid',[.025,.05,.1,.2]),('R1-05b','bodyrk4',[.1,.2,.4,.8]),('R2-05','project',[.05,.1])]
    rows=[];git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    for experiment,kind,alphas in families:
        for alpha in alphas:
            name=f'{kind}_{alpha:g}';rid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-'+name
            out=ROOT/'experiments/runs'/rid;out.mkdir(parents=True)
            meta=dict(run_id=rid,experiment_id=experiment,method=name,git_sha=git_sha,benchmark_sha=hashlib.sha256((ROOT/'configs/frozen_manifest.json').read_bytes()).hexdigest(),upstream_sha='33d1a1c305628511510e1b7340652b8919c93e34',command=[sys.executable]+sys.argv,timestamp=datetime.now(timezone.utc).isoformat(),parameters={'alpha':alpha,'kind':kind},backend='cpu',dtype='f32',status='RUNNING')
            started=time.perf_counter()
            try:
                d,steps=run(smoke,name);assert np.isfinite(d).all() and np.all(steps>=0)
                # Center sign and identity checks are solver contracts, not scores.
                center=cases_from_points([[0,0]],1,[2,0],[0,0]);np.testing.assert_allclose(run(center,name)[0][0],[2,0],atol=3e-5)
                q,d=measure(name,'quick',backend='cpu');decision=decide(q,baselines['quick'],lims['quick'])
                meta.update(quick=q,decision=decision,status=decision['status'],exit_code=0)
                if decision['pass_correctness'] and name!='midpoint_0.1':
                    standard,ds=measure(name,'standard',backend='cpu');sd=decide(standard,baselines['standard'],lims['standard'])
                    meta.update(standard=standard,standard_decision=sd,status=sd['status'])
                    np.savez_compressed(out/'outputs.npz',drift=ds)
                if name=='midpoint_0.1':meta['status']='CONTROL_IDENTICAL'
                meta['seconds']=time.perf_counter()-started
            except Exception:
                meta.update(status='FAIL',exit_code=1,error=traceback.format_exc());(out/'stderr.log').write_text(meta['error'])
            (out/'metrics.json').write_text(json.dumps(meta,indent=2));(out/'command.log').write_text(' '.join(meta['command'])+'\n')
            row={k:meta[k]for k in ['run_id','experiment_id','method','status']}
            if 'quick' in meta:row.update(speedup=meta['decision']['speedup'],p99=meta['quick']['position']['p99'],max=meta['quick']['position']['max'],violations=len(meta['decision']['violations']),standard_status=meta.get('standard_decision',{}).get('status'))
            rows.append(row);print(json.dumps(row),flush=True)
            (ROOT/'experiments/integrator_search.json').write_text(json.dumps(rows,indent=2))
    verify_frozen()

if __name__=='__main__':main()
