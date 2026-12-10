import json
from round3 import ROOT
from round3.kernels.spec import signature
from round3.configs.methods import mode_of

def load_run(s,alpha,event,split):
    p=ROOT/'experiments/runs'/f'{signature(s)}-a{alpha}-e{event}-s0-gpu-standard-{split}'/'metrics.json'
    return json.loads(p.read_text()) if p.exists() else None

def gate(s,alpha,event):
    reasons=[];detail=[]
    for split in ['development','validation']:
        a=load_run(s,alpha,event,split);b=load_run(s,.1,-1,split)
        if a is None or b is None:reasons.append(split+':missing run/control');continue
        g=a['geometry'];bg=b['geometry'];floor=.0001 if s.get('io')=='float64' else .01
        if a['status']!='KEEP_ACCURACY_POSITION':reasons.append(split+':position')
        if a['fallback'] or a['step_failure'] or a['error_solver']['invalid']:reasons.append(split+':invalid/fallback')
        if a['outside_leakage'].get('max',0)!=0:reasons.append(split+':support')
        if not g['trusted_count'] or g['folds_trusted']:reasons.append(split+':geometry/fold')
        if g['area'].get('p99',1)>1.1*bg['area'].get('p99',0)+floor:reasons.append(split+':area')
        if g['reverse']['p99']>1.1*bg['reverse']['p99']+2e-4:reasons.append(split+':reverse')
        detail.append(dict(split=split,run_id=a['run_id'],control=b['run_id'],p99=a['error_solver']['p99'],area_p99=g['area'].get('p99'),reverse_p99=g['reverse']['p99'],trusted=g['trusted_count']))
    return dict(passed=not reasons,reasons=reasons,detail=detail)

def candidates():
    index=json.loads((ROOT/'experiments/numerical_index.json').read_text());rows=[]
    for r in index:
        if r['split']!='validation':continue
        rows.append(dict(kernel=r['kernel'],alpha=r['alpha'],events=r['events'],gate=gate(r['kernel'],r['alpha'],r['events']),validation_p99=r['error_solver']['p99']))
    return rows

def provisional():
    rows=candidates();passed=[r for r in rows if r['gate']['passed']]
    if passed:return min(passed,key=lambda r:({3:0,1:1,-1:2}[r['events']],r['validation_p99']))
    # Diagnostic fallback only, never reported as an accepted method.
    return min(rows,key=lambda r:(r['kernel']['family']!='quintic',mode_of(r['kernel'])!='world64',r['events']!=3,r['validation_p99']))
