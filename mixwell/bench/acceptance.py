"""Fixed numerical evaluation and acceptance. No candidate-controlled scoring."""
import json,time
from datetime import datetime,timezone
import numpy as np
from mixwell import ROOT
from mixwell.bench.data import load
from mixwell.bench.metrics import evaluate,distribution,geometry
from mixwell.baseline.cpu import run as baseline_cpu
from mixwell.gpu import GPU

METRICS=['mean','rmse','p95','p99','max']

def solver(name,backend):
    if backend=='gpu':
        transform=None
        if name!='baseline':
            from mixwell.candidates import library_transform
            transform=library_transform(name)
        gpu=GPU(library_transform=transform)
        return lambda c:gpu.run(c)[0],gpu
    if name=='baseline':return lambda c:baseline_cpu(c)[0],None
    from mixwell.candidates import run
    return lambda c:run(c,name)[0],None

def measure(name,suite='quick',split='development',backend='gpu',structural=True):
    z,selection=load(split,suite);c=z['cases'];refs=np.load(ROOT/f'data/reference/{split}.npz');ref=refs['drift'][selection]
    fun,gpu=solver(name,backend);d=fun(c)
    result=evaluate(c,d,ref,z['group'],z['ell'])
    result.update(method=name,suite=suite,split=split,backend=backend,reference_unresolved=int(refs['unresolved'][selection].sum()),reference_checked=int(refs['checked'][selection].sum()))
    if gpu is not None:_,times=gpu.run(c,timing=True)
    else:
        for _ in range(5):fun(c)
        times=[]
        for _ in range(15):
            t=time.perf_counter();fun(c);times.append((time.perf_counter()-t)*1000)
    result.update(timing_ms=times,timing=distribution(times))
    if structural:
        geom_in=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases']
        geom=geometry(geom_in,fun,steps=(.003,))
        result['geometry']=geom
    return result,d

def limits_from_baseline(result,cpu_result):
    limits={};floor_evidence={}
    for key,group in result['groups'].items():
        vals=group['position'];other=cpu_result['groups'][key]['position']
        # Measured CPU-vs-GPU f32 implementation difference is a conservative
        # portability floor, fixed before candidates. Not reference uncertainty.
        floor=max(1e-6,abs(vals['p99']-other['p99']))
        floor_evidence[key]=dict(position_floor=floor,source='abs(GPU B0 P99 - CPU B0 P99), minimum 1e-6')
        limits[key]={m:1.02*vals[m]+floor for m in METRICS}
    return dict(position=limits,floor_evidence=floor_evidence,rho=.02)

def decide(result,baseline,limits):
    violations=[]
    if result['invalid']:violations.append(dict(metric='invalid',value=result['invalid']))
    for key,group in result['groups'].items():
        if key in limits['position']:thresholds=limits['position'][key]
        else:
            # New lengths in validation/heldout: fixed rule, same-input B0,
            # and the maximum pre-frozen portability floor for this group/mask.
            suffix='/'.join(key.split('/')[1:])
            floor=max(v['position_floor'] for k,v in limits['floor_evidence'].items() if k.endswith('/'+suffix))
            thresholds={m:1.02*baseline['groups'][key]['position'][m]+floor for m in METRICS}
        for metric,limit in thresholds.items():
            value=group['position'][metric]
            if value>limit:violations.append(dict(group=key,metric=metric,value=value,limit=limit))
    if 'geometry' in result and 'geometry_limits' in limits:
        g=result['geometry'];reliable=np.array(limits['geometry_limits']['reliable'],dtype=bool)
        det=np.array(g['area']['0.003']['det']);base_det=np.array(baseline['geometry']['area']['0.003']['det'])
        for masked in [0,1]:
            c=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases'];sel=reliable&(c[:,3]==masked)
            er=distribution(np.abs(det[sel]-1));rev=np.asarray(g['reverse_values']);rv=distribution(rev[sel])
            for label,stats in [('area',er),('reverse',rv)]:
                for m in ['p95','p99']:
                    limit=limits['geometry_limits'][str(masked)][label][m]
                    if stats[m]>limit:violations.append(dict(group=f'mask{masked}/reliable_geometry',metric=label+'_'+m,value=stats[m],limit=limit))
        new_folds=int(np.sum(reliable&(det<=0)&(base_det>0)))
        if new_folds:violations.append(dict(metric='new_reliable_folds',value=new_folds))
    speed=baseline['timing']['median']/result['timing']['median']
    # KEEP_SPEED is provisional until alternating workload and heldout validation.
    status='REJECT' if violations else ('KEEP_SPEED_PROVISIONAL' if speed>=1.1 else 'KEEP_PARETO_PROVISIONAL')
    return dict(status=status,speedup=speed,violations=violations,pass_correctness=not violations)
