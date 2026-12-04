"""Lock a candidate, then execute the fresh heldout once. Never reselect on failure."""
import json,hashlib,datetime
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec,signature
from round2.bench.evaluate import evaluate,behavior,verify,cases
from round2.bench.reference_cache import reference
from round2.bench.drift import drift
from round2.render.scenes import sequence
from round2.render.runner import SequenceGPU
from round2.scripts.sequences import inverse,reference_points
from round2.bench.metrics import distribution

def getrun(s,events,split):
    p=ROOT/'experiments/runs'/f'{signature(s)}-a0.1-e{events}-s0-gpu-standard-{split}'/'metrics.json'
    return json.loads(p.read_text())

def gate(s):
    reasons=[];detail=[]
    for split in ['development','validation']:
        a=getrun(s,2,split);b=getrun(s,-1,split);g=a['geometry'];bg=b['geometry']
        if a['status']!='KEEP_ACCURACY_POSITION':reasons.append(split+':position')
        if g['folds_trusted']:reasons.append(split+':trusted folding')
        if g['area'].get('p99',1)>1.1*bg['area'].get('p99',0)+.01:reasons.append(split+':area')
        if g['reverse']['p99']>1.1*bg['reverse']['p99']+2e-4:reasons.append(split+':reverse')
        if a['fallback'] or a['step_failure'] or a['error_solver']['invalid']:reasons.append(split+':invalid or fallback')
        if a['outside_leakage'].get('max',0)!=0:reasons.append(split+':support leakage')
        detail.append(dict(split=split,candidate=a['run_id'],strong_same_model_baseline=b['run_id'],trusted_count=g['trusted_count'],area_p99=g['area'].get('p99'),reverse_p99=g['reverse']['p99']))
    return dict(passed=not reasons,reasons=reasons,detail=detail)

def main():
    verify();selection_path=ROOT/'experiments/final_selection.json'
    if selection_path.exists():raise RuntimeError('Selection already locked. Do not rerun heldout or retune.')
    assert (ROOT/'experiments/gpu_phase_complete.json').exists()
    design=json.loads((ROOT/'experiments/design_search.json').read_text());precision=json.loads((ROOT/'experiments/precision.json').read_text());base=design['provisional_kernel'];robust=precision['provisional_robust_kernel'];candidates=[s for s in [robust,base,spec()] if s]
    gates=[dict(kernel=s,gate=gate(s)) for s in candidates];passing=[r for r in gates if r['gate']['passed']]
    chosen=passing[0]['kernel'] if passing else spec()
    # Model-design validation is independent of solver precision flags.
    val=design['validation'];v0=val[0];vb=val[-1];cons=json.loads((ROOT/'experiments/conservation.json').read_text());mixratio=cons['bernstein']['boundary'][-1]['length']/cons['quintic']['boundary'][-1]['length']
    gain=1-vb['core_error']/v0['core_error'];design_ok=(gain>=.1 and vb['moments']['Mplus']>=.9*v0['moments']['Mplus'] and vb['moments']['negative_energy']<=1.05*v0['moments']['negative_energy'] and mixratio>=.9)
    if not design_ok:
        chosen=spec();reason='Bernstein independent design gate failed; retain simple C1 without tuning.'
    elif not passing:reason='No candidate passed every local hard gate. Retain simple C1 only as a diagnostic fallback, not an accepted optimized method; execute heldout once without reselection.'
    else:reason='Prefer bounded precision improvement of the independently validated Bernstein kernel if it passes local hard gates; otherwise fall back in preregistered order.'
    selection=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),kernel=chosen,alpha=.1,events=2,solver=0,backend='gpu',candidate_gates=gates,design_gate=dict(passed=design_ok,core_gain=gain,boundary_length_ratio=mixratio),reason=reason,local_hard_gate_passed=any(r['gate']['passed'] and r['kernel']==chosen for r in gates),not_a_claim='No unconditional long-sequence conservation, reversibility, or speed guarantee.',heldout_rule='Execute once after this file is written; retain failures without reselection.',frozen_manifest_sha256=hashlib.sha256((ROOT/'configs/frozen_manifest.json').read_bytes()).hexdigest(),source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'solvers/core.glsl',ROOT/'solvers/runtime.py',ROOT/'gpu/runner.py']})
    selection_path.write_text(json.dumps(selection,indent=2));print('LOCKED',selection,flush=True)
    heldout_cases,_,_=cases('heldout','heldout');precompute=[]
    for s in [chosen,spec(),spec('ideal')]:
        _,meta=reference(heldout_cases,s,workers=16);precompute.append(dict(kernel=s,workers=16,reference=meta))
    (ROOT/'experiments/heldout_precompute.json').write_text(json.dumps(precompute,indent=2))
    r=evaluate(chosen,.1,2,suite='heldout',split='heldout');strong=evaluate(chosen,.1,-1,suite='heldout',split='heldout');control=evaluate(spec(),.1,2,suite='heldout',split='heldout') if chosen!=spec() else r
    ref,_=reference(heldout_cases,chosen);idx=np.linspace(0,len(heldout_cases)-1,128).astype(int);tight,tm=reference(heldout_cases[idx],chosen,tight=True,workers=16);convergence=distribution(np.linalg.norm(tight-ref[idx],axis=1)/heldout_cases[idx,2])
    behavior(chosen,suite='heldout',split='heldout')
    # Unseen h samples, no parameter feedback.
    rng=np.random.default_rng(202612051);h=np.exp(rng.uniform(np.log(1e-4),0,1024));d0=drift(h,spec('ideal'),512);d1=drift(h,spec(),512);db=drift(h,chosen,512);e1=(d1-d0)**2;eb=(db-d0)**2;gains=[]
    for _ in range(1000):ids=rng.integers(0,len(h),len(h));gains.append(1-eb[ids].mean()/e1[ids].mean())
    design_heldout=dict(n=len(h),seed=202612051,core_error_C1=float(e1.mean()),core_error_selected=float(eb.mean()),gain=float(1-eb.mean()/e1.mean()),bootstrap_gain_95=np.quantile(gains,[.025,.975]).tolist())
    gpu=SequenceGPU();seq=[];p=np.r_[rng.uniform(-5,5,(50,2)),rng.uniform(-.6,.6,(50,2))].astype('f4')
    for family in ['sparse','cluster','reversal']:
        for count in [100,1000]:
            st=sequence(family,202612051,count);mapped=gpu.run(p,st,'selected',chosen);back=gpu.run(mapped,inverse(st),'selected',chosen);ref=reference_points(p,st,chosen)
            seq.append(dict(family=family,seed=202612051,count=count,n=100,reverse=distribution(np.linalg.norm(back-p,axis=1)),solver_error=distribution(np.linalg.norm(mapped-ref,axis=1))))
            (ROOT/'experiments/heldout_sequences_partial.json').write_text(json.dumps(seq,indent=2))
    a=r['geometry'];b=strong['geometry'];structure_pass=bool(a['folds_trusted']==0 and a['area'].get('p99',1)<=1.1*b['area'].get('p99',0)+.01 and a['reverse']['p99']<=1.1*b['reverse']['p99']+2e-4)
    operational_pass=bool(not r['fallback'] and not r['step_failure'] and not r['error_solver']['invalid'] and r['outside_leakage'].get('max',0)==0)
    out=dict(selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),position_run=r['run_id'],position_status=r['status'],strong_same_model_run=strong['run_id'],control_run=control['run_id'],error=r['error_solver'],geometry=r['geometry'],structural_gate_passed=structure_pass,operational_gate_passed=operational_pass,reference_convergence=convergence,reference_convergence_metadata=tm,heldout_local_hard_gate_passed=bool(structure_pass and operational_pass and r['status']=='KEEP_ACCURACY_POSITION' and convergence['max']<1e-6),design=design_heldout,sequences=seq,retuned_after_heldout=False)
    (ROOT/'experiments/final_assessment.json').write_text(json.dumps(out,indent=2));print('HELDOUT COMPLETE',r['status'],flush=True)

if __name__=='__main__':main()
