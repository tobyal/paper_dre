"""Frozen evaluation driver. Candidate specs and results are external inputs."""
import argparse,csv,json,time,hashlib,subprocess
import numpy as np
from round3 import ROOT
from round3.bench.cases import generate,data_id,mask,REGIONS
from round3.bench.reference_cache import reference
from round3.bench.metrics import distribution,grouped,geometry
from round3.kernels.spec import spec,signature
from round3.solvers.runtime import CPU
from round3.gpu.runner import GPU

def verify():
    m=json.loads((ROOT/'configs/frozen_manifest.json').read_text())
    for p,h in m['files'].items():
        if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h:raise RuntimeError('Frozen file changed: '+p)

def cases(suite,split):
    sizes={'smoke':352,'quick':2816,'standard':22528,'heldout':24640}
    if suite in ['standard','heldout']:
        z=np.load(ROOT/'data'/split/'cases.npz');return z['cases'],z['regions'],z['lengths']
    return generate(sizes[suite],split)

def evaluate(s,alpha=.1,events=2,solver=0,backend='gpu',suite='quick',split='development',structural=True,gpu=None):
    verify();c,regions,lengths=cases(suite,split);run_id=f'{signature(s)}-a{alpha}-e{events}-s{solver}-{backend}-{suite}-{split}'
    target=ROOT/'experiments/runs'/run_id;target.mkdir(parents=True,exist_ok=True)
    if (target/'metrics.json').exists():return json.loads((target/'metrics.json').read_text())
    ref,meta=reference(c,s);t0=time.perf_counter()
    dtype='float64' if backend=='cpu64' or s.get('io')=='float64' else 'float32'
    if backend=='gpu':
        gpu=gpu or GPU();run=lambda a:gpu.run(a,s,alpha,events,solver)
    else:
        cpu=CPU(s,dtype);run=lambda a:cpu.run(a,alpha,events,solver)
    out=run(c);runtime=time.perf_counter()-t0;err=np.linalg.norm(out[:,:2]-ref,axis=1)/c[:,2]
    groups=grouped(err,c,regions,lengths);acc=json.loads((ROOT/'configs/acceptance.json').read_text())['position']
    violations=[dict(region=g['region'],length=g['length'],p99=g.get('p99'),max=g.get('max')) for g in groups if g['invalid'] or g.get('p99',1)>acc['group_p99'] or g.get('max',1)>acc['group_max']]
    summary=dict(run_id=run_id,hypothesis={'quintic':'C01','wendland':'C03','cubic':'C02','septic':'C02','bernstein':'D04','ideal':'B02'}[s['family']],kernel=s,alpha=alpha,events=events,solver=solver,backend=backend,dtype=dtype,suite=suite,split=split,mask=False,reference=meta,input_signature=data_id(c),runtime_seconds=runtime,error_solver=distribution(err),violations=violations,status='KEEP_ACCURACY_POSITION' if not violations else 'REJECT_POSITION',steps=distribution(out[:,2]),skipped_distance=distribution(out[:,3]),refinement_count=int(out[:,4].sum()),fallback=int(np.sum(out[:,5]>0)),step_failure=int(np.sum(out[:,5]<0)),source_signature=hashlib.sha256((ROOT/'solvers/core.glsl').read_bytes()).hexdigest(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    if structural:
        gg,raw=geometry(c[:528],run,s,dtype);summary['geometry']=gg;np.savez_compressed(target/'geometry.npz',**raw)
    from round3.solvers.runtime import source
    summary['generated_source_sha256']=hashlib.sha256(source(s).encode()).hexdigest()
    summary['implementation_hashes']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['solvers/core.glsl','solvers/runtime.py','gpu/runner.py']}
    # Strict zero-output check uses the independent float64 body transform.
    from round3.bench.cases import body
    q,l,_,_=body(c);dist=np.hypot(q[:,0]-np.clip(q[:,0],0,l),q[:,1]);outside=dist>=s['rc']
    summary['outside_leakage']=distribution(np.linalg.norm(out[outside,:2],axis=1)/c[outside,2])
    worst=int(np.nanargmax(err));summary['worst_input']=c[worst].tolist();summary['worst_region']=REGIONS[int(regions[worst])]
    np.savez_compressed(target/'raw.npz',candidate=out,reference=ref,error=err,cases=c,regions=regions,lengths=lengths)
    (target/'metrics.json').write_text(json.dumps(summary,indent=2));(target/'grouped.json').write_text(json.dumps(groups,indent=2))
    print(json.dumps(dict(run_id=run_id,status=summary['status'],p99=summary['error_solver']['p99'],max=summary['error_solver']['max'],bad_groups=len(violations))),flush=True)
    return summary

def behavior(s,suite='standard',split='validation'):
    c,g,l=cases(suite,split);new,meta=reference(c,s);original,ometa=reference(c,spec('ideal'))
    ideal=np.linalg.norm(new-original,axis=1)/c[:,2];masked=np.linalg.norm(new-original*mask(c)[:,None],axis=1)/c[:,2]
    out=dict(kernel=s,split=split,suite=suite,same_input=data_id(c),original_reference=ometa,new_reference=meta,versus_original_ideal=distribution(ideal),versus_original_displacement_mask=distribution(masked),groups_ideal=grouped(ideal,c,g,l),groups_masked=grouped(masked,c,g,l))
    (ROOT/'experiments'/f'behavior-{signature(s)}-{suite}-{split}.json').write_text(json.dumps(out,indent=2));return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',default='quick');p.add_argument('--split',default='development');p.add_argument('--family',default='quintic');p.add_argument('--alpha',type=float,default=.1);p.add_argument('--events',type=int,default=2);p.add_argument('--backend',default='gpu');a=p.parse_args()
    evaluate(spec(a.family),a.alpha,a.events,backend=a.backend,suite=a.suite,split=a.split)
