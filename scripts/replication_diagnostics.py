"""P0-P5 diagnostics. Produces evidence, not a prefilled pass certificate."""
import json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
from mixwell import ROOT
from mixwell.baseline.cpu import run
from mixwell.gpu import GPU
from mixwell.reference.ode import reverse_drift,advect_body,invariant
from mixwell.reference.coordinates import quadrature_flow,reduced_flow
from mixwell.bench.metrics import distribution,geometry,evaluate

def main():
    z=np.load(ROOT/'data/cases/development.npz');c=z['cases'];ref=np.load(ROOT/'data/reference/development.npz')
    out=ROOT/'outputs/baseline';out.mkdir(exist_ok=True,parents=True);gpu=GPU()
    cpu,steps=run(c);g,ts=gpu.run(c,timing=True);double,_=run(c,np.float64)
    delta=np.linalg.norm(cpu-g,axis=1)/c[:,2]
    e=(c[:,4:6].astype(float)-c[:,6:8]);e/=np.linalg.norm(e,axis=1)[:,None]
    q=(c[:,:2].astype(float)-c[:,6:8])/c[:,2,None]
    qy=-e[:,1]*q[:,0]+e[:,0]*q[:,1]
    normal=np.abs(qy)>=1e-5
    port=dict(all=distribution(delta),normal=distribution(delta[normal]),near_axis=distribution(delta[~normal]),normal_definition='abs(canonical qy)>=1e-5; all excluded cases retained and reported',worst_cases=c[np.argsort(delta)[-20:]].tolist())
    (out/'port_consistency.json').write_text(json.dumps(port,indent=2))
    geom={};ids=np.flatnonzero(z['local_index']<8);cs=c[ids]
    np.savez_compressed(out/'geometry_inputs.npz',cases=cs,case_id=z['case_id'][ids])
    for name,solver in [('B0_cpu',lambda x:run(x)[0]),('B0_gpu',lambda x:gpu.run(x)[0]),('B1_cpu',lambda x:run(x,np.float64)[0])]:
        geom[name]={}
        for masked in [False,True]:
            sub=cs[cs[:,3]==int(masked)]
            geom[name][str(masked)]=geometry(sub,solver)
    # Reference on a fixed subset with all eight mask boundary offsets.
    rid=np.flatnonzero((z['local_index']<8)&np.isin(z['ell'],[1,10,100])&np.isin(z['group'],['G0','G3']))
    def reference_solver(x):
        return np.array([reverse_drift(t[:2],t[2],t[4:6],t[6:8],bool(t[3]),rtol=1e-12,atol=1e-24,max_step=.1)[0] for t in x])
    geom['B2_reference']={}
    for m in [False,True]:
        sub=c[rid];sub=sub[sub[:,3]==int(m)]
        geom['B2_reference'][str(m)]=geometry(sub,reference_solver,steps=(.001,.0001,.00001))
    (out/'geometry.json').write_text(json.dumps(geom,indent=2))
    # Independent 2D, reduced 1D and quadrature comparison: includes difficult inputs.
    ids=np.unique(np.concatenate((np.arange(0,len(c)//2,256),np.flatnonzero(ref['unresolved'][:len(c)//2]),np.argsort(np.linalg.norm(g[:len(c)//2]-ref['drift'][:len(c)//2],axis=1))[-32:])))
    verification=[]
    for i in ids:
        row=c[i].astype(float);L=np.linalg.norm(row[4:6]-row[6:8])/row[2];ex=e[i];Q=np.column_stack((ex,[-ex[1],ex[0]]));q0=Q.T@(row[:2]-row[6:8])/row[2]
        a,_=advect_body(q0,L,rtol=1e-12,atol=1e-24,max_step=.1)
        b=quadrature_flow(q0,L);cc=reduced_flow(q0,L)
        verification.append(dict(case_id=int(i),q0=q0.tolist(),ell=L,ode=a.tolist(),quadrature=b.tolist(),reduced=cc.tolist(),quadrature_error=float(np.linalg.norm(a-b)),reduced_error=float(np.linalg.norm(a-cc)),h_error=float(abs(invariant(a)-invariant(q0)))))
    (out/'invariant_validation.json').write_text(json.dumps(verification,indent=2))
    # Full library and original zero-length behavior, never used as reference.
    full=GPU(full=True);b3,t3=full.run(c,'newton',timing=True)
    np.savez_compressed(out/'newton_standard.npz',drift=b3,cases=c)
    bm=evaluate(c,b3,ref['drift'],z['group'],z['ell']);bm.update(timing_ms=t3,model='published insertion/cylinder-advection/removal conjugate flow; patched numerical implementation, separately reported')
    (out/'newton_metrics.json').write_text(json.dumps(bm,indent=2))
    zero=c[:8].copy();zero[:,4:6]=zero[:,6:8];zero[:,3]=1;rz,_=gpu.run(zero,raw=True)
    (out/'raw_zero_length.json').write_text(json.dumps(dict(cases=zero.tolist(),output=rz.tolist(),finite=bool(np.isfinite(rz).all()),note='observed NVIDIA compiler result, undefined division remains in original source'),indent=2))
    summary=dict(port_consistency=port,quadrature_error=distribution([v['quadrature_error']for v in verification]),reduced_error=distribution([v['reduced_error']for v in verification]),reference_metadata=json.loads((ROOT/'data/reference/development.json').read_text()),all_baseline_finite=bool(np.isfinite(g).all()),geometry_path=str(out/'geometry.json'))
    (out/'replication_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
