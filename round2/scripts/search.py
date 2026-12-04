import json,itertools,time
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec,signature
from round2.bench.drift import drift,moments
from round2.reference.ode import drift_integral
from round2.bench.evaluate import verify

def serial(o):return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in o.items()}

def main():
    verify();rng=np.random.default_rng(202612045);h=np.geomspace(1e-4,1.,64);orig=drift(h,spec('ideal'));start=time.perf_counter()
    models=[spec(x) for x in ['quintic','cubic','septic','wendland']]
    models +=[spec('quintic',rc,rc*r) for rc in [3,5,7.5,10,15] for r in [.25,.5,.75] if (rc,r)!=(10,.5)]
    for m in [2,3,4]:
        weights=[np.ones(m+1)/(m+1),*np.eye(m+1),*rng.dirichlet(np.ones(m+1),12)]
        models +=[spec('bernstein',a=a) for a in weights]
    rows=[]
    for i,s in enumerate(models):
        mm=moments(s,96,192);d=drift(h,s,192);E=float(np.trapz((d-orig)**2,np.log(h))/np.log(h[-1]/h[0]))
        row=dict(kernel=s,signature=signature(s),core_error=E,**{k:v for k,v in mm.items() if not isinstance(v,np.ndarray)})
        rows.append(row)
        if i%10==0:print('screen',i,len(models),flush=True)
    base=rows[0];eligible=[]
    for r in rows:
        primary=r['kernel']['rc']==10 and r['kernel']['r0']==5
        r['feasible']=bool(primary and r['Mplus']>=.9*base['Mplus'] and r['core_error']<=1.05*base['core_error'] and r['negative_energy']<=1.05*base['negative_energy'])
        r['improves']=bool(r['core_error']<=.9*base['core_error'] or r['negative_energy']<=.9*base['negative_energy'])
        if r['feasible'] and r['improves']:eligible.append(r)
    # No weighted score: choose lowest compensation energy among feasible 10% improvements.
    selected=min(eligible,key=lambda x:x['negative_energy']) if eligible else base
    valh=np.geomspace(1.7e-4,.83,71);vo=drift(valh,spec('ideal'),384);validation=[]
    for r in [base,rows[3],selected]:
        s=r['kernel'];mm=moments(s,192,384);d=drift(valh,s,384)
        checkh=[1e-5,.0003,.017,.23,1.7,4.7,8.9]
        exact=np.array([drift_integral(x,s) for x in checkh]);fast=drift(np.array(checkh),s,384)
        validation.append(dict(kernel=s,core_error=float(np.trapz((d-vo)**2,np.log(valh))/np.log(valh[-1]/valh[0])),moments=serial(mm),independent_h=checkh,independent_D=exact[:,0].tolist(),quadrature_disagreement=float(np.max(np.abs(fast-exact[:,0]))),quadrature_error_bound=exact[:,1].tolist()))
    out=dict(rows=rows,provisional_kernel=selected['kernel'],selection='minimum negative energy among feasible >=10% single-objective improvements, else C1',validation=validation,seconds=time.perf_counter()-start)
    (ROOT/'experiments/design_search.json').write_text(json.dumps(out,indent=2));print('selected',selected,flush=True)

if __name__=='__main__':main()
