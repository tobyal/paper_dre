import json,time
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.bench.cases import generate,body
from round2.bench.reference_cache import reference
from round2.solvers.runtime import CPU
from round2.reference.ode import field,drift_integral

def main():
    out={};c,groups,lengths=generate(352)
    for fam in ['quintic','wendland']:
        s=spec(fam);ref,meta=reference(c,s);r=CPU(s).run(c,.1,2);err=np.linalg.norm(r[:,:2]-ref,axis=1)/c[:,2]
        tight,tm=reference(c[::11],s,True)
        h=np.geomspace(1e-5,9.999,80);dr=np.array([drift_integral(x,s) for x in h])
        out[fam]=dict(reference=meta,tight_reference=tm,tight_max=float(np.max(np.linalg.norm(tight-ref[::11],axis=1)/c[::11,2])),solver_p99=float(np.quantile(err,.99)),solver_max=float(np.max(err)),steps_mean=float(r[:,2].mean()),invalid=int(np.sum(~np.isfinite(err))),h=h.tolist(),D=dr[:,0].tolist(),quad_error=dr[:,1].tolist())
        print(fam,{k:v for k,v in out[fam].items() if k not in ('h','D','quad_error')},flush=True)
    checks=[]
    for eps in [1e-12,1e-10,1e-3,1,1e3]:
        g=1e-20/eps**2
        for q in [[.03,.04],[.3,.4],[3.,4.]]:
            v,u,j=field(q,spec('ideal'),g,True);r=np.linalg.norm(q)
            expected=-q[0]/np.sqrt(g)/np.hypot(1,r) if r<np.sqrt(g) else 0.
            checks.append(dict(eps=eps,q=q,g=g,divergence=float(np.trace(j)),expected=expected))
    out['guard']=checks
    (ROOT/'experiments/pilot.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
