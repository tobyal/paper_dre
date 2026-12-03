import json,time,traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from mixwell import ROOT
from mixwell.reference.ode import reverse_drift,mask_weight

def one(item):
    i,c=item;p=c[:2].astype(float);eps=float(c[2]);a=c[4:6].astype(float);b=c[6:8].astype(float)
    try:
        d,n=reverse_drift(p,eps,a,b)
        # Every 32nd sample per stratum has a tighter, capped-step solve.
        direction=(a-b)/np.linalg.norm(a-b)
        qy=(-direction[1]*(p[0]-b[0])+direction[0]*(p[1]-b[1]))/eps
        if i%32==0 or abs(qy)<1e-5:
            tight,nt=reverse_drift(p,eps,a,b,rtol=1e-12,atol=1e-24,max_step=.1)
            uncertainty=np.linalg.norm(d-tight)/eps
            return i,tight,n+nt,uncertainty,"ok",True
        return i,d,n,np.nan,"unchecked",False
    except Exception as e:return i,np.full(2,np.nan),0,np.inf,repr(e),False

def generate(split="development",workers=8):
    z=np.load(ROOT/f"data/cases/{split}.npz");cases=z["cases"];n=len(cases)//2
    out=np.full((n,2),np.nan);nfev=np.zeros(n,int);unc=np.full(n,np.nan);status=np.full(n,"unchecked",dtype="U200");checked=np.zeros(n,bool)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k,(i,d,nf,u,s,ch) in enumerate(pool.map(one,enumerate(cases[:n]),chunksize=16)):
            out[i]=d;nfev[i]=nf;unc[i]=u;status[i]=s;checked[i]=ch
            if k%1024==0:print(f"reference {split}: {k}/{n}, elapsed {time.perf_counter()-start:.1f}s",flush=True)
    masked=np.array([d*mask_weight(c[:2].astype(float),float(c[2]),c[4:6].astype(float),c[6:8].astype(float)) for c,d in zip(cases[:n],out)])
    unresolved=(~np.isfinite(out).all(axis=1))|(checked & (unc>1e-7))
    path=ROOT/f"data/reference/{split}.npz";path.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,drift=np.concatenate((out,masked)),nfev=np.tile(nfev,2),uncertainty=np.tile(unc,2),checked=np.tile(checked,2),unresolved=np.tile(unresolved,2),status=np.tile(status,2))
    info=dict(seconds=time.perf_counter()-start,samples=len(cases),unmasked_independent_solves=n,checked=int(checked.sum()),unresolved=int(unresolved.sum()),max_checked_uncertainty=float(np.nanmax(unc)),unchecked=int((~checked).sum()),workers=workers)
    path.with_suffix(".json").write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
    return info
