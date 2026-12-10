import json,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from round3 import ROOT
from round3.bench.cases import body,data_id
from round3.reference.ode import flow

def one(arg):
    q,l,s,tight,g=arg
    try:
        r=flow(q,l,s,g=g,tight=tight);return [*r['d'],r['nfev'],0]
    except Exception as exc: return [float('nan'),float('nan'),0,1]

def reference(c,s,tight=False,workers=4,g=0.):
    s={k:v for k,v in s.items() if k in ('family','rc','r0','a')}
    key=hashlib.sha256((data_id(c)+json.dumps(s,sort_keys=True)+str(tight)+str(g)+(ROOT/'reference/ode.py').read_text()+(ROOT/'bench/cases.py').read_text()+(ROOT/'bench/reference_cache.py').read_text()).encode()).hexdigest()
    path=ROOT/'data/cache'/('ref_'+key+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        z=np.load(path);return z['drift'],dict(json.loads(str(z['metadata'])))
    start=time.perf_counter();q,l,e,n=body(c)
    args=[(a,b,s,tight,g) for a,b in zip(q,l)]
    if workers==1:r=np.array(list(map(one,args)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:r=np.array(list(pool.map(one,args,chunksize=16)))
    d=c[:,2,None]*(r[:,0,None]*e+r[:,1,None]*n)
    meta=dict(key=key,seconds=time.perf_counter()-start,invalid=int(np.sum(r[:,3])),nfev=int(r[:,2].sum()),n=len(c),tight=tight,g=g)
    np.savez_compressed(path,drift=d,raw=r,metadata=json.dumps(meta));return d,meta
