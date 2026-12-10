import json,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from round3 import ROOT
from round3.reference.ode import flow

def one(arg):
    point,strokes,s,tight=arg;p=np.array(point,dtype=float)
    for st in reversed(strokes):
        a=np.array(st['a'],dtype='f4').astype(float);b=np.array(st['b'],dtype='f4').astype(float);eps=float(np.float32(st['eps']));dif=a-b;L=np.linalg.norm(dif)
        if L==0:continue
        e=dif/L;n=np.array([-e[1],e[0]]);r=(p-b)/eps;q=np.array([r@e,r@n]);ell=L/eps
        if np.hypot(q[0]-np.clip(q[0],0,ell),q[1])>=s['rc']:continue
        d=flow(q,ell,s,tight=tight)['d'];p+=eps*(d[0]*e+d[1]*n)
    return p

def reference(points,strokes,s,tight=False,workers=8):
    s={k:v for k,v in s.items() if k in ('family','rc','r0','a')}
    key=hashlib.sha256(np.asarray(points).tobytes()+json.dumps([strokes,s,tight],sort_keys=True).encode()+(ROOT/'reference/sequences.py').read_bytes()+(ROOT/'reference/ode.py').read_bytes()).hexdigest();p=ROOT/'data/cache'/f'seq-{key}.npz'
    if p.exists():
        z=np.load(p);return z['mapped'],json.loads(str(z['metadata']))
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:r=np.array(list(pool.map(one,[(x,strokes,s,tight) for x in points],chunksize=4)))
    meta=dict(key=key,n=len(points),count=len(strokes),tight=tight,workers=workers,seconds=time.perf_counter()-t,invalid=int(np.sum(~np.isfinite(r))))
    np.savez_compressed(p,mapped=r,metadata=json.dumps(meta));return r,meta
