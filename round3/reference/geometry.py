"""Version-3 reference-only qualification of finite-difference geometry.

The mask is computed without consulting any candidate result. Coarse secants near
the cusp need not have determinant one even for the exact area-preserving flow.
"""
import hashlib,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from round3 import ROOT
from round3.bench.cases import body,data_id
from round3.reference.ode import flow

RULE=dict(reference_condition_max=1e6,reference_det_error_max=1e-5,reference_fd_det_error_max=1e-3,reference_fd_relative_matrix_error_max=1e-3,initial_radius_over_largest_fd_step_min=10.)

def one(arg):
    q,l,e,n,s,dtype=arg;maxh=1e-3 if dtype=='float32' else 1e-4;h=3e-4 if dtype=='float32' else 3e-5
    result=np.array([0.,np.nan,np.inf,np.nan,np.nan,np.nan])
    if np.linalg.norm(q)<10*maxh:return result
    try:
        r=flow(q,l,s,tight=True,variational=True);Q=np.column_stack((e,n));J=Q@r['J']@Q.T;det=np.linalg.det(J);cond=np.linalg.cond(J)
        result[1]=det;result[2]=cond
        if not np.isfinite(J).all() or abs(det-1)>1e-5 or cond>=1e6:return result
        cols=[]
        for k in range(2):
            perturb=np.array([e[k],n[k]])*h
            plus=flow(q+perturb,l,s,tight=True)['d'];minus=flow(q-perturb,l,s,tight=True)['d']
            col=Q@(plus-minus)/(2*h);col[k]+=1;cols.append(col)
        fd=np.stack(cols,axis=-1);fdet=np.linalg.det(fd);relative=np.linalg.norm(fd-J)/max(1,np.linalg.norm(J))
        result[3]=fdet;result[4]=relative;result[5]=abs(fdet-det)
        result[0]=int(abs(fdet-det)<1e-3 and relative<1e-3)
        return result
    except (ValueError,RuntimeError,np.linalg.LinAlgError):return result

def qualify(c,s,dtype):
    s={k:v for k,v in s.items() if k in ('family','rc','r0','a')}
    key=hashlib.sha256((data_id(c)+json.dumps(s,sort_keys=True)+dtype+json.dumps(RULE,sort_keys=True)+(ROOT/'reference/geometry.py').read_text()+(ROOT/'reference/ode.py').read_text()).encode()).hexdigest()
    path=ROOT/'data/cache'/f'geometry-{key}.npz'
    if path.exists():return np.load(path)['values']
    q,l,e,n=body(c)
    args=[(q[i],l[i],e[i],n[i],s,dtype) for i in range(len(c))]
    with ProcessPoolExecutor(max_workers=4) as pool:r=np.array(list(pool.map(one,args,chunksize=8)))
    np.savez_compressed(path,values=r);return r
