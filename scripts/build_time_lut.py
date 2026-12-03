import argparse,json,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import quad
from mixwell import ROOT
from mixwell.reference.coordinates import speed,time_coordinate

def row(args):
    h,pos=args;scale=np.sqrt(h);u=np.arcsinh(pos/scale);last=0.;total=0.;err=0.;vals=[0.]
    for right in u:
        v,e=quad(lambda t:scale*np.cosh(t)/float(speed(scale*np.sinh(t),h)),last,right,epsabs=2e-12,epsrel=2e-12,limit=100)
        total+=v;err+=e;vals.append(total);last=right
    return np.array(vals),err

def build(n):
    start=time.perf_counter();pos=np.geomspace(1e-5,256,n//2);x=np.concatenate((-pos[::-1],[0.],pos));hs=np.geomspace(1e-8,128,n)
    with ProcessPoolExecutor(max_workers=8) as pool:rows=list(pool.map(row,((h,pos)for h in hs),chunksize=4))
    positive=np.array([r[0]for r in rows]);T=np.concatenate((-positive[:,1:][:,::-1],positive),axis=1)
    assert np.all(np.diff(T,axis=1)>0)
    tf=T.astype(np.float32);assert np.all(np.diff(tf,axis=1)>0)
    check=max(abs(T[j,k]-time_coordinate(x[k],hs[j]))for j in [0,n//2,n-1]for k in [0,len(x)//4,len(x)-1])
    path=ROOT/'data/lut';path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'time_{n}.npz',x=x.astype(np.float32),logh=np.log(hs).astype(np.float32),time=tf,time_f64=T)
    p=path/f'time_{n}.npz';meta=dict(nominal_resolution=n,shape=list(tf.shape),domain={'x':[-256,256],'abs_h':[1e-8,128]},dtype='f32 online / f64 offline',bytes_online=int(tf.nbytes+4*(len(x)+len(hs))),precompute_seconds=time.perf_counter()-start,quadrature_estimated_error_max=float(max(r[1]for r in rows)),independent_spot_check_error=check,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),strictly_monotone_rows=True,interpolation='shared x knots; linear in x and log(abs(h)); same interpolant inverted',fallback='bodyrk4_0.1 for h=0, tiny h, input or output out of bounds',training='general function sampling; no case IDs or reference arrays used')
    p.with_suffix('.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--size',type=int,nargs='+',default=[64,128,256]);a=p.parse_args()
    for n in a.size:build(n)
