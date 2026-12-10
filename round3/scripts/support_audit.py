"""Independent exact rational capsule predicate on quantized inputs."""
import json
from fractions import Fraction as F
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.kernels.spec import signature
from round3.bench.cases import body
from round3.bench.metrics import distribution

def outside(row,rc=10):
    x,y,eps,_,ax,ay,bx,by=map(lambda x:F(float(x)),row)
    vx=x-bx;vy=y-by;dx=ax-bx;dy=ay-by;ell2=dx*dx+dy*dy;dot=vx*dx+vy*dy;R2=(rc*eps)**2
    if dot<=0:return vx*vx+vy*vy>=R2
    if dot>=ell2:return (vx-dx)**2+(vy-dy)**2>=R2
    return (vx*dy-vy*dx)**2>=R2*ell2

def main():
    rows=[]
    for split in ['development','validation']:
        c=np.load(ROOT/'data'/split/'cases.npz')['cases'];ext=np.array([outside(x) for x in c]);q,l,_,_=body(c);dist=np.hypot(q[:,0]-np.clip(q[:,0],0,l),q[:,1]);r=(c[:,:2].astype(float)-c[:,6:8])/c[:,2,None];band=32*np.finfo(float).eps*(1+abs(r[:,0])+abs(r[:,1])+l);inside_band=(~ext)&(dist>=10-band)
        rec=dict(split=split,n=len(c),exact_exterior=int(ext.sum()),float64_classification_disagreements=int(np.sum(ext!=(dist>=10))),interior_in_conservative_band=int(inside_band.sum()),max_rounding_band=float(band.max()),max_interior_depth=float(np.maximum(0,10-dist[inside_band]).max(initial=0)),modes=[])
        for mode,a in [('mixed',.1),('state64',.1),('world64',.05)]:
            rid=f'{signature(method(mode))}-a{a}-e3-s0-gpu-standard-{split}';z=np.load(ROOT/'experiments/runs'/rid/'raw.npz');out=z['candidate'];ref=z['reference']
            rec['modes'].append(dict(mode=mode,run_id=rid,exterior_nonzero=int(np.sum(np.any(out[ext,:2]!=0,axis=1))),exterior_displacement=distribution(np.linalg.norm(out[ext,:2],axis=1)/c[ext,2]),truncated_interior_reference=distribution(np.linalg.norm(ref[inside_band],axis=1)/c[inside_band,2]) if inside_band.any() else None))
        rows.append(rec);print(split,rec['exact_exterior'],rec['interior_in_conservative_band'],flush=True)
    (ROOT/'experiments/support_audit.json').write_text(json.dumps(dict(predicate='Exact Python Fraction over float32 input values, squared segment distance without square root',rows=rows,scope='Finite sampled domains only; no proof of all floating-point inputs'),indent=2))

if __name__=='__main__':main()
