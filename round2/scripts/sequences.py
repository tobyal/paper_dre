import json,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.render.scenes import sequence,FAMILIES,SEQUENCE_SEEDS
from round2.render.runner import SequenceGPU
from round2.reference.ode import flow
from round2.bench.metrics import distribution

def inverse(strokes):return [dict(a=s['b'],b=s['a'],eps=s['eps']) for s in reversed(strokes)]

def ref_point(arg):
    point,strokes,s,masked=arg;p=np.array(point,dtype=float);snap={}
    # Input stroke geometry is exactly float32, as on GPU. Point state remains float64.
    for k,st in enumerate(reversed(strokes)):
        a=np.array(st['a'],dtype='f4').astype(float);b=np.array(st['b'],dtype='f4').astype(float);eps=float(np.float32(st['eps']));dif=a-b;L=np.linalg.norm(dif);e=dif/L;n=np.array([-e[1],e[0]]);r=(p-b)/eps;q=np.array([r@e,r@n]);ell=L/eps
        dist=np.hypot(q[0]-np.clip(q[0],0,ell),q[1])
        compact=s['family']!='ideal'
        if (compact and dist>=s['rc']) or (masked and dist>=10):continue
        d=flow(q,ell,s)['d'];world=eps*(d[0]*e+d[1]*n)
        if masked:
            t=np.clip((dist-5)/5,0,1);world*=1-t*t*(3-2*t)
        p+=world
    return p

def reference_points(points,strokes,s,masked=False):
    key=hashlib.sha256(np.asarray(points).tobytes()+json.dumps([strokes,s,masked],sort_keys=True).encode()+(ROOT/'scripts/sequences.py').read_bytes()).hexdigest()
    path=ROOT/'data/cache'/f'sequence-{key}.npz'
    if path.exists():return np.load(path)['mapped']
    with ProcessPoolExecutor(max_workers=4) as pool:r=np.array(list(pool.map(ref_point,[(p,strokes,s,masked) for p in points],chunksize=8)))
    np.savez_compressed(path,mapped=r);return r

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];models=[('official_mask',None),('original_unmasked',spec('ideal')),('quintic',spec()),('best',best)]
    gpu=SequenceGPU();rng=np.random.default_rng(202612049);points=np.r_[rng.uniform(-5,5,(2048,2)),rng.uniform(-.6,.6,(2048,2))].astype('f4');rows=[]
    rawdir=ROOT/'outputs/metrics/sequences';rawdir.mkdir(parents=True,exist_ok=True)
    for family in FAMILIES:
        for seed in SEQUENCE_SEEDS:
            full=sequence(family,seed)
            for count in [20,100,500,1000]:
                strokes=full[:count]
                for method,s in models:
                    key=f'{family}-{seed}-{count}-{method}';path=rawdir/(key+'.npz');start=time.perf_counter()
                    mapped=gpu.run(points,strokes,method,s);back=gpu.run(mapped,inverse(strokes),method,s)
                    row=dict(family=family,seed=seed,count=count,method=method,kernel=s,n=len(points),reverse=distribution(np.linalg.norm(back-points,axis=1)),seconds=time.perf_counter()-start,invalid=int(np.sum(~np.isfinite(mapped))),reference=None)
                    # Independent samples > round one's 32; early levels have 1000/4096 points.
                    nref=0
                    if seed==SEQUENCE_SEEDS[0] and family in ['sparse','cluster','reversal'] and method in ['quintic','best']:
                        nref=4096 if count==20 else 1000 if count==100 else 100
                    if nref:
                        ids=np.linspace(0,len(points)-1,nref).astype(int);ref=reference_points(points[ids],strokes,s)
                        row['reference']=dict(n=nref,method='independent scalar DOP853, exact support identity only',error=distribution(np.linalg.norm(mapped[ids]-ref,axis=1)))
                        np.savez_compressed(path,points=points,mapped=mapped,back=back,ref_ids=ids,reference=ref)
                    else:np.savez_compressed(path,points=points,mapped=mapped,back=back)
                    rows.append(row);print(key,'reverse_p99',row['reverse']['p99'],'nref',nref,flush=True)
                    (ROOT/'experiments/sequences.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
