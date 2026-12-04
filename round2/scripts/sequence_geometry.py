import json,time
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.render.runner import SequenceGPU
from round2.render.scenes import sequence,SEQUENCE_SEEDS
from round2.bench.metrics import distribution

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];gpu=SequenceGPU();rng=np.random.default_rng(202612050);p=rng.uniform(-.65,.65,(1000,2)).astype('f4');rows=[]
    for family,seed in zip(['cluster','cross','reversal'],SEQUENCE_SEEDS):
        for count in [100,1000]:
            strokes=sequence(family,seed,count)
            for method,s in [('official_mask',None),('original_unmasked',None),('quintic',spec()),('best',best)]:
                mats=[]
                for delta in [1e-4,3e-5,1e-5]:
                    columns=[]
                    for k in range(2):
                        a=p.copy();b=p.copy();a[:,k]+=delta;b[:,k]-=delta
                        columns.append((gpu.run(a,strokes,method,s)-gpu.run(b,strokes,method,s))/(a[:,k]-b[:,k])[:,None])
                    mats.append(np.stack(columns,axis=-1))
                mats=np.array(mats,dtype=float);det=np.linalg.det(mats);sv=np.linalg.svd(mats[1],compute_uv=False);cond=sv[:,0]/np.maximum(sv[:,1],1e-30);spread=np.max(abs(det-det[1]),axis=0)
                trusted=(cond<1e5)&(spread<.02)&np.isfinite(det[1]);key=f'{family}-{seed}-{count}-{method}'
                row=dict(family=family,seed=seed,count=count,method=method,n=len(p),trusted=int(trusted.sum()),area_all=distribution(abs(det[1]-1)),area_trusted=distribution(abs(det[1,trusted]-1)),folds_all=int(np.sum(det[1]<=0)),folds_trusted=int(np.sum(det[1,trusted]<=0)),condition=distribution(cond),criterion='cond<1e5 and determinant spread<.02 over world steps 1e-4/3e-5/1e-5; no continuous J substituted')
                rows.append(row);np.savez_compressed(ROOT/'outputs/metrics'/f'sequence-geometry-{key}.npz',points=p,det=det,condition=cond,trusted=trusted,singular_values=sv)
                print(key,'trusted',row['trusted'],'area',row['area_trusted'],flush=True);(ROOT/'experiments/sequence_geometry.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
