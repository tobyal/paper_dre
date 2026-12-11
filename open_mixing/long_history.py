"""Whole-history reversibility independently of any long ODE reference."""
import json
import numpy as np
from open_mixing import ROOT
from open_mixing.pipeline import Pipeline, RenderJob
from open_mixing.scenes import VIEWS, scene
from round3.bench.metrics import distribution


def main():
    lock=json.loads((ROOT/'experiments/selection.json').read_text())
    gpu=Pipeline()
    rows=[]
    raw={}
    for name in ['heldout_curve','heldout_sparse','heldout_dense']:
        st,k=scene(name)
        reverse=st[::-1].copy()
        reverse[:,:4]=reverse[:,[2,3,0,1]]
        rng=np.random.default_rng(202612117)
        points=np.concatenate([rng.uniform(-1,1,(2048,2)),rng.uniform(-.36,.36,(2048,2))]).astype('f4')
        raw[name+'_inputs']=points
        for model in ['official','mixed','world64','dipole']:
            job=RenderJob(gpu,st,k,(128,64),VIEWS['overview'],model,lock['chosen'])
            rev=RenderJob(gpu,reverse,k,(128,64),VIEWS['overview'],model,lock['chosen'])
            mapped,_=job.map(points)
            back,_=rev.map(mapped)
            err=np.linalg.norm(back-points,axis=1)
            row=dict(scene=name,model=model,count=len(st),inverse=distribution(err),
                     interior_inverse=distribution(err[2048:]),
                     displacement=distribution(np.linalg.norm(mapped-points,axis=1)))
            rows.append(row)
            raw[name+'_'+model+'_mapped']=mapped
            raw[name+'_'+model+'_restored']=back
            print(name,model,row['inverse'].get('p99'),row['inverse']['invalid'],flush=True)
            job.close()
            rev.close()
    np.savez_compressed(ROOT/'experiments/long_history_arrays.npz',**raw)
    (ROOT/'experiments/long_history.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
