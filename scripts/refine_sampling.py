import json,time
import numpy as np
from mixwell import ROOT
from mixwell.render.__main__ import render
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen();rows=json.loads((ROOT/'experiments/sampling_convergence.json').read_text())
    rows=[r for r in rows if r['spp']==[64,256]]
    for method,folder in [('baseline','baseline'),('bodyrk4_0.2','best')]:
        for scene in ['single_crop','birdwing_crop']:
            t=time.perf_counter();render(scene,128,1024,method)
            a=np.load(ROOT/f'outputs/{folder}/{scene}-128-256spp/fields.npz')['linear_rgb']
            b=np.load(ROOT/f'outputs/{folder}/{scene}-128-1024spp/fields.npz')['linear_rgb']
            r=dict(method=folder,scene=scene,spp=[256,1024],linear_rgb_mae=float(abs(a-b).mean()),linear_rgb_rmse=float(np.sqrt(np.mean((a-b)**2))),max=float(abs(a-b).max()),seconds=time.perf_counter()-t,scope='Sampling convergence only; fixed square lattice; 1024 spp is not exact color truth')
            rows.append(r);(ROOT/'experiments/sampling_convergence.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
    verify_frozen()

if __name__=='__main__':main()
