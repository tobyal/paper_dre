"""Post-selection diagnostics only; no solver, input, or threshold changes."""
import json,time
import numpy as np
from mixwell import ROOT
from mixwell.bench.data import load
from mixwell.candidates import run
from scripts.research_integrators import verify_frozen

def timed(c,name):
    for _ in range(5):run(c,name)
    vals=[]
    for _ in range(15):
        t=time.perf_counter();out,_=run(c,name);vals.append((time.perf_counter()-t)*1000)
        assert np.isfinite(out).all()
    return dict(samples_ms=vals,median_ms=float(np.median(vals)),p90_ms=float(np.percentile(vals,90)))

def main():
    verify_frozen();cases=load(suite='quick')[0]['cases'];rows=[]
    for name in ['lut64','lut128','lut256','lutcubic256','hybridcubic256']:
        _,flags=run(cases,name);idx=flags!=0
        rows.append(dict(method=name,n=len(cases),fallback_count=int(idx.sum()),fallback_fraction=float(idx.mean()),full=timed(cases,name),fallback_subset=timed(cases[idx],name),nonfallback_subset=timed(cases[~idx],name),scope='CPU f32; same full solver on partitioned input; subset measurements include dispatch overhead and are not additive instruction profiling; compilation excluded; necessary fallback remains enabled'))
    (ROOT/'experiments/fallback_costs.json').write_text(json.dumps(rows,indent=2))
    aa=[]
    for method in ['baseline','best']:
        for scene in ['single_crop','birdwing_crop']:
            a=np.load(ROOT/f'outputs/{method}/{scene}-128-64spp/fields.npz')['linear_rgb']
            b=np.load(ROOT/f'outputs/{method}/{scene}-128-256spp/fields.npz')['linear_rgb']
            aa.append(dict(method=method,scene=scene,spp=[64,256],linear_rgb_mae=float(np.mean(abs(a-b))),linear_rgb_rmse=float(np.sqrt(np.mean((a-b)**2))),max=float(abs(a-b).max()),scope='Sampling convergence diagnostic of the same solver; neither image is an exact color ground truth'))
    (ROOT/'experiments/sampling_convergence.json').write_text(json.dumps(aa,indent=2))
    print(json.dumps(dict(fallback=[{k:r[k]for k in ['method','fallback_count','fallback_fraction']}for r in rows],sampling=aa),indent=2))
    verify_frozen()

if __name__=='__main__':main()
