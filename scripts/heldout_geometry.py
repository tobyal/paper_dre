"""Independent post-selection geometry audit; never changes frozen acceptance."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from mixwell import ROOT
from mixwell.reference.ode import reverse_drift
from mixwell.bench.metrics import geometry,distribution
from mixwell.bench.acceptance import solver
from scripts.research_integrators import verify_frozen

def one(c):return reverse_drift(c[:2],c[2],c[4:6],c[6:8],bool(c[3]),rtol=1e-12,atol=1e-24,max_step=.1)[0]

def main():
    verify_frozen();z=np.load(ROOT/'data/cases/heldout.npz')
    sel=np.isin(z['local_index'],[0,31,127,383]);c=z['cases'][sel].astype(float);n=len(c)//2
    np.savez_compressed(ROOT/'outputs/stress/heldout_geometry_inputs.npz',cases=c,case_id=z['case_id'][sel])
    with ProcessPoolExecutor(max_workers=8) as pool:
        ref=geometry(c,lambda q:np.array(list(pool.map(one,q,chunksize=8))),steps=(.003,.001,.0003))
    ds=[np.array(ref['area'][h]['det'])for h in ['0.003','0.001','0.0003']]
    valid0=(abs(ds[0][:n]-ds[2][:n])<.001)&(abs(ds[1][:n]-ds[2][:n])<.001)&(abs(ds[2][:n]-1)<.01)
    valid=np.tile(valid0,2);lim=json.loads((ROOT/'configs/acceptance_standard.json').read_text())['geometry_limits']
    methods={};base_det=None;basestats={}
    for name in ['baseline','bodyrk4_0.2','bodyrk4_0.1']:
        fun,gpu=solver(name,'gpu');raw=geometry(c,fun,steps=(.003,));d=np.array(raw['area']['0.003']['det']);rv=np.array(raw['reverse_values']);stats={};violations=[]
        if base_det is None:base_det=d
        for mask in [0,1]:
            ix=valid&(c[:,3]==mask);stats[str(mask)]={'area':distribution(abs(d[ix]-1)),'reverse':distribution(rv[ix]),'n':int(ix.sum())}
            if name=='baseline':basestats[str(mask)]=stats[str(mask)]
            else:
                for label in ['area','reverse']:
                    for q in ['p95','p99']:
                        threshold=1.02*basestats[str(mask)][label][q]+lim[str(mask)][label+'_floor']
                        if stats[str(mask)][label][q]>threshold:violations.append(dict(mask=mask,metric=label+'_'+q,value=stats[str(mask)][label][q],limit=threshold))
        folds=int(np.sum(valid&(d<=0)&(base_det>0)))
        if folds:violations.append(dict(metric='new_reliable_folds',value=folds))
        methods[name]=dict(raw=raw,stats=stats,violations=violations,new_reliable_folds=folds)
        print(json.dumps(dict(method=name,stats=stats,violations=violations)),flush=True)
    result=dict(scope='New heldout geometry, post-selection diagnostic; same v2 reference-validity rule and same frozen rho/floors, applied to same-input baseline; not substituted into original acceptance or used to retune',selection='heldout local_index in [0,31,127,383] in every group/length/mask',samples=len(c),reliable=int(valid.sum()),unreliable=int((~valid).sum()),reference=ref,reliable_mask=valid.tolist(),methods=methods)
    (ROOT/'experiments/heldout_geometry.json').write_text(json.dumps(result,indent=2));verify_frozen()

if __name__=='__main__':main()
