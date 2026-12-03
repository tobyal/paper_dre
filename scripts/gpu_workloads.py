import json,time,sys
import numpy as np
from mixwell import ROOT
from mixwell.gpu import GPU
from mixwell.candidates import library_transform
from mixwell.candidates import run as candidate_cpu
from mixwell.baseline.cpu import run as baseline_cpu
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen();z=np.load(ROOT/'data/cases/development.npz');c=z['cases'];rng=np.random.default_rng(20261203)
    active=c[(z['group']=='G0')&(c[:,3]==1)].copy()
    mixed=c[np.isin(z['group'],['G0','G1','G2'])&(c[:,3]==0)].copy()
    masked=c[c[:,3]==1].copy()
    ordered=active[np.lexsort((active[:,0],active[:,1],active[:,4]))]
    work={'active':active,'mixed_lengths':mixed,'masked_mixed':masked,'spatial_ordered':ordered,'shuffled':ordered[rng.permutation(len(ordered))]}
    base=GPU();cand=GPU.__new__(GPU);cand.ctx=base.ctx;cand.library=library_transform('bodyrk4_0.2')(base.library);cand.full=False;cand.cache={};rows=[]
    for label,seed in work.items():
        for n in [65536,262144,1048576]:
            batch=np.ascontiguousarray(seed[np.arange(n)%len(seed)])
            probe=batch[np.linspace(0,n-1,128,dtype=int)]
            bp,_=base.run(probe);cp,_=cand.run(probe)
            be=np.linalg.norm(bp-baseline_cpu(probe)[0],axis=1)/probe[:,2]
            ce=np.linalg.norm(cp-candidate_cpu(probe,'bodyrk4_0.2')[0],axis=1)/probe[:,2]
            assert np.isfinite(bp).all() and np.isfinite(cp).all()
            base.run(batch,timing=True,warmup=5,repeats=1);cand.run(batch,timing=True,warmup=5,repeats=1)
            tb=[];tc=[];checks=[]
            for rep in range(15):
                pair=[('baseline',base),('candidate',cand)] if rep%2==0 else [('candidate',cand),('baseline',base)]
                for name,gpu in pair:
                    out,t=gpu.run(batch,timing=True,warmup=0,repeats=1)
                    (tb if name=='baseline' else tc).extend(t);checks.append(float(np.sum(out,dtype=float)))
            row=dict(workload=label,n=n,method='bodyrk4_0.2',baseline_ms=tb,candidate_ms=tc,baseline_median_ms=float(np.median(tb)),candidate_median_ms=float(np.median(tc)),speedup=float(np.median(tb)/np.median(tc)),baseline_p10_p90=np.quantile(tb,[.1,.9]).tolist(),candidate_p10_p90=np.quantile(tc,[.1,.9]).tolist(),output_checksums=checks,protocol='5 warmups; 15 alternating device-elapsed queries, order alternates; transfers excluded, output consumed',command=sys.argv)
            row.update(shared_context=True,baseline_cpu_agreement_p99=float(np.quantile(be,.99)),candidate_cpu_agreement_p99=float(np.quantile(ce,.99)))
            rows.append(row);print(json.dumps({k:row[k]for k in ['workload','n','baseline_median_ms','candidate_median_ms','speedup']}),flush=True)
            (ROOT/'experiments/gpu_workloads.json').write_text(json.dumps(rows,indent=2))
    verify_frozen()

if __name__=='__main__':main()
