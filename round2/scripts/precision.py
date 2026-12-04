import json
import numpy as np
from round2 import ROOT
from round2.gpu.runner import GPU
from round2.solvers.runtime import CPU
from round2.bench.evaluate import evaluate
from round2.bench.reference_cache import reference
from round2.bench.metrics import distribution

def main():
    base=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];g=GPU();rows=[];variants=[dict(base,coordinates='float64'),dict(base,compensated=True),dict(base,coordinates='float64',compensated=True)]
    c=np.load(ROOT/'outputs/metrics/stress-bernstein.npz')['cases'];ref,_=reference(c,base)
    for s in variants:
        result=evaluate(s,gpu=g);a=g.run(c,s);cpu=CPU(s,'float32').run(c);rows.append(dict(kernel=s,run_id=result['run_id'],position_status=result['status'],stress=distribution(np.linalg.norm(a[:,:2]-ref,axis=1)/c[:,2]),cpu_gpu_disagreement=distribution(np.linalg.norm(a[:,:2]-cpu[:,:2],axis=1)/c[:,2])))
        print(rows[-1],flush=True)
    chosen=variants[-1]
    if rows[-1]['position_status']=='KEEP_ACCURACY_POSITION':
        for split in ['development','validation']:
            for event in [-1,2]:evaluate(chosen,events=event,suite='standard',split=split,gpu=g)
    else:chosen=None
    (ROOT/'experiments/precision.json').write_text(json.dumps(dict(rows=rows,provisional_robust_kernel=chosen),indent=2))

if __name__=='__main__':main()
