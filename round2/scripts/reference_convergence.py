import json
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.bench.evaluate import cases
from round2.bench.reference_cache import reference
from round2.bench.metrics import distribution

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];rows=[]
    for s in [spec(),spec('wendland'),best]:
        for split in ['development','validation']:
            c,regions,lengths=cases('standard',split);ids=np.arange(0,len(c),211);base,meta=reference(c,s);tight,tm=reference(c[ids],s,tight=True,workers=8);error=np.linalg.norm(tight-base[ids],axis=1)/c[ids,2]
            rows.append(dict(kernel=s,split=split,n=len(ids),error=distribution(error),reference=meta,tighter_reference=tm,indices=ids.tolist(),certified_at_1e_6=bool(np.max(error)<1e-6)));print(s['family'],split,rows[-1]['error'],flush=True)
    (ROOT/'experiments/reference_convergence.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
