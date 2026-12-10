"""Post-search reference convergence; never changes the frozen reference."""
import json
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.bench.reference_cache import reference
from round3.bench.metrics import distribution
from round3.bench.decisions import candidates,provisional

def main():
    rows=[]
    for split in ['development','validation']:
        z=np.load(ROOT/'data'/split/'cases.npz');c=z['cases'];regions=z['regions']
        ids=np.unique(np.concatenate([np.linspace(0,len(c)-1,132).astype(int)]+[np.flatnonzero(regions==g)[:4] for g in range(11)]))
        for family in ['quintic','bernstein']:
            s=method('world64',family);d,m=reference(c[ids],s,workers=16);t,tm=reference(c[ids],s,tight=True,workers=16)
            e=np.linalg.norm(d-t,axis=1)/c[ids,2]
            rows.append(dict(split=split,kernel=s,ids=ids.tolist(),default=m,tight=tm,difference=distribution(e),passed=bool(np.isfinite(e).all() and e.max()<1e-6)))
            np.savez_compressed(ROOT/'experiments'/f'reference-convergence-{family}-{split}.npz',cases=c[ids],default=d,tight=t,error=e)
            print(split,family,rows[-1]['difference'],flush=True)
    out=dict(rows=rows,passed=all(r['passed'] for r in rows),criterion='default-vs-tight normalized displacement max < 1e-6',local_gates=candidates(),provisional=provisional())
    (ROOT/'experiments/reference_certification.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
