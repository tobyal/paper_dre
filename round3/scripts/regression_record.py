"""Quantify repair on disclosed old worst cases, never treated as fresh holdout."""
import json
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.bench.reference_cache import reference
from round3.bench.metrics import distribution
from round3.gpu.runner import GPU

def main():
    old=json.loads((ROOT/'experiments/published_failure_replication.json').read_text());c=np.load(ROOT.parent/'round2/data/heldout/cases.npz')['cases'][old['indices']];truth,meta=reference(c,method(),tight=True,workers=4);g=GPU();rows=[]
    for mode,a in [('mixed',.1),('state64',.1),('world64',.05)]:
        out=g.run(c,method(mode),a,3);err=np.linalg.norm(out[:,:2]-truth,axis=1)/c[:,2];rows.append(dict(mode=mode,alpha=a,events=3,error=distribution(err),values=err.tolist(),output=out.tolist()))
    (ROOT/'experiments/published_failure_repair.json').write_text(json.dumps(dict(purpose='Disclosed Round 2 worst 12 inputs, regression only, not new validation',old_max=old['max'],reference=meta,rows=rows),indent=2));print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
