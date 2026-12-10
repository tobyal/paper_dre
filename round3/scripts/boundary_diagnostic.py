"""Disclose the tiny interior truncation introduced by the rounding band."""
import json
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.solvers.runtime import CPU
from round3.bench.reference_cache import reference
from round3.scripts.support_audit import outside

def main():
    delta=np.array([0.,1e-14,1e-13,1e-12,1e-10,1e-8]);c=np.zeros((len(delta),8));c[:,0]=1;c[:,1]=10-delta;c[:,2]=1;c[:,4]=2;s=method('world64');out=CPU(s).run(c,.05,3);ref,meta=reference(c,s,tight=True,workers=1)
    rows=[dict(requested_depth=d,input=c[i].tolist(),exact_exterior=outside(c[i]),candidate=out[i,:2].tolist(),reference=ref[i].tolist(),error=float(np.linalg.norm(out[i,:2]-ref[i])),steps=float(out[i,2])) for i,d in enumerate(delta)]
    (ROOT/'experiments/boundary_diagnostic.json').write_text(json.dumps(dict(rows=rows,reference=meta,purpose='Synthetic float64 boundary probes, compiled CPU counterpart; not selection data or a universal truncation bound'),indent=2));print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
