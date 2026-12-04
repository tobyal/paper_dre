"""Diagnose existing heldout failures; never rerun GPU selection or tune parameters."""
import json,hashlib
import numpy as np
from round2 import ROOT
from round2.bench.reference_cache import reference
from round2.bench.cases import body
from round2.bench.metrics import distribution
from round2.kernels.spec import signature
from round2.solvers.runtime import CPU

def main():
    p=ROOT/'experiments';lock=json.loads((p/'final_selection.json').read_text())
    folder=p/'runs'/f'{signature(lock["kernel"])}-a0.1-e2-s0-gpu-heldout-heldout'
    z=np.load(folder/'raw.npz');ids=np.argsort(z['error'])[-12:][::-1];c=z['cases'][ids]
    tight,meta=reference(c,lock['kernel'],tight=True,workers=8);cpu=CPU(lock['kernel']).run(c,.025,2)[:,:2];q,_,_,_=body(c)
    f=c.astype('f4');ef=f[:,4:6]-f[:,6:8];ef/=np.linalg.norm(ef,axis=1)[:,None];nf=np.c_[-ef[:,1],ef[:,0]];yf=np.sum((f[:,:2]-f[:,6:8])/f[:,2:3]*nf,axis=1)
    rows=[dict(index=int(i),input=c[j].tolist(),error=float(z['error'][i]),body64=q[j].tolist(),body32_y=float(yf[j]),default_vs_tight=float(np.linalg.norm(z['reference'][i]-tight[j])/c[j,2]),cpu64_0025_vs_tight=float(np.linalg.norm(cpu[j]-tight[j])/c[j,2])) for j,i in enumerate(ids)]
    out=dict(purpose='Post-lock failure diagnosis only. No selection, tuning, threshold changes or heldout GPU rerun.',selection_sha256=hashlib.sha256((p/'final_selection.json').read_bytes()).hexdigest(),rows=rows,reference=meta,reference_convergence=distribution(np.linalg.norm(z['reference'][ids]-tight,axis=1)/c[:,2]),cpu64_check=distribution(np.linalg.norm(cpu-tight,axis=1)/c[:,2]))
    (p/'heldout_failure_diagnostics.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
