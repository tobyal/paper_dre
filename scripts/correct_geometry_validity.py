"""Documented reference-difference validity fix; no candidate-dependent thresholds."""
import json,hashlib,shutil
from datetime import datetime,timezone
import numpy as np
import yaml
from mixwell import ROOT
from mixwell.bench.metrics import distribution

def main():
    cfg=yaml.safe_load((ROOT/'configs/benchmark.yaml').read_text())
    if cfg['version']!='replication-v1':raise RuntimeError('Correction is one-time and versioned')
    archive=ROOT/'experiments/framework_v1';archive.mkdir(exist_ok=False)
    for file in (ROOT/'configs').glob('*'):shutil.copy2(file,archive/file.name)
    ref=json.loads((ROOT/'outputs/baseline/geometry_reference_full.json').read_text())
    quant=json.loads((ROOT/'outputs/baseline/geometry_input_quantization.json').read_text())
    c=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases'];half=len(c)//2
    d3=np.array(ref['area']['0.003']['det']);d1=np.array(ref['area']['0.001']['det']);d2=np.array(ref['area']['0.0003']['det'])
    # Exact unmasked flow has det=1. A near-zero plateau under refinement is
    # not evidence of convergence. Both masks use paired unmasked validity.
    reliable0=(np.abs(d3[:half]-d2[:half])<.001)&(np.abs(d1[:half]-d2[:half])<.001)&(np.abs(d2[:half]-1)<.01)
    reliable=np.tile(reliable0,2)
    base=json.loads((ROOT/'outputs/baseline/baseline_standard.json').read_text());bd=np.array(base['geometry']['area']['0.003']['det']);rv=np.array(base['geometry']['reverse_values'])
    qd=np.array(quant['area']['0.003']['det']);rr=np.array(ref['reverse_values'])
    for suite in ['smoke','quick','standard']:
        path=ROOT/f'configs/acceptance_{suite}.json';lim=json.loads(path.read_text());gl=lim['geometry_limits']
        gl.update(reliable=reliable.tolist(),reliable_count=int(reliable.sum()),unreliable_count=int((~reliable).sum()),definition='paired UNMASKED B2 determinant at h=.0003 within .01 of exact value 1; h=.003/.001 agree with h=.0003 within .001. Same fixed subset for both masks; all raw geometry and all positional cases retained.')
        for mask in [0,1]:
            sel=reliable&(c[:,3]==mask)
            af=max(1e-6,float(np.quantile(np.abs(qd[sel]-d3[sel]),.99)),float(np.quantile(np.abs(d3[sel]-d2[sel]),.99)))
            rf=max(1e-6,float(np.quantile(rr[sel],.99)))
            gl[str(mask)]={'area':{m:1.02*distribution(np.abs(bd[sel]-1))[m]+af for m in ['p95','p99']},'reverse':{m:1.02*distribution(rv[sel])[m]+rf for m in ['p95','p99']},'area_floor':af,'reverse_floor':rf}
        path.write_text(json.dumps(lim,indent=2))
    cfg['version']='replication-v2';(ROOT/'configs/benchmark.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    path=ROOT/'configs/frozen_manifest.json';manifest=json.loads(path.read_text())
    manifest.update(version='replication-v2',correction='Known exact unmasked determinant required to reject false finite-difference convergence plateaus; all old runs retained and all candidates reevaluated.',corrected_at=datetime.now(timezone.utc).isoformat())
    for f in manifest['files']:manifest['files'][f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest,indent=2));print(json.dumps({'reliable':int(reliable.sum()),'unreliable':int((~reliable).sum()),'version':cfg['version']}))

if __name__=='__main__':main()
