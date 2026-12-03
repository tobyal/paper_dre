import json,hashlib,subprocess
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml
from mixwell import ROOT
from mixwell.bench.acceptance import measure,limits_from_baseline
from mixwell.bench.metrics import distribution,geometry
from mixwell.reference.ode import reverse_drift

def reference_one(c):return reverse_drift(c[:2],c[2],c[4:6],c[6:8],bool(c[3]),rtol=1e-12,atol=1e-24,max_step=.1)[0]

def main():
    if (ROOT/'configs/frozen_manifest.json').exists():raise RuntimeError('Already frozen; do not silently replace the manifest')
    summary=json.loads((ROOT/'outputs/baseline/replication_summary.json').read_text())
    assert summary['reference_metadata']['unresolved']==0
    assert summary['quadrature_error']['max']<1e-5
    assert summary['port_consistency']['normal']['p99']<=1e-4
    assert summary['port_consistency']['normal']['max']<=1e-3
    for scene in ['single','cross','nonpareil','birdwing','random20','random100','zoom']:
        assert json.loads((ROOT/f'outputs/baseline/{scene}-512-4spp/metrics.json').read_text())['finite_field']
    tests=subprocess.run([str(ROOT/'.venv/bin/python'),'-m','pytest','-q'],cwd=ROOT,capture_output=True,text=True)
    (ROOT/'experiments/pytest_freeze.log').write_text(tests.stdout+tests.stderr);assert tests.returncode==0
    c=np.load(ROOT/'outputs/baseline/geometry_inputs.npz')['cases'].astype(float)
    with ProcessPoolExecutor(max_workers=8) as pool:
        def fun(x):return np.array(list(pool.map(reference_one,x,chunksize=8)))
        refgeo=geometry(c,fun,steps=(.003,.001,.0003))
        # Quantization floor: same f64 reference evaluated at f32-quantized input.
        qgeo=geometry(c,lambda x:fun(x.astype(np.float32).astype(float)),steps=(.003,))
    (ROOT/'outputs/baseline/geometry_reference_full.json').write_text(json.dumps(refgeo,indent=2))
    (ROOT/'outputs/baseline/geometry_input_quantization.json').write_text(json.dumps(qgeo,indent=2))
    d1=np.array(refgeo['area']['.001' if '.001' in refgeo['area'] else '0.001']['det'])
    d2=np.array(refgeo['area']['0.0003']['det']);reliable=np.isfinite(d1)&np.isfinite(d2)&(np.abs(d1-d2)<.001)&(d2>0)
    b,_=measure('baseline','standard');cpu,_=measure('baseline','standard',backend='cpu')
    quick,_=measure('baseline','quick');smoke,_=measure('baseline','smoke')
    for name,value in [('baseline_standard',b),('baseline_cpu_standard',cpu),('baseline_quick',quick),('baseline_smoke',smoke)]:
        (ROOT/f'outputs/baseline/{name}.json').write_text(json.dumps(value,indent=2))
    for suite,base in [('standard',b),('quick',quick),('smoke',smoke)]:
        lim=limits_from_baseline(base,cpu if suite=='standard' else base)
        gl={'reliable':reliable.tolist(),'reliable_count':int(reliable.sum()),'unreliable_count':int((~reliable).sum()),'definition':'B2 determinants at h=.001 and .0003 agree within .001 and positive; excluded structural samples still reported and all positional tests retained'}
        baseline_det=np.array(b['geometry']['area']['0.003']['det']);rev=np.array(b['geometry']['reverse_values'])
        for mask in [0,1]:
            sel=reliable&(c[:,3]==mask)
            refd=np.array(refgeo['area']['0.003']['det']);quantd=np.array(qgeo['area']['0.003']['det'])
            area_floor=max(1e-6,float(np.quantile(np.abs(quantd[sel]-refd[sel]),.99)),float(np.quantile(np.abs(refd[sel]-d2[sel]),.99)))
            reverse_floor=max(1e-6,float(np.quantile(np.array(refgeo['reverse_values'])[sel],.99)))
            gl[str(mask)]={'area':{m:1.02*distribution(np.abs(baseline_det[sel]-1))[m]+area_floor for m in ['p95','p99']},'reverse':{m:1.02*distribution(rev[sel])[m]+reverse_floor for m in ['p95','p99']},'area_floor':area_floor,'reverse_floor':reverse_floor}
        lim['geometry_limits']=gl
        (ROOT/f'configs/acceptance_{suite}.json').write_text(json.dumps(lim,indent=2))
    cfg=yaml.safe_load((ROOT/'configs/benchmark.yaml').read_text());cfg.update(version='replication-v1',status='FROZEN_NUMERICAL_BASELINE')
    (ROOT/'configs/benchmark.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    paths=[]
    for base in ['mixwell/baseline','mixwell/reference','mixwell/bench','mixwell/gpu','mixwell/render','tests','configs','data/cases','data/scenes']:
        paths.extend(p for p in (ROOT/base).rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.suffix not in ['.so','.pyc'])
    paths.extend((ROOT/'upstream/mixwell-2026/public/code/glsl').glob('*.glsl'))
    manifest={'timestamp':datetime.now(timezone.utc).isoformat(),'scope':'numerical CPU/GPU baseline; official interactive demos and exact figure replication remain PARTIAL','upstream_sha':'33d1a1c305628511510e1b7340652b8919c93e34','files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (ROOT/'configs/frozen_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'status':'FROZEN_NUMERICAL_BASELINE','files':len(paths),'geometry_reliable':int(reliable.sum()),'geometry_unreliable':int((~reliable).sum())}),flush=True)

if __name__=='__main__':main()
