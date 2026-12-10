import json,time,hashlib
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.bench.decisions import provisional
from round3.bench.metrics import distribution
from round3.render.runner import SequenceGPU
from round3.render.scenes import inverse
from round3.reference.sequences import reference

def main():
    assert (ROOT/'experiments/profile_complete.json').exists()
    assert (ROOT/'experiments/profile_application_v2_complete.json').exists()
    manifest=json.loads((ROOT/'configs/application_manifest.json').read_text())
    for p,h in manifest['files'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    chosen=provisional();gpu=SequenceGPU();old=dict(family='quintic',rc=10.,r0=5.,_round2=True)
    methods=[('official_mask',None,.1,2),('original_unmasked',None,.1,2),('round2_C1',old,.1,2),('mixed',method(),.1,3),('selected',chosen['kernel'],chosen['alpha'],chosen['events'])]
    (ROOT/'experiments/sequence_methods.json').write_text(json.dumps(dict(methods=methods,note='Selected already equals world64 C1 alpha .05 E3; identical duplicate omitted.'),indent=2))
    rows=[];folder=ROOT/'outputs/sequences';folder.mkdir(exist_ok=True);cfg=json.loads((ROOT/'configs/application.json').read_text())
    for fam in cfg['sequence_families']:
        for seed in cfg['sequence_seeds']:
            key=f'{fam}-{seed}';points=np.load(ROOT/'data/application'/f'{key}.npz')['points'];full=json.loads((ROOT/'data/application'/f'{key}.json').read_text())
            for count in [100,1000]:
                for label,s,a,e in methods:
                    t=time.perf_counter();mapped=gpu.run(points,full[:count],label,s,a,e);back=gpu.run(mapped,inverse(full[:count]),label,s,a,e)
                    invalid_forward=int(np.sum(~np.isfinite(mapped).all(axis=1)));invalid_reverse=int(np.sum(~np.isfinite(back).all(axis=1)))
                    r=dict(driver_version=3,driver_sha256=hashlib.sha256((ROOT/'render/runner.py').read_bytes()).hexdigest(),family=fam,seed=seed,count=count,method=label,kernel=s,alpha=a,events=e,n=len(points),seconds=time.perf_counter()-t,reverse=distribution(np.linalg.norm(back-points,axis=1)),invalid=int(np.sum(~np.isfinite(mapped).all(axis=1)|~np.isfinite(back).all(axis=1))),invalid_forward=invalid_forward,invalid_reverse=invalid_reverse,status='FAILED_NONFINITE' if invalid_forward or invalid_reverse else 'COMPLETE',reference=None)
                    raw=dict(points=points,mapped=mapped,back=back)
                    if s is not None and seed==202612104 and fam in ['sparse','cluster','reversal','near_axis']:
                        ids=np.linspace(0,len(points)-1,100).astype(int);ref,meta=reference(points[ids],full[:count],s);r['reference']=dict(metadata=meta,error=distribution(np.linalg.norm(mapped[ids]-ref,axis=1)));raw.update(ref_ids=ids,reference=ref)
                    np.savez_compressed(folder/f'{key}-{count}-{label}.npz',**raw);rows.append(r);print(key,count,label,r['reverse']['p99'],flush=True)
                    (ROOT/'experiments/sequences.json').write_text(json.dumps(rows,indent=2))
    # Independent reference-convergence probes; these certify reference stability,
    # not a tuned candidate, and do not affect the selected parameters.
    conv=[]
    for fam in ['cluster','near_axis']:
        key=f'{fam}-202612104';p=np.load(ROOT/'data/application'/f'{key}.npz')['points'];st=json.loads((ROOT/'data/application'/f'{key}.json').read_text());ids=np.linspace(0,len(p)-1,12).astype(int)
        for s in [method(),chosen['kernel']]:
            d,m=reference(p[ids],st,s);t,tm=reference(p[ids],st,s,tight=True);conv.append(dict(family=fam,kernel=s,default=m,tight=tm,difference=distribution(np.linalg.norm(t-d,axis=1))))
    (ROOT/'experiments/sequence_reference_convergence.json').write_text(json.dumps(conv,indent=2));(ROOT/'experiments/sequences_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
