"""Complete the 100-point independent reference for every application seed."""
import json,time
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.reference.sequences import reference
from round3.bench.metrics import distribution

def main():
    cfg=json.loads((ROOT/'configs/application.json').read_text());ids=np.linspace(0,4095,100).astype(int);rows=[]
    for family in cfg['sequence_families']:
        for seed in cfg['sequence_seeds']:
            # First-seed references are already building in another CPU job.
            if seed==202612104 and family!='cross':continue
            key=f'{family}-{seed}';p=np.load(ROOT/'data/application'/f'{key}.npz')['points'];st=json.loads((ROOT/'data/application'/f'{key}.json').read_text())
            for count in [100,1000]:
                _,m=reference(p[ids],st[:count],method(),workers=16);rows.append(dict(family=family,seed=seed,count=count,reference=m));print(key,count,m['seconds'],flush=True)
                (ROOT/'experiments/sequence_reference_build_all.json').write_text(json.dumps(rows,indent=2))
    while not (ROOT/'experiments/sequences_complete.json').exists():time.sleep(10)
    records=json.loads((ROOT/'experiments/sequences.json').read_text())
    for r in records:
        if r['kernel'] is None or r['reference'] is not None:continue
        key=f"{r['family']}-{r['seed']}";p=np.load(ROOT/'data/application'/f'{key}.npz')['points'];st=json.loads((ROOT/'data/application'/f'{key}.json').read_text());ref,m=reference(p[ids],st[:r['count']],r['kernel'],workers=16)
        path=ROOT/'outputs/sequences'/f"{key}-{r['count']}-{r['method']}.npz"
        with np.load(path) as z:raw={k:z[k] for k in z.files}
        r['reference']=dict(metadata=m,error=distribution(np.linalg.norm(raw['mapped'][ids]-ref,axis=1)));raw.update(ref_ids=ids,reference=ref);np.savez_compressed(path,**raw)
    (ROOT/'experiments/sequences.json').write_text(json.dumps(records,indent=2));(ROOT/'experiments/sequence_references_all_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
