import json,hashlib
import numpy as np
from round3 import ROOT
from round3.render.scenes import sequence,points

def main():
    target=ROOT/'configs/application_manifest.json';assert not target.exists()
    cfg=json.loads((ROOT/'configs/application.json').read_text());folder=ROOT/'data/application';folder.mkdir(exist_ok=True);paths=[]
    for fam in cfg['sequence_families']:
        for seed in cfg['sequence_seeds']:
            name=f'{fam}-{seed}';p=folder/(name+'.json');p.write_text(json.dumps(sequence(fam,seed),separators=(',',':')));paths.append(p)
            p=folder/(name+'.npz');np.savez_compressed(p,points=points(family=fam,path_seed=seed));paths.append(p)
    paths.extend(ROOT/x for x in ['configs/application.json','render/scenes.py','reference/sequences.py'])
    target.write_text(json.dumps(dict(phase='Before application runs; numeric reference/thresholds unchanged',point_strata=[1024,2048,1024],near_axis='Seed-dependent fixed global rotation, also applied to initial points. The three paths are distinct; float32 geometry identical across methods.',files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2))
    print('Fresh composition inputs frozen:',len(paths))

if __name__=='__main__':main()
