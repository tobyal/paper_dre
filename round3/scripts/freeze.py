"""One-time pre-search freeze; never overwrite an existing manifest."""
import hashlib,json,subprocess
import numpy as np
from round3 import ROOT
from round3.bench.cases import generate

def main():
    target=ROOT/'configs/frozen_manifest.json';assert not target.exists()
    inherited=json.loads((ROOT/'configs/inherited_manifest.json').read_text())
    for p,h in inherited['files'].items():assert hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()==h,p
    for split,n in [('development',22528),('validation',22528),('heldout',24640)]:
        c,r,l=generate(n,split);p=ROOT/'data'/split;p.mkdir(parents=True,exist_ok=True);np.savez_compressed(p/'cases.npz',cases=c,regions=r,lengths=l)
    acceptance=json.loads((ROOT.parent/'round2/configs/acceptance.json').read_text());acceptance['version']=3;acceptance['source']='Round3: inherited numerical limits unchanged, new all-region rotated data and precise-I/O controls; no new physical search.';acceptance['budget_groups']=8
    acceptance['round3']=dict(events=[-1,1,3],precision=['mixed','state64','world64'],alphas=[.05,.1,.2],support='exact output zero on independently classified exterior; conservative 32-epsilon64 capsule rounding band is disclosed',holdout_once=True)
    (ROOT/'configs/acceptance.json').write_text(json.dumps(acceptance,indent=2))
    names=['program.md','configs/methods.py','configs/acceptance.json','configs/application.json','bench/cases.py','bench/metrics.py','bench/reference_cache.py','bench/evaluate.py','reference/ode.py','reference/geometry.py','experiments/hypotheses.md']
    names += [str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('*.py')]
    names += [f'data/{x}/cases.npz' for x in ['development','validation','heldout']]
    files={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in names}
    target.write_text(json.dumps(dict(version=1,phase='Before formal search; pilot only completed',files=files,inherited_manifest_sha256=hashlib.sha256((ROOT/'configs/inherited_manifest.json').read_bytes()).hexdigest()),indent=2))
    print('Frozen',len(files),'protocol files; new heldout generated but not evaluated')

if __name__=='__main__':main()
