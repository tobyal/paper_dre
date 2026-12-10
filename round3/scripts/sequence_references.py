import json
import numpy as np
from round3 import ROOT
from round3.bench.decisions import provisional
from round3.configs.methods import method
from round3.reference.sequences import reference

def main():
    chosen=provisional();models=[method('mixed')]
    if chosen['kernel']['family']!='quintic':models.append(chosen['kernel'])
    rows=[];ids=np.linspace(0,4095,100).astype(int)
    for fam in ['sparse','cluster','reversal','near_axis']:
        name=f'{fam}-202612104';p=np.load(ROOT/'data/application'/f'{name}.npz')['points'];full=json.loads((ROOT/'data/application'/f'{name}.json').read_text())
        for count in [100,1000]:
            for s in models:
                _,m=reference(p[ids],full[:count],s);rows.append(dict(family=fam,count=count,kernel=s,metadata=m));print(fam,count,s['family'],m['seconds'],flush=True)
                (ROOT/'experiments/sequence_reference_build.json').write_text(json.dumps(rows,indent=2))
    (ROOT/'experiments/sequence_references_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
