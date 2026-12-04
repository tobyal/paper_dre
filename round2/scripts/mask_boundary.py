"""Additional closed-region test crossing the original 5--10 mask transition.
The original core-boundary mixing floor remains unchanged.
"""
import json
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.solvers.runtime import CPU
from round2.bench.cases import mask
from round2.scripts.conservation import polygon,makecases

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];models=[('ideal',spec('ideal')),('ideal_mask',spec('ideal')),('quintic',spec()),('wendland',spec('wendland')),('bernstein',best)];rows=[]
    for name,s in models:
        cpu=CPU(s)
        for n in [512,2048,8192,32768]:
            t=np.arange(n)*2*np.pi/n;p=np.c_[10+3*np.cos(t),6+3*np.sin(t)];c=makecases(p);d=cpu.run(c,.025,-1 if s['family']=='ideal' else 2)[:,:2]
            if name=='ideal_mask':d*=mask(c)[:,None]
            mapped=p+d;rows.append(dict(method=name,kernel=s,n=n,initial_center=[10,6],initial_radius=3,length=20,relative_area_error=float(polygon(mapped)/polygon(p)-1),boundary_length=float(np.linalg.norm(np.roll(mapped,-1,axis=0)-mapped,axis=1).sum()),meaning='independent of the frozen core-mixing floor; this boundary intersects the mask transition'))
            if n==8192:np.savez_compressed(ROOT/'outputs/fields'/f'mask-boundary-{name}.npz',initial=p,mapped=mapped)
        print(rows[-1],flush=True)
    (ROOT/'experiments/mask_boundary.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
