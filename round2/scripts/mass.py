import json,time
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.render.runner import SequenceGPU
from round2.render.scenes import sequence

def color_count(p):
    centers=np.array([[-.6,0],[0.,0],[.6,0]])
    return np.array([np.sum(np.sum((p-c)**2,axis=1)<.25**2) for c in centers],dtype=float)

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];gpu=SequenceGPU();rows=[]
    methods=[('official_mask',None),('original_unmasked',None),('quintic',spec()),('best',best)]
    robust=json.loads((ROOT/'experiments/precision.json').read_text())['provisional_robust_kernel']
    if robust:methods.append(('best_robust',robust))
    for count in [20,100,1000]:
        strokes=sequence('cluster',202612047,count)
        for res,spp in [(256,4),(512,4),(512,16),(1024,16)]:
            side=int(np.sqrt(spp));initial=np.zeros(3);masses={name:np.zeros(3) for name,_ in methods};start=time.perf_counter()
            for k in range(spp):
                ox=(k%side+.5)/side;oy=(k//side+.5)/side;x=-5+(np.arange(res)+ox)/res*10;y=-5+(np.arange(res)+oy)/res*10;X,Y=np.meshgrid(x,y);p=np.c_[X.ravel(),Y.ravel()].astype('f4');initial+=color_count(p)
                for name,s in methods:masses[name]+=color_count(gpu.run(p,strokes,name,s))
            unit=100/(res*res*spp);initial*=unit
            for name,s in methods:
                mass=masses[name]*unit;row=dict(count=count,family='cluster',seed=202612047,res=res,spp=spp,padded_domain=[-5,5,-5,5],method=name,kernel=s,initial_mass=initial.tolist(),mapped_mass=mass.tolist(),relative_error=((mass-initial)/initial).tolist(),analytic_initial_mass=float(np.pi*.25**2),seconds_all_methods=time.perf_counter()-start,meaning='Inverse RDF color sampling of three disjoint circles; convergence evidence, not exact conservation proof')
                rows.append(row)
            print('mass',count,res,spp,[r['relative_error'] for r in rows[-len(methods):]],flush=True);(ROOT/'experiments/color_mass.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
