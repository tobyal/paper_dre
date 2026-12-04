"""Actual GPU guard ablation, uniform-eps batches, same stable RK4 formula."""
import json
import numpy as np
from mixwell.gpu.runner import GPU as OldGPU
from mixwell.candidates import library_transform
from round2 import ROOT
from round2.gpu.runner import GPU,HEADER,MAIN
from round2.solvers.runtime import source
from round2.kernels.spec import spec
from round2.reference.ode import flow
from round2.bench.metrics import distribution

class GuardGPU(GPU):
    def shader(self,s):
        src=source(s,s.get('guard_g',1e-20))
        if src not in self.cache:self.cache[src]=self.ctx.compute_shader(HEADER+src+MAIN)
        return self.cache[src]

def main():
    gpu=GuardGPU();rows=[];q=np.array([[0,0],[.03,.04],[.3,.4],[3,4],[.3,1e-8],[1e-8,1e-10],[1e4,.1],[.2,-.03]])
    for eps in [1e-12,1e-10,1e-3,1,1e3]:
        g=1e-20/eps**2;c=np.zeros((len(q),8),'f4');c[:,:2]=q*eps;c[:,2]=eps;c[:,4]=20*eps
        from round2.bench.cases import body
        qq,ll,e,n=body(c)
        refs={}
        for label,guard in [('ideal',0),('guarded',g)]:
            d=np.array([flow(a,b,spec('ideal'),g=guard)['d'] for a,b in zip(qq,ll)]);refs[label]=c[:,2,None]*(d[:,0,None]*e+d[:,1,None]*n)
        for name in ['A0_world_midpoint_guard','A1_bodyrk4_02_guard','A1_bodyrk4_01_guard','stable_RK4_guard','stable_RK4_ideal']:
            if name.startswith('A'):
                obj=OldGPU.__new__(OldGPU);obj.ctx=gpu.ctx;obj.full=False;obj.cache={}
                from mixwell import ROOT as oldroot
                obj.library=(oldroot/'upstream/mixwell-2026/public/code/glsl/MixwellBrush.glsl').read_text()
                if name.startswith('A1'):obj.library=library_transform('bodyrk4_'+('0.2' if '02' in name else '0.1'))(obj.library)
                out,_=obj.run(c);model='guarded'
            else:
                model='ideal' if name.endswith('ideal') else 'guarded';s=spec(model)
                if model=='guarded':s['guard_g']=g
                out=gpu.run(c,s,.1,-1)[:,:2]
            rows.append(dict(eps=eps,g=g,method=name,reference_model=model,same_model_error=distribution(np.linalg.norm(out-refs[model],axis=1)/eps),difference_from_ideal=distribution(np.linalg.norm(out-refs['ideal'],axis=1)/eps),output=out.tolist(),guarded_reference=refs['guarded'].tolist(),ideal_reference=refs['ideal'].tolist()))
    (ROOT/'experiments/guard_gpu.json').write_text(json.dumps(rows,indent=2));print('GPU guard ablation complete',flush=True)

if __name__=='__main__':main()
