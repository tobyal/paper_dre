import json
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.reference.ode import flow,field
from round2.solvers.runtime import CPU
from round2.gpu.runner import GPU
from round2.bench.metrics import distribution

def main():
    rows=[]
    for eps in [1e-12,1e-10,1e-3,1.,1e3]:
        g=1e-20/eps**2;q=np.array([[.03,.04],[.3,.4],[3.,4.],[.3,1e-8],[1e-8,1e-10],[1e4,.1]])
        c=np.zeros((len(q),8));c[:,:2]=q*eps;c[:,2]=eps;c[:,4]=20*eps
        ideal=np.array([flow(a,20,spec('ideal'))['d'] for a in q]);guard=np.array([flow(a,20,spec('ideal'),g)['d'] for a in q])
        for dtype in ['float32','float64']:
            for family in ['ideal','guarded']:
                out=CPU(spec(family),dtype,g).run(c,.1,-1)[:,:2]/eps;ref=ideal if family=='ideal' else guard
                rows.append(dict(eps=eps,g=g,dtype=dtype,family=family,solver_error=distribution(np.linalg.norm(out-ref,axis=1)),ideal_difference=distribution(np.linalg.norm(out-ideal,axis=1)),output=out.tolist(),reference=ref.tolist()))
    # Input quantization is independent of the velocity kernel.
    input_loss=[]
    for eps in [1e-12,1e-6,1.,1e3]:
        q=np.array([.1,.01]);p=np.array([100.,100.])+eps*q
        recovered=(p.astype('f4').astype(float)-np.array([100.,100.]))/eps
        input_loss.append(dict(eps=eps,intended=q.tolist(),recovered=recovered.tolist(),error=float(np.linalg.norm(recovered-q))))
    gpu=GPU();sh=gpu.ctx.compute_shader('''#version 430
layout(local_size_x=1)in;layout(std430,binding=0)buffer B{uint bits[];};
void main(){float x=uintBitsToFloat(bits[0]);bits[1]=floatBitsToUint(x*1.5);bits[2]=floatBitsToUint(x+x);}
''');b=gpu.ctx.buffer(np.array([1,0,0],dtype='u4').tobytes());b.bind_to_storage_buffer(0);sh.run();gpu.ctx.finish();bits=np.frombuffer(b.read(),dtype='u4').tolist()
    out=dict(rows=rows,input_quantization=input_loss,ftz_probe=dict(input_bits=bits[0],times_1_5_bits=bits[1],times_2_bits=bits[2],meaning='Smallest positive float32 subnormal; zero result indicates flushing for this operation/compiler, not a universal hardware claim.'))
    (ROOT/'experiments/guard.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['ftz_probe']),flush=True)

if __name__=='__main__':main()
