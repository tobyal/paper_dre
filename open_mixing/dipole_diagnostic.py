"""Check whether GLSL float32 changes the substep schedule near integer L/r."""
import json
import math
import numpy as np
from open_mixing import ROOT
from open_mixing.pipeline import HEAD, Pipeline


def main():
    g=Pipeline()
    sh=g.ctx.compute_shader(HEAD+'''
layout(std430,binding=0) buffer O { float outData[]; };
uniform vec4 ab;
uniform float r;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
    float len=length(ab.xy-ab.zw);
    outData[0]=len/(0.5*r);outData[1]=ceil(outData[0]);
}''')
    result=[]
    for j,(length,radius,angle) in enumerate(zip([.20,1.4,8.,26.],[.036,.024,.044,.021],[-1.03,.59,1.18,-.78])):
        radius=np.float32(radius)
        b=np.array([.062,-.052])
        a=b+radius*length*np.array([np.cos(angle),np.sin(angle)])
        st=np.array([*a,*b,radius,0,0,0],'f4')
        out=g.ctx.buffer(reserve=8)
        out.bind_to_storage_buffer(0)
        sh['ab']=tuple(map(float,st[:4]))
        sh['r']=float(radius)
        sh.run(group_x=1)
        g.ctx.memory_barrier()
        g.ctx.finish()
        ratio,n=np.frombuffer(out.read(),'f4')
        d_ratio=2*np.linalg.norm(st[:2].astype(float)-st[2:4])/radius
        result.append(dict(length_r=length,gpu_ratio=float(ratio),gpu_steps=int(n),independent_ratio=float(d_ratio),independent_steps=math.ceil(d_ratio)))
        out.release()
    (ROOT/'experiments/dipole_schedule.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
