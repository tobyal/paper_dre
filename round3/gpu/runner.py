import time
import numpy as np
import moderngl
from round3.solvers.runtime import source

HEADER='''#version 430
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Inputs {float inputs[];};
layout(std430,binding=1) writeonly buffer Outputs {float outputs[];};
uniform uint count;uniform float alpha;uniform int events;uniform int solver;
'''
MAIN='''
void main(){uint i=gl_GlobalInvocationID.x;if(i>=count)return;uint k=i*8u;vec4 diag;
vec2 d=reverse_core(vec2(inputs[k],inputs[k+1u]),inputs[k+2u],vec2(inputs[k+4u],inputs[k+5u]),vec2(inputs[k+6u],inputs[k+7u]),alpha,events,solver,diag);
k=i*6u;outputs[k]=d.x;outputs[k+1u]=d.y;outputs[k+2u]=diag.x;outputs[k+3u]=diag.y;outputs[k+4u]=diag.z;outputs[k+5u]=diag.w;}
'''

class GPU:
    def __init__(self,ctx=None):
        self.ctx=ctx or moderngl.create_standalone_context(backend='egl',require=430); self.cache={};self.input=None;self.output=None;self.n=0
    def prepare(self,cases,s=None):
        dtype='f8' if s and s.get('io')=='float64' else 'f4'
        a=np.ascontiguousarray(cases,dtype=dtype)
        if a.ndim!=2 or a.shape[1]!=8 or not np.isfinite(a).all() or np.any(a[:,2]<=0): raise ValueError('invalid cases')
        if self.input is None or self.n!=len(a) or self.dtype!=dtype:
            if self.input:self.input.release();self.output.release()
            self.input=self.ctx.buffer(a.tobytes());self.output=self.ctx.buffer(reserve=len(a)*6*a.dtype.itemsize);self.n=len(a);self.dtype=dtype
        else:self.input.write(a.tobytes())
        self.input.bind_to_storage_buffer(0);self.output.bind_to_storage_buffer(1)
    def shader(self,s):
        src=source(s)
        header,main=HEADER,MAIN
        if s.get('io')=='float64':
            header=header.replace('float','double');main=main.replace('vec4','dvec4').replace('vec2','dvec2')
        if src not in self.cache:self.cache[src]=self.ctx.compute_shader(header+src+main)
        return self.cache[src]
    def dispatch(self,s,alpha=.1,events=2,solver=0):
        shader=self.shader(s)
        for k,v in dict(count=self.n,alpha=alpha,events=events,solver=solver).items():
            if k in shader:shader[k].value=v
        shader.run(group_x=(self.n+127)//128);self.ctx.memory_barrier()
    def read(self):return np.frombuffer(self.output.read(),dtype=self.dtype).reshape(-1,6).copy()
    def run(self,cases,s,alpha=.1,events=2,solver=0):
        self.prepare(cases,s);self.dispatch(s,alpha,events,solver);return self.read()
