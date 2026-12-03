import time
import numpy as np
import moderngl
from mixwell import ROOT
from mixwell.baseline.cpu import validate

class GPU:
    def __init__(self,full=False,library_transform=None):
        self.ctx=moderngl.create_standalone_context(backend="egl",require=430)
        if any(s in self.ctx.info["GL_RENDERER"].lower() for s in ["llvmpipe","softpipe"]):
            raise RuntimeError("BLOCKED_GPU: software renderer")
        name="Mixwell.glsl" if full else "MixwellBrush.glsl"
        self.library=(ROOT/"upstream/mixwell-2026/public/code/glsl"/name).read_text()
        if library_transform is not None:self.library=library_transform(self.library)
        self.full=full;self.cache={}
    def shader(self,operation="drift",raw=False):
        key=(operation,raw)
        if key in self.cache:return self.cache[key]
        expressions={"drift":"c.w != 0. ? rdSegment(c.xy,c.z,s.xy,s.zw) : rdSegmentMBrush(c.xy,c.z,s.xy,s.zw)",
                     "newton":"rdSegmentM(c.xy,c.z,s.xy,s.zw)",
                     "kernel":"vec2(0.)","line":"vec2(rdLine1DS(c.y,c.z),0.)",
                     "nonpareil":"rdNonpareil(c.xy,c.z,vec2(1,0),s.x,int(s.y))",
                     "gelgit":"rdGelGit(c.xy,c.z,vec2(1,0),s.x,int(s.y))",
                     "triwave":"rdTriWave(c.xy,c.z,vec2(1,0),s.x,s.y,false,false)"}
        body="vec2 d="+expressions[operation]+";outData[i]=vec4(d,0,0);"
        if operation=="newton":body="vec2 d="+expressions[operation]+";if(c.w!=0.)d*=1.-smoothstep(5.*c.z,10.*c.z,sdSegment(c.xy,s.xy,s.zw));outData[i]=vec4(d,0,0);"
        if operation=="kernel":body="mat2 k=getMixwellBrushMatrix(c.xy,c.z);outData[i]=vec4(k[0],k[1]);"
        if operation in ("drift","newton") and not raw:
            body="if(length(s.xy-s.zw)<=1e-20){outData[i]=vec4(0);return;}"+body
        source="#version 430\n"+self.library+"\n"+"""
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Inputs { vec4 inData[]; };
layout(std430,binding=1) writeonly buffer Outputs { vec4 outData[]; };
uniform uint n;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=n)return;vec4 c=inData[2*i],s=inData[2*i+1];
"""+body+"}\n"
        self.cache[key]=self.ctx.compute_shader(source)
        return self.cache[key]
    def run(self,cases,operation="drift",timing=False,raw=False,warmup=5,repeats=15):
        c=np.ascontiguousarray(cases,dtype=np.float32);validate(c)
        sh=self.shader(operation,raw);a=self.ctx.buffer(c.tobytes());b=self.ctx.buffer(reserve=len(c)*16)
        a.bind_to_storage_buffer(0);b.bind_to_storage_buffer(1);sh["n"]=len(c)
        groups=(len(c)+127)//128
        def dispatch():sh.run(group_x=groups);self.ctx.memory_barrier()
        times=[]
        if timing:
            for _ in range(warmup):dispatch()
            self.ctx.finish()
            for _ in range(repeats):
                with self.ctx.query(time=True) as q:dispatch()
                self.ctx.finish();times.append(q.elapsed/1e6)
        else:dispatch();self.ctx.finish()
        out=np.frombuffer(b.read(),dtype=np.float32).reshape(-1,4).copy();a.release();b.release()
        return out if operation=="kernel" else out[:,:2],times
