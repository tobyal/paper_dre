"""Read-only wrappers around original GLSL/scenes, with persistent contexts/buffers."""
import json,time
import numpy as np
from PIL import Image
from mixwell import ROOT as OLD_ROOT
from mixwell.candidates import library_transform
from round2 import ROOT
from round2.solvers.runtime import source
from round2.render.scenes import inherited_scenes,scene_code
from round2.gpu.runner import GPU

def library(method,s=None,alpha=.1,events=2,full=True):
    name='Mixwell.glsl' if full else 'MixwellBrush.glsl'
    original=(OLD_ROOT/'upstream/mixwell-2026/public/code/glsl'/name).read_text()
    if method=='official_mask':return original
    if method in ['body02','body01','original_unmasked']:
        original=library_transform('bodyrk4_'+('0.2' if method=='body02' else '0.1'))(original)
        if method!='original_unmasked':return original
        prefix='vec2 rdSegmentMBrush(vec2 p,float r,vec2 a,vec2 b);\nvec2 rdSegment(vec2 p,float r,vec2 a,vec2 b){if(all(equal(a,b)))return vec2(0);return rdSegmentMBrush(p,r,a,b);}\n'
    else:
        prefix=source(s)+f'\nvec2 rdSegment(vec2 p,float r,vec2 a,vec2 b){{vec4 diag;return reverse_core(p,r,a,b,{alpha},{events},0,diag);}}\n'
    assert original.count('vec2 rdSegment(')==1
    return prefix+original.replace('vec2 rdSegment(','vec2 r2FrozenSegment(')

class SequenceGPU:
    def __init__(self,ctx=None):
        self.gpu=GPU(ctx);self.ctx=self.gpu.ctx;self.cache={};self.bufs=[];self.key=None
    def prepare(self,points,strokes):
        p=np.ascontiguousarray(points,dtype='f4');st=np.zeros((len(strokes),8),'f4')
        for i,s in enumerate(reversed(strokes)):st[i,:]=[*s['a'],*s['b'],s['eps'],0,0,0]
        key=(len(p),len(st))
        if key!=self.key:
            for b in self.bufs:b.release()
            self.bufs=[self.ctx.buffer(p.tobytes()),self.ctx.buffer(st.tobytes()),self.ctx.buffer(reserve=len(p)*8)];self.key=key
        else:self.bufs[0].write(p.tobytes());self.bufs[1].write(st.tobytes())
        for i,b in enumerate(self.bufs):b.bind_to_storage_buffer(i)
        self.n=len(p);self.ns=len(st)
    def dispatch(self,method,s=None,alpha=.1,events=2):
        lib=library(method,s,alpha,events,False)
        if lib not in self.cache:
            self.cache[lib]=self.ctx.compute_shader('''#version 430
'''+lib+'''
layout(local_size_x=128)in;
layout(std430,binding=0)readonly buffer P{vec2 points[];};
layout(std430,binding=1)readonly buffer S{vec4 strokes[];};
layout(std430,binding=2)writeonly buffer O{vec2 mapped[];};
uniform uint count;uniform uint ns;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=count)return;vec2 p=points[i];
for(uint j=0u;j<ns;j++){vec4 ab=strokes[2u*j],r=strokes[2u*j+1u];p+=rdSegment(p,r.x,ab.xy,ab.zw);}mapped[i]=p;}
''')
        sh=self.cache[lib];sh['count']=self.n;sh['ns']=self.ns;sh.run(group_x=(self.n+127)//128);self.ctx.memory_barrier()
    def read(self):return np.frombuffer(self.bufs[2].read(),dtype='f4').reshape(-1,2).copy()
    def run(self,points,strokes,method,s=None,alpha=.1,events=2):
        self.prepare(points,strokes);self.dispatch(method,s,alpha,events);return self.read()

class Renderer:
    def __init__(self,ctx=None):
        self.gpu=GPU(ctx);self.ctx=self.gpu.ctx;self.cache={};self.bufs=[];self.n=0
    def prepare(self,scene,method,s,width,height,spp,alpha=.1,events=2):
        cfg=inherited_scenes()[scene];lib=library(method,s,alpha,events,True)
        color={'paint':'paintChocolate(p)','grid':'vec3(1.-step(.035,min(abs(fract(p.x*5.)-.5),abs(fract(p.y*5.)-.5))))','stripes':'mix(vec3(.08,.16,.26),vec3(.95,.65,.22),step(0.,sin(35.*p.y+2.*sin(12.*p.x))))'}[cfg['color']]
        code='''#version 430
'''+lib+'''
layout(local_size_x=128)in;
layout(std430,binding=0)writeonly buffer O{vec4 colors[];};
layout(std430,binding=1)writeonly buffer F{vec4 fields[];};
uniform uint width;uniform uint height;uniform int spp;uniform vec4 domain;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=width*height)return;uint ix=i%width,iy=i/width;
vec3 rgb=vec3(0);vec4 f=vec4(0);int side=int(ceil(sqrt(float(spp))));
for(int samp=0;samp<spp;samp++){vec2 offset=(vec2(samp%side,samp/side)+.5)/float(side);
vec2 uv=(vec2(ix,iy)+offset)/vec2(width,height);vec2 base=vec2(mix(domain.x,domain.y,uv.x),mix(domain.w,domain.z,uv.y));vec2 p=base;
'''+scene_code(cfg)+'\nrgb+='+color+''';if(samp==0)f=vec4(p,p-base);}
colors[i]=vec4(rgb/float(spp),1);fields[i]=f;}
'''
        t=time.perf_counter()
        if code not in self.cache:self.cache[code]=self.ctx.compute_shader(code)
        self.compile_s=time.perf_counter()-t;self.sh=self.cache[code]
        n=width*height
        if self.n!=n:
            for b in self.bufs:b.release()
            self.bufs=[self.ctx.buffer(reserve=n*16),self.ctx.buffer(reserve=n*16)];self.n=n
        for i,b in enumerate(self.bufs):b.bind_to_storage_buffer(i)
        for k,v in dict(width=width,height=height,spp=spp,domain=tuple(cfg['domain'])).items():self.sh[k]=v
        self.width=width;self.height=height
    def dispatch(self):self.sh.run(group_x=(self.n+127)//128);self.ctx.memory_barrier()
    def read(self):return [np.frombuffer(b.read(),dtype='f4').reshape(self.height,self.width,4).copy() for b in self.bufs]
    def render(self,scene,method,s=None,width=512,height=512,spp=4,save=True):
        t=time.perf_counter();self.prepare(scene,method,s,width,height,spp);prep=time.perf_counter()-t
        start=time.perf_counter()
        with self.ctx.query(time=True) as query:self.dispatch()
        self.ctx.finish();device=query.elapsed/1e6;compute=time.perf_counter()-start
        start=time.perf_counter();rgb,field=self.read();read=time.perf_counter()-start
        start=time.perf_counter();path=ROOT/'outputs/images'/f'{scene}-{method}-{width}x{height}-{spp}spp';path.mkdir(parents=True,exist_ok=True)
        if save:
            col=np.clip(rgb[:,:,:3],0,1);srgb=np.where(col<=.0031308,12.92*col,1.055*col**(1/2.4)-.055)
            Image.fromarray(np.uint8(np.clip(srgb,0,1)*255+.5)).save(path/'image.png');np.savez_compressed(path/'fields.npz',rgb=rgb[:,:,:3],field=field)
        encoding=time.perf_counter()-start
        out=dict(scene=scene,method=method,kernel=s,width=width,height=height,spp=spp,prepare_seconds=prep,compile_seconds=self.compile_s,device_ms=device,compute_wall_seconds=compute,read_seconds=read,encode_disk_seconds=encoding,offline_seconds=prep+compute+read+encoding,finite=bool(np.isfinite(rgb).all() and np.isfinite(field).all()),semantic='Original scenes/colors and infinite RDFs fixed; only finite rdSegment replaced')
        if save:(path/'metrics.json').write_text(json.dumps(out,indent=2))
        return out,rgb,field
