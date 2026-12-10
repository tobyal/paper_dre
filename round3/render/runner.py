"""Original colors/scenes with explicit float32 or float64 world state."""
import json,time
import numpy as np
from PIL import Image
from mixwell import ROOT as OLD_ROOT
from round2.render.runner import library as inherited_library
from round2.render.scenes import inherited_scenes,scene_code
from round3 import ROOT
from round3.gpu.runner import GPU
from round3.solvers.runtime import source

def library(label,s=None,alpha=.1,events=3,full=True):
    if s is None:return inherited_library(label,None,alpha,2,full)
    if s.get('_round2'):return inherited_library('quintic',s,alpha,events,full)
    original=(OLD_ROOT/'upstream/mixwell-2026/public/code/glsl'/('Mixwell.glsl' if full else 'MixwellBrush.glsl')).read_text()
    if s.get('io')=='float64':
        wrapper=f'\ndvec2 rdSegment(dvec2 p,double r,dvec2 a,dvec2 b){{dvec4 diag;return reverse_core(p,r,a,b,{alpha}LF,{events},0,diag);}}\n'
        # Keep float overload for original internal library functions. Our scene
        # state is dvec2 and selects only this new double overload for finite strokes.
        return source(s)+original+wrapper
    wrapper=f'\nvec2 rdSegment(vec2 p,float r,vec2 a,vec2 b){{vec4 diag;return reverse_core(p,r,a,b,{alpha},{events},0,diag);}}\n'
    return source(s)+wrapper+original.replace('vec2 rdSegment(','vec2 r3InheritedSegment(')

class SequenceGPU:
    def __init__(self,ctx=None):
        self.ctx=(GPU(ctx)).ctx;self.cache={};self.bufs=[];self.key=None
    def prepare(self,points,strokes,s=None):
        self.dtype='f8' if s and s.get('io')=='float64' else 'f4';p=np.ascontiguousarray(points,dtype=self.dtype)
        # Quantize the stroke geometry identically for every arithmetic mode.
        st=np.zeros((len(strokes),8),'f4')
        for i,v in enumerate(reversed(strokes)):st[i]=[*v['a'],*v['b'],v['eps'],0,0,0]
        st=st.astype(self.dtype);key=(len(p),len(st),self.dtype)
        if key!=self.key:
            for b in self.bufs:b.release()
            self.bufs=[self.ctx.buffer(p.tobytes()),self.ctx.buffer(st.tobytes()),self.ctx.buffer(reserve=p.nbytes)];self.key=key
        else:self.bufs[0].write(p.tobytes());self.bufs[1].write(st.tobytes())
        for i,b in enumerate(self.bufs):b.bind_to_storage_buffer(i)
        self.n=len(p);self.ns=len(st)
    def dispatch(self,label,s=None,alpha=.1,events=3):
        lib=library(label,s,alpha,events,False);v2='dvec2' if self.dtype=='f8' else 'vec2';v4='dvec4' if self.dtype=='f8' else 'vec4'
        code='#version 430\n'+lib+f'''
layout(local_size_x=128)in;
layout(std430,binding=0)readonly buffer P{{{v2} points[];}};
layout(std430,binding=1)readonly buffer S{{{v4} strokes[];}};
layout(std430,binding=2)writeonly buffer O{{{v2} mapped[];}};
uniform uint count;uniform uint ns;
void main(){{uint i=gl_GlobalInvocationID.x;if(i>=count)return;{v2} p=points[i];
for(uint j=0u;j<ns;j++){{{v4} ab=strokes[2u*j],r=strokes[2u*j+1u];p+=rdSegment(p,r.x,ab.xy,ab.zw);}}mapped[i]=p;}}
'''
        if code not in self.cache:self.cache[code]=self.ctx.compute_shader(code)
        sh=self.cache[code];sh['count']=self.n;sh['ns']=self.ns;sh.run(group_x=(self.n+127)//128);self.ctx.memory_barrier()
    def read(self):return np.frombuffer(self.bufs[2].read(),dtype=self.dtype).reshape(-1,2).copy()
    def run(self,points,strokes,label,s=None,alpha=.1,events=3):
        self.prepare(points,strokes,s);self.dispatch(label,s,alpha,events);return self.read()

class Renderer:
    def __init__(self,ctx=None):
        self.ctx=GPU(ctx).ctx;self.cache={};self.bufs=[];self.n=0;self.stroke_buffers={}
    def prepare(self,scene,label,s,width,height,spp,alpha=.1,events=3):
        cfg=inherited_scenes()[scene];lib=library(label,s,alpha,events,True);wide=bool(s and s.get('io')=='float64' and 'rdSegment(' in scene_code(cfg));self.world_wide=wide
        color={'paint':'paintChocolate(colorp)','grid':'vec3(1.-step(.035,min(abs(fract(colorp.x*5.)-.5),abs(fract(colorp.y*5.)-.5))))','stripes':'mix(vec3(.08,.16,.26),vec3(.95,.65,.22),step(0.,sin(35.*colorp.y+2.*sin(12.*colorp.x))))'}[cfg['color']]
        if 'strokes' in cfg:
            operation='for(uint j=0u;j<nstrokes;j++){vec4 ab=strokeData[2u*j],er=strokeData[2u*j+1u];p+=rdSegment(p,er.x,ab.xy,ab.zw);}'
            if scene not in self.stroke_buffers:
                data=np.zeros((len(cfg['strokes']),8),'f4')
                for i,v in enumerate(reversed(cfg['strokes'])):data[i]=[float(f'{x:.10f}') for x in [*v['a'],*v['b'],v['eps'],0,0,0]]
                self.stroke_buffers[scene]=self.ctx.buffer(data.tobytes())
            self.stroke_buffers[scene].bind_to_storage_buffer(2)
        else:operation=scene_code(cfg)
        code='#version 430\n'+lib+'''
layout(local_size_x=128)in;
layout(std430,binding=0)writeonly buffer O{vec4 colors[];};
layout(std430,binding=1)writeonly buffer F{vec4 fields[];};
layout(std430,binding=2)readonly buffer S{vec4 strokeData[];};
uniform uint nstrokes;
uniform uint width;uniform uint height;uniform int spp;uniform vec4 domain;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=width*height)return;uint ix=i%width,iy=i/width;
vec3 rgb=vec3(0);vec4 f=vec4(0);int side=int(ceil(sqrt(float(spp))));
for(int samp=0;samp<spp;samp++){vec2 offset=(vec2(samp%side,samp/side)+.5)/float(side);
vec2 uv=(vec2(ix,iy)+offset)/vec2(width,height);vec2 base=vec2(mix(domain.x,domain.y,uv.x),mix(domain.w,domain.z,uv.y));
'''+('dvec2 p=dvec2(base);' if wide else 'vec2 p=base;')+operation+'\nvec2 colorp=vec2(p);rgb+='+color+''';if(samp==0)f=vec4(vec2(p),vec2(p)-base);}
colors[i]=vec4(rgb/float(spp),1);fields[i]=f;}
'''
        t=time.perf_counter()
        if code not in self.cache:self.cache[code]=self.ctx.compute_shader(code)
        self.compile_s=time.perf_counter()-t;self.sh=self.cache[code];n=width*height
        if n!=self.n:
            for b in self.bufs:b.release()
            self.bufs=[self.ctx.buffer(reserve=n*16),self.ctx.buffer(reserve=n*16)];self.n=n
        for i,b in enumerate(self.bufs):b.bind_to_storage_buffer(i)
        for k,v in dict(width=width,height=height,spp=spp,domain=tuple(cfg['domain'])).items():self.sh[k]=v
        if 'nstrokes' in self.sh:self.sh['nstrokes']=len(cfg.get('strokes',[]))
        self.width=width;self.height=height
    def dispatch(self):self.sh.run(group_x=(self.n+127)//128);self.ctx.memory_barrier()
    def read(self):return [np.frombuffer(b.read(),dtype='f4').reshape(self.height,self.width,4).copy() for b in self.bufs]
    def render(self,scene,label,s=None,width=512,height=512,spp=4,alpha=.1,events=3,save=True):
        t=time.perf_counter();self.prepare(scene,label,s,width,height,spp,alpha,events);prep=time.perf_counter()-t;t=time.perf_counter()
        with self.ctx.query(time=True) as query:self.dispatch()
        self.ctx.finish();device=query.elapsed/1e6;compute=time.perf_counter()-t;t=time.perf_counter();rgb,field=self.read();read_s=time.perf_counter()-t;t=time.perf_counter()
        path=ROOT/'outputs/images'/f'{scene}-{label}-{width}x{height}-{spp}spp'
        if save:
            path.mkdir(parents=True,exist_ok=True);col=np.clip(rgb[:,:,:3],0,1);srgb=np.where(col<=.0031308,12.92*col,1.055*col**(1/2.4)-.055)
            Image.fromarray(np.uint8(srgb*255+.5)).save(path/'image.png');np.savez_compressed(path/'fields.npz',rgb=rgb[:,:,:3],field=field)
        m=dict(scene=scene,method=label,kernel=s,alpha=alpha,events=events,width=width,height=height,spp=spp,prepare_seconds=prep,compile_seconds=self.compile_s,device_ms=device,compute_wall_seconds=compute,read_seconds=read_s,encode_seconds=time.perf_counter()-t,offline_seconds=prep+compute+read_s+time.perf_counter()-t,finite=bool(np.isfinite(rgb).all() and np.isfinite(field).all()),precision='double world state until final float color evaluation' if self.world_wide else 'float world state (infinite-only scenes keep inherited arithmetic)',input_sampling='same float32 subpixel positions and original colors/scenes')
        if save:(path/'metrics.json').write_text(json.dumps(m,indent=2))
        return m,rgb,field
