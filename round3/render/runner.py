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
    def __init__(self,ctx=None,stroke_batch=32):
        self.ctx=(GPU(ctx)).ctx;self.cache={};self.bufs=[];self.key=None;self.stroke_batch=stroke_batch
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
        dtype='f8' if s and s.get('io')=='float64' else 'f4';p=np.asarray(points,dtype=dtype)
        if not strokes:return p.copy()
        # An exterior identity sentinel detects unwritten/zeroed output even
        # when the driver reports GL_NO_ERROR after an overlong dispatch.
        scale=max(1.,max(abs(x) for st in strokes for x in [*st['a'],*st['b'],st['eps']]))
        sentinel=np.array([[2**20*scale,-2**20*scale]],dtype=dtype);p=np.vstack([p,sentinel])
        # Chunk from the end because inverse RDF composition visits strokes
        # in reverse order. Host storage has exactly the declared state dtype.
        for end in range(len(strokes),0,-self.stroke_batch):
            valid=np.isfinite(p).all(axis=1)
            self.prepare(p[valid],strokes[max(0,end-self.stroke_batch):end],s);self.dispatch(label,s,alpha,events);self.ctx.finish();result=self.read()
            if self.ctx.error!='GL_NO_ERROR' or not np.array_equal(result[-1:],sentinel):raise RuntimeError('Sequence GPU execution failed: GL or exterior-sentinel check')
            # A numerical failure is terminal for that independent sample. Keep
            # its NaNs in the returned array and do not feed them through later
            # GPU loops. Callers must count both forward and reverse failures.
            p[valid]=result
        return p[:-1].copy()

class Renderer:
    def __init__(self,ctx=None):
        self.ctx=GPU(ctx).ctx;self.cache={};self.bufs=[];self.n=0;self.stroke_buffers={}
    def prepare(self,scene,label,s,width,height,spp,alpha=.1,events=3):
        cfg=inherited_scenes()[scene];self.candidate_applied='strokes' in cfg
        # Compound control patterns call finite rdSegment internally as well as
        # infinite RDFs. Keep the entire inherited control library unchanged.
        lib=library(label,s,alpha,events,True) if self.candidate_applied else inherited_library('official_mask',None,.1,2,True)
        wide=bool(self.candidate_applied and s and s.get('io')=='float64');self.world_wide=wide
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
layout(std430,binding=0)buffer O{vec4 colors[];};
layout(std430,binding=1)writeonly buffer F{vec4 fields[];};
layout(std430,binding=2)readonly buffer S{vec4 strokeData[];};
uniform uint nstrokes;
uniform uint width;uniform uint height;uniform int spp;uniform vec4 domain;uniform uint first_pixel;uniform int sample_index;
void main(){uint i=first_pixel+gl_GlobalInvocationID.x;if(i>=width*height)return;uint ix=i%width,iy=i/width;
vec3 rgb=sample_index==0?vec3(0):colors[i].rgb;vec4 f=vec4(0);int side=int(ceil(sqrt(float(spp))));
int samp=sample_index;{vec2 offset=(vec2(samp%side,samp/side)+.5)/float(side);
vec2 uv=(vec2(ix,iy)+offset)/vec2(width,height);vec2 base=vec2(mix(domain.x,domain.y,uv.x),mix(domain.w,domain.z,uv.y));
'''+('dvec2 p=dvec2(base);' if wide else 'vec2 p=base;')+operation+'\nvec2 colorp=vec2(p);rgb+='+color+''';if(samp==0)f=vec4(vec2(p),vec2(p)-base);}
colors[i]=vec4(sample_index==spp-1?rgb/float(spp):rgb,1);if(sample_index==0)fields[i]=f;}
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
        self.width=width;self.height=height;self.spp=spp;self.stroke_count=max(1,len(cfg.get('strokes',[])))
    def dispatch(self,measure=False):
        # Bound each dispatch by one supersample and a finite pixel tile. The
        # accumulated float color is divided only after the final sample,
        # preserving the original ordered sum and final normalization.
        tile=max(128,(1048576//self.stroke_count//128)*128);queries=[]
        for sample in range(self.spp):
            self.sh['sample_index']=sample
            for first in range(0,self.n,tile):
                self.sh['first_pixel']=first
                if measure:
                    with self.ctx.query(time=True) as q:self.sh.run(group_x=(min(tile,self.n-first)+127)//128);self.ctx.memory_barrier()
                    self.ctx.finish();queries.append(q.elapsed)
                else:self.sh.run(group_x=(min(tile,self.n-first)+127)//128);self.ctx.memory_barrier()
        return queries if measure else None
    def read(self):
        arrays=[np.frombuffer(b.read(),dtype='f4').reshape(self.height,self.width,4).copy() for b in self.bufs]
        if self.ctx.error!='GL_NO_ERROR' or not all(np.isfinite(a).all() for a in arrays) or not np.any(arrays[1][:,:,:2]!=0):raise RuntimeError('Render GPU execution failed: GL, finite-output or nonzero-field check')
        return arrays
    def render(self,scene,label,s=None,width=512,height=512,spp=4,alpha=.1,events=3,save=True):
        t=time.perf_counter();self.prepare(scene,label,s,width,height,spp,alpha,events);prep=time.perf_counter()-t;t=time.perf_counter()
        queries=self.dispatch(measure=True)
        self.ctx.finish();valid_timer=all(0<q<4294967295 for q in queries);device=sum(queries)/1e6 if valid_timer else None;compute=time.perf_counter()-t;t=time.perf_counter();rgb,field=self.read();read_s=time.perf_counter()-t;t=time.perf_counter()
        path=ROOT/'outputs/images'/f'{scene}-{label}-{width}x{height}-{spp}spp'
        if save:
            path.mkdir(parents=True,exist_ok=True);col=np.clip(rgb[:,:,:3],0,1);srgb=np.where(col<=.0031308,12.92*col,1.055*col**(1/2.4)-.055)
            Image.fromarray(np.uint8(srgb*255+.5)).save(path/'image.png');np.savez_compressed(path/'fields.npz',rgb=rgb[:,:,:3],field=field)
        m=dict(driver_version=4,candidate_applied=self.candidate_applied,scene=scene,method=label,kernel=s,alpha=alpha,events=events,width=width,height=height,spp=spp,prepare_seconds=prep,compile_seconds=self.compile_s,device_ms=device,device_query_valid=valid_timer,device_query_ns=queries,device_timer_protocol='Sum of per-dispatch queries, each strictly between zero and observed 32-bit saturation sentinel; synchronization cost in compute_wall_seconds',compute_wall_seconds=compute,read_seconds=read_s,encode_seconds=time.perf_counter()-t,offline_seconds=prep+compute+read_s+time.perf_counter()-t,finite=bool(np.isfinite(rgb).all() and np.isfinite(field).all()),precision='double world state until final float color evaluation' if self.world_wide else 'float world state; compound controls use full inherited official library',input_sampling='same float32 subpixel positions and original colors/scenes')
        if save:(path/'metrics.json').write_text(json.dumps(m,indent=2))
        return m,rgb,field
