"""GPU reverse mapping, source sampling and progressive accumulation."""
import time
import numpy as np
from open_mixing import ROOT
from open_mixing.index import make_index
from open_mixing.scenes import offsets, source_image
from round3.configs.methods import method
from round3.render.runner import library
from round3.gpu.runner import GPU

MODES = {'scan':0, 'block':1, 'grid32':2, 'grid64':2}
HEAD = '#version 430\nlayout(local_size_x=128) in;\n'
POINTS = 'layout(std430,binding=1) buffer P { V2 p[]; };\n'
COMMON = '''
uniform uint count, first;
uint id(){return first+gl_GlobalInvocationID.x;}
'''
INIT = '''
layout(std430,binding=4) buffer C {vec4 sums[];};
uniform uvec2 shape;
uniform vec4 domain;
uniform vec2 offset;
uniform int clear;
void main(){
    uint i=id();if(i>=count)return;
    vec2 uv=(vec2(i%shape.x,i/shape.x)+offset)/vec2(shape);
    p[i]=V2(mix(domain.x,domain.y,uv.x),mix(domain.w,domain.z,uv.y));
    if(clear!=0)sums[i]=vec4(0);
}
'''
ADVECT = '''
layout(std430,binding=0) readonly buffer S {vec4 geometry[];};
layout(std430,binding=2) readonly buffer I {uint masks[];};
layout(std430,binding=3) readonly buffer B {vec4 bounds[];};
layout(std430,binding=5) buffer W {uint visits[];};
uniform uint start_group, end_group, groups, strokes;
uniform int mode, side, debug_visits;
uniform ivec2 origin;
uniform float scale;
uint candidates(V2 x,uint group){
    if(mode==0)return ~0u;
    if(mode==1){
        vec4 box=bounds[group];
        return any(lessThan(x,V2(box.xy)))||any(greaterThan(x,V2(box.zw)))?0u:~0u;
    }
    V2 cell=floor(x*S1(scale))-V2(origin);
    if(any(lessThan(cell,V2(0)))||any(greaterThanEqual(cell,V2(side))))return 0u;
    ivec2 c=ivec2(cell);
    return masks[uint(c.y*side+c.x)*groups+group];
}
void main(){
    uint i=id();if(i>=count)return;
    V2 x=p[i];uint visited=0u;
    if(any(isnan(x))||any(isinf(x)))return;
    for(uint g=start_group;g<end_group;g++){
        uint todo=candidates(x,g);
        while(todo!=0u){
            int k=findLSB(todo);uint j=g*32u+uint(k);
            if(j>=strokes)break;
            vec4 ab=geometry[2u*j];float r=geometry[2u*j+1u].x;
            V2 before=x;
            x=applyStroke(x,r,ab.xy,ab.zw);
            visited++;
            if(k==31)break;
            uint remaining=~0u << uint(k+1);
            todo=(mode==2 && any(notEqual(x,before))?candidates(x,g):todo)&remaining;
        }
    }
    p[i]=x;if(debug_visits!=0)visits[i]+=visited;
}
'''
SHADE = '''
layout(std430,binding=4) buffer C {vec4 sums[];};
uniform int kind;
uniform sampler2D input_image;
void main(){
    uint i=id();if(i>=count)return;
    vec2 x=vec2(p[i]);
    vec3 rgb;
    if(any(isnan(x))||any(isinf(x))) {
        rgb=vec3(uintBitsToFloat(0x7fc00000u));
    } else if(kind==0){
        vec2 d=abs(fract(x*3.)-.5);
        rgb=vec3(1.-step(.047,min(d.x,d.y)));
    } else if(kind==1){
        float wave=step(0.,sin(72.*x.y+2.*sin(23.*x.x)));
        rgb=mix(vec3(.09,.17,.29),vec3(.95,.71,.21),wave);
    } else {
        rgb=textureLod(input_image,x*.5+.5,0.).rgb;
    }
    sums[i]+=vec4(rgb,1.);
}
'''


def glsl_model(model):
    if model=='dipole':
        return (ROOT/'dipole.glsl').read_text()
    if model=='official':
        text = library('official_mask',None,.1,2,False)
    else:
        wide = model=='world64'
        text = library(model,method(model),.05 if wide else .1,3,False)
    return text+'''\nV2 applyStroke(V2 x,float r,vec2 a,vec2 b){
       if(all(equal(a,b)))return x;
       return x+rdSegment(x,S1(r),V2(a),V2(b));
    }\n'''


class Pipeline:
    def __init__(self):
        self.ctx = GPU().ctx
        self.programs = {}
        rgb = source_image()
        self.image = self.ctx.texture(rgb.shape[:2],3,rgb.tobytes(),dtype='f4')
        self.image.filter = (9729,9729)  # GL_LINEAR

    def program(self, stage, model):
        key = stage,model
        if key not in self.programs:
            wide = model=='world64'
            macros = '#define V2 dvec2\n#define S1 double\n' if wide else '#define V2 vec2\n#define S1 float\n'
            src = {'init':INIT,'shade':SHADE,'advect':ADVECT}[stage]
            lib = glsl_model(model) if stage=='advect' else ''
            self.programs[key] = self.ctx.compute_shader(HEAD+macros+lib+POINTS+COMMON+src)
        return self.programs[key]


class RenderJob:
    def __init__(self, gpu, strokes, color, shape, domain, model, mode):
        self.gpu = gpu
        self.ctx = gpu.ctx
        self.model = model
        self.dtype = 'f8' if model=='world64' else 'f4'
        self.color = color
        self.shape = tuple(shape)
        self.domain = tuple(domain)
        self.mode = mode
        self.strokes = np.ascontiguousarray(strokes[::-1],dtype='f4')
        if len(self.strokes)==0 or not np.isfinite(self.strokes).all() or np.any(self.strokes[:,4]<=0):
            raise ValueError('Expected a finite nonempty path and positive radii')
        self.count = int(np.prod(shape))
        self.groups = (len(strokes)+31)//32
        self.offsets = offsets(256)
        self.n_spp = 0
        self.index_seconds = 0.
        with_index = mode.startswith('grid')
        if mode=='scan':
            masks = np.zeros(1,'u4')
            bounds = np.zeros(4,'f4')
            origin, scale = (0,0),1.
        else:
            t = time.perf_counter()
            masks,bounds,origin,scale = make_index(self.strokes,64 if mode=='grid64' else 32)
            if not with_index:
                masks = np.zeros(1,'u4')
            self.index_seconds = time.perf_counter()-t
        self.index_bytes = (masks.nbytes if with_index else 0)+(bounds.nbytes if mode=='block' else 0)
        self.size = masks.shape[0] if with_index else 1
        self.origin,self.scale = tuple(map(int,origin)),scale
        point_bytes = self.count*2*np.dtype(self.dtype).itemsize
        self.buffers = [self.ctx.buffer(self.strokes.tobytes()), self.ctx.buffer(reserve=point_bytes),
                        self.ctx.buffer(masks.tobytes()), self.ctx.buffer(bounds.tobytes()),
                        self.ctx.buffer(reserve=self.count*16), self.ctx.buffer(reserve=self.count*4)]
        self.device_buffer_bytes = sum(b.size for b in self.buffers)+int(np.prod(gpu.image.size))*12
        self.programs = {s:gpu.program(s,model) for s in ['init','advect','shade']}

    def bind(self):
        for i, buf in enumerate(self.buffers):
            buf.bind_to_storage_buffer(i)
        self.gpu.image.use(0)

    def dispatch(self, stage, n, **uniforms):
        shader = self.programs[stage]
        shader['count'] = n
        for key,value in uniforms.items():
            shader[key] = value
        for start in range(0,n,65536):
            shader['first'] = start
            shader.run(group_x=(min(n-start,65536)+127)//128)
        self.ctx.memory_barrier()

    def advect(self, n, debug=0):
        # Bound dispatch durations for the slow double-precision integrator.
        batch = 1 if self.model=='world64' else 4
        for group in range(0,self.groups,batch):
            self.dispatch('advect',n,start_group=group,end_group=min(self.groups,group+batch),
                          groups=self.groups,strokes=len(self.strokes),mode=MODES[self.mode],
                          side=self.size,origin=self.origin,scale=self.scale,debug_visits=debug)

    def map(self, points):
        points = np.ascontiguousarray(points,dtype=self.dtype)
        # Exterior identity is valid for every supported localized method.
        sentinel = np.full((1,2),max(1.,abs(self.strokes).max())*128,dtype=self.dtype)
        points = np.concatenate((points,sentinel))
        if len(points)>self.count:
            raise ValueError('Point batch exceeds render buffer capacity')
        self.bind()
        self.buffers[1].write(points.tobytes())
        self.buffers[5].write(np.zeros(len(points),'u4').tobytes())
        self.advect(len(points),debug=1)
        self.ctx.finish()
        out = np.frombuffer(self.buffers[1].read(size=points.nbytes),dtype=self.dtype).copy().reshape(-1,2)
        visits = np.frombuffer(self.buffers[5].read(size=len(points)*4),dtype='u4').copy()
        if self.ctx.error!='GL_NO_ERROR' or not np.array_equal(out[-1],sentinel[0]):
            raise RuntimeError('Map dispatch failed the exterior identity check')
        return out[:-1], visits[:-1]

    def advance(self, target, *, restart=False):
        if restart:
            self.n_spp = 0
        if not self.n_spp <= target <= len(self.offsets) or target<=0:
            raise ValueError('Sample targets must increase up to 256 for each job')
        t = time.perf_counter()
        self.bind()
        for sample in range(self.n_spp,target):
            self.dispatch('init',self.count,shape=self.shape,domain=self.domain,
                          offset=tuple(map(float,self.offsets[sample])),clear=int(sample==0))
            self.advect(self.count)
            self.dispatch('shade',self.count,kind=self.color,input_image=0)
        self.ctx.finish()
        compute = time.perf_counter()-t
        rgba = np.frombuffer(self.buffers[4].read(),dtype='f4').reshape(self.shape[1],self.shape[0],4)
        points = np.frombuffer(self.buffers[1].read(),dtype=self.dtype).reshape(-1,2)
        bad = int(np.count_nonzero(~np.isfinite(points).all(axis=1)))
        if self.ctx.error!='GL_NO_ERROR' or not np.all(rgba[:,:,3]==target):
            raise RuntimeError('Render dispatch failed the sample count check')
        self.n_spp = target
        rgb = rgba[:,:,:3]/target
        return rgb, dict(end_ms=(time.perf_counter()-t)*1000, sync_ms=compute*1000,
                         finite=bool(np.isfinite(rgb).all() and not bad), last_sample_invalid=bad)

    def close(self):
        for b in self.buffers:
            b.release()
