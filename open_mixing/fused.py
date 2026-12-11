"""Fused sample evaluation built from the frozen official-model pipeline."""
import time
import numpy as np
from open_mixing.pipeline import ADVECT, HEAD, MODES, SHADE, RenderJob, glsl_model


def shader_source():
    # Reuse the frozen culling and color operations. In this implementation
    # coordinates live in a register through the entire composition and shade.
    spatial = ADVECT.split('void main(){',1)[0]
    spatial = '\n'.join(line for line in spatial.splitlines()
                        if not any(key in line for key in ['buffer W','start_group']))
    spatial = 'uniform uint groups, strokes, first;\n'+spatial
    loop = ADVECT.split('for(uint g=start_group;',1)[1].split('p[i]=x;',1)[0]
    loop = 'for(uint g=0u;'+loop.replace('g<end_group','g<groups').replace('visited++;','')
    colors = SHADE.split('vec3 rgb;',1)[1].split('sums[i]+=',1)[0]
    return HEAD+'#define V2 vec2\n#define S1 float\n'+glsl_model('official')+spatial+'''
layout(std430,binding=4) buffer C {vec4 sums[];};
uniform uvec2 shape;
uniform vec4 domain;
uniform vec2 offset;
uniform int clear, kind;
uniform sampler2D input_image;
void main(){
    uint i=first+gl_GlobalInvocationID.x;
    if(i>=shape.x*shape.y)return;
    vec2 uv=(vec2(i%shape.x,i/shape.x)+offset)/vec2(shape);
    vec2 x=vec2(mix(domain.x,domain.y,uv.x),mix(domain.w,domain.z,uv.y));
'''+loop+'''
    vec3 rgb;
'''+colors+'''
    sums[i]=(clear!=0?vec4(0):sums[i])+vec4(rgb,1);
}
'''


class FusedJob(RenderJob):
    def __init__(self,gpu,strokes,kind,shape,domain,mode):
        super().__init__(gpu,strokes,kind,shape,domain,'official',mode)
        if 'fused' not in gpu.programs:
            gpu.programs['fused']=gpu.ctx.compute_shader(shader_source())
        self.shader=gpu.programs['fused']

    def advance(self,target,*,restart=False):
        if restart:
            self.n_spp=0
        if not 0<target<=len(self.offsets) or target<self.n_spp:
            raise ValueError('Invalid sample count')
        t=time.perf_counter()
        self.bind()
        sh=self.shader
        uniforms=dict(groups=self.groups,strokes=len(self.strokes),mode=MODES[self.mode],
                      side=self.size,origin=self.origin,scale=self.scale,
                      shape=self.shape,domain=self.domain,kind=self.color,input_image=0)
        for key,value in uniforms.items():sh[key]=value
        for sample in range(self.n_spp,target):
            sh['offset']=tuple(map(float,self.offsets[sample]))
            sh['clear']=int(sample==0)
            for start in range(0,self.count,262144):
                sh['first']=start
                sh.run(group_x=(min(262144,self.count-start)+127)//128)
            self.ctx.memory_barrier()
        self.ctx.finish()
        device_sync=time.perf_counter()-t
        rgba=np.frombuffer(self.buffers[4].read(),dtype='f4').reshape(self.shape[1],self.shape[0],4)
        if self.ctx.error!='GL_NO_ERROR' or not np.all(rgba[:,:,3]==target):
            raise RuntimeError('Fused render failed sample count check')
        rgb=rgba[:,:,:3]/target
        self.n_spp=target
        return rgb,dict(end_ms=(time.perf_counter()-t)*1000,sync_ms=device_sync*1000,finite=bool(np.isfinite(rgb).all()))
