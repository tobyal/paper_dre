"""A commensurate Nonpareil+Gel-Git experiment with the official GLSL."""
import json
import time
import numpy as np
from PIL import Image
from open_mixing import ROOT
from open_mixing.pipeline import HEAD, Pipeline
from open_mixing.scenes import offsets
from open_mixing.quality import image_error
from round3.render.runner import library

# Equal dyadic gaps, parallel strokes, and a width/height with a dyadic pixel
# step give an exact shared 256-row period in the chosen world coordinates.
DRIFT = '''
layout(std430,binding=0) buffer D {float drift[];};
uniform uint n;
uniform float oy;
void main(){
    uint y=gl_GlobalInvocationID.x;if(y>=n)return;
    vec2 p=vec2(0,(float(y)+oy)/256.-1.);
    vec2 d=rdGelGit(p,.021,vec2(1,0),.125,4);
    d+=rdNonpareil(p+d,.018,vec2(1,0),.125,4);
    drift[y]=d.x;
}
'''
SHADING = '''
layout(std430,binding=0) buffer D {float drift[];};
layout(std430,binding=1) buffer RGB {vec4 rgb[];};
uniform uvec2 shape;
uniform vec2 offset;
uniform uint period_rows;
uniform int clear;
void main(){
    uint i=gl_GlobalInvocationID.x;if(i>=shape.x*shape.y)return;
    uint y=i/shape.x;
    vec2 p=(vec2(i%shape.x,y)+offset)/256.-1.;
    // 1.0 world units is a common period: 4 passes * 2 * gap.
    p.x+=drift[y%period_rows];
    float wave=step(0.,sin(61.*p.x+2.*sin(23.*p.y)));
    vec3 c=mix(vec3(.09,.17,.29),vec3(.95,.71,.21),wave);
    rgb[i]=(clear!=0?vec4(0):rgb[i])+vec4(c,1);
}
'''


def main():
    g=Pipeline()
    ctx=g.ctx
    drift=ctx.compute_shader(HEAD+library('official_mask',None,.1,2,True)+DRIFT)
    shade=ctx.compute_shader(HEAD+SHADING)
    variant=('all_rows','canonical_strip')
    rng=np.random.default_rng(202612116)
    rows=[]
    out=ROOT/'outputs/periodic'
    out.mkdir(parents=True,exist_ok=True)
    period=256
    for w,h,spp in [(512,512,4),(1536,1024,16)]:
        # A fair full-frame official control evaluates the combined RDF at
        # every pixel. The strong all_rows variant already exploits the fact
        # that these parallel displacements have no dependence on x.
        all_variants=('full_frame',*variant)
        full_drift=ctx.compute_shader(HEAD+library('official_mask',None,.1,2,True)+DRIFT.replace('uniform uint n;','uniform uint n, width;').replace('uint y=gl_GlobalInvocationID.x;if(y>=n)return;','uint i=gl_GlobalInvocationID.x;if(i>=n)return;uint y=i/width;').replace('drift[y]=','drift[i]='))
        full_shade=ctx.compute_shader(HEAD+SHADING.replace('drift[y%period_rows]','drift[i]'))
        buffers={mode:ctx.buffer(reserve=(w*h if mode=='full_frame' else h if mode=='all_rows' else period)*4) for mode in all_variants}
        color=ctx.buffer(reserve=w*h*16)
        color.bind_to_storage_buffer(1)
        timings={mode:[] for mode in all_variants}
        values={}
        for step in range(7):
            for mode in rng.permutation(all_variants):
                n=w*h if mode=='full_frame' else h if mode=='all_rows' else period
                mapping=full_drift if mode=='full_frame' else drift
                painting=full_shade if mode=='full_frame' else shade
                painting['shape']=(w,h)
                if mode=='full_frame':mapping['width']=w
                else:painting['period_rows']=n
                t=time.perf_counter()
                buffers[mode].bind_to_storage_buffer(0)
                mapping['n']=n
                for j,(x,y) in enumerate(np.floor(offsets(spp)*1024)/1024):
                    mapping['oy']=float(y)
                    mapping.run(group_x=(n+127)//128)
                    ctx.memory_barrier()
                    painting['offset']=(float(x),float(y))
                    painting['clear']=int(j==0)
                    painting.run(group_x=(w*h+127)//128)
                    ctx.memory_barrier()
                ctx.finish()
                rgba=np.frombuffer(color.read(),'f4').reshape(h,w,4)
                assert ctx.error=='GL_NO_ERROR' and np.all(rgba[:,:,3]==spp)
                rgb=rgba[:,:,:3]/spp
                elapsed=(time.perf_counter()-t)*1000
                if step>=2:timings[mode].append(elapsed)
                values[mode]=rgb
        for mode in all_variants:
            rows.append(dict(mode=mode,width=w,height=h,spp=spp,phase_rows=period,wall_ms=timings[mode],
                             median_ms=float(np.median(timings[mode])),drift_buffer_bytes=buffers[mode].size,
                             image=image_error(values[mode],values['full_frame']),
                             finite=bool(np.isfinite(values[mode]).all()),
                             exact=bool(np.array_equal(values[mode],values['full_frame']))))
            Image.fromarray(np.uint8(np.clip(values[mode],0,1)*255+.5)).save(out/f'{w}x{h}-{mode}.png')
            buffers[mode].release()
        color.release()
        print(w,h,[(x['mode'],x['median_ms'],x['image']['maximum']) for x in rows[-3:]],flush=True)
    (ROOT/'experiments/periodic.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
