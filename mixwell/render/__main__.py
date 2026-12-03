import argparse,json,time
import numpy as np
from PIL import Image
from mixwell import ROOT
from mixwell.gpu import GPU

def scenes():
    rng=np.random.default_rng(20261203)
    random=[dict(a=rng.uniform(-1,1,2).tolist(),b=rng.uniform(-1,1,2).tolist(),eps=float(rng.uniform(.025,.08))) for _ in range(100)]
    return {
      "single":dict(id="S0",domain=[-1.2,1.2,-1.2,1.2],strokes=[dict(a=[-.7,0],b=[.7,0],eps=.1)],color="grid"),
      "cross":dict(id="S1",domain=[-1.2,1.2,-1.2,1.2],strokes=[dict(a=[-.7,0],b=[.7,0],eps=.1),dict(a=[0,-.7],b=[0,.7],eps=.1)],color="stripes"),
      "nonpareil":dict(id="S2",domain=[-1.2,1.2,-1.2,1.2],pattern="nonpareil",color="paint"),
      "birdwing":dict(id="S3",domain=[-1.2,1.2,-1.2,1.2],pattern="birdwing",color="paint"),
      "random20":dict(id="S4a",domain=[-1.2,1.2,-1.2,1.2],strokes=random[:20],color="paint"),
      "random100":dict(id="S4b",domain=[-1.2,1.2,-1.2,1.2],strokes=random,color="paint"),
      "zoom":dict(id="S5",domain=[-.15,.15,-.15,.15],pattern="birdwing",color="stripes"),
      "single_crop":dict(id="S0-crop",domain=[-.15,.15,-.15,.15],strokes=[dict(a=[-.7,0],b=[.7,0],eps=.1)],color="grid"),
      "birdwing_crop":dict(id="S3-crop",domain=[-.15,.15,-.15,.15],pattern="birdwing",color="paint")}

def vec(v):return "vec2("+",".join(f"{x:.10f}" for x in v)+")"

def scene_code(config):
    if "strokes" in config:
        return "\n".join(f"p+=rdSegment(p,{s['eps']:.10f},{vec(s['a'])},{vec(s['b'])});" for s in reversed(config['strokes']))
    code=""
    if config["pattern"]=="birdwing":
        code+="p+=rdTriWaveComb(p,.035,vec2(-1,0),.8,-.18,false,false,.6);\n"
        code+="p+=rdTriWaveComb(p,.035,vec2(1,0),.8,.18,false,false,.6);\n"
    return code+"p+=rdNonpareil(p,.025,vec2(0,1),.14,7);p+=rdGelGit(p,.07,vec2(1,0),.35,7);"

def render(scene="birdwing",res=512,spp=4,method="baseline",width=None,height=None):
    width=width or res;height=height or res
    cfg=scenes()[scene];cfg.update(label="Reconstruction based on official GLSL; not an exact published figure",res=res,width=width,height=height,spp=spp,sampling="fixed centered square lattice; prefix for nonsquare spp",color_space="linear RGB numerical; sRGB PNG display")
    path=ROOT/"data/scenes";path.mkdir(parents=True,exist_ok=True)
    if not (path/f"{scene}.json").exists():(path/f"{scene}.json").write_text(json.dumps(scenes()[scene],indent=2))
    transform=None
    if method!="baseline":
        from mixwell.candidates import library_transform
        transform=library_transform(method)
    gpu=GPU(library_transform=transform);n=width*height;cx=gpu.ctx
    color={"paint":"paintChocolate(p)","grid":"vec3(1.-step(.035,min(abs(fract(p.x*5.)-.5),abs(fract(p.y*5.)-.5))))", "stripes":"mix(vec3(.08,.16,.26),vec3(.95,.65,.22),step(0.,sin(35.*p.y+2.*sin(12.*p.x))))"}[cfg["color"]]
    shader="#version 430\n"+gpu.library+"\n"+"""
layout(local_size_x=128)in;
layout(std430,binding=0)readonly buffer In{vec2 points[];};
layout(std430,binding=1)writeonly buffer Out{vec4 field[];};
layout(std430,binding=2)writeonly buffer Col{vec4 colors[];};
uniform uint n;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=n)return;vec2 p=points[i];
"""+scene_code(cfg)+"field[i]=vec4(p,p-points[i]);colors[i]=vec4("+color+",1);}\n"
    compile_start=time.perf_counter();sh=cx.compute_shader(shader);compile_s=time.perf_counter()-compile_start
    a=cx.buffer(reserve=n*8);b=cx.buffer(reserve=n*16);c=cx.buffer(reserve=n*16)
    a.bind_to_storage_buffer(0);b.bind_to_storage_buffer(1);c.bind_to_storage_buffer(2);sh["n"]=n
    xmin,xmax,ymin,ymax=cfg["domain"];side=int(np.ceil(np.sqrt(spp)));rgb=np.zeros((n,3),float);fields=[];gpu_ms=[]
    started=time.perf_counter()
    for sample in range(spp):
        ox=(sample%side+.5)/side;oy=(sample//side+.5)/side
        X,Y=np.meshgrid(xmin+(np.arange(width)+ox)/width*(xmax-xmin),ymax-(np.arange(height)+oy)/height*(ymax-ymin))
        pts=np.column_stack((X.ravel(),Y.ravel())).astype(np.float32);a.write(pts.tobytes())
        with cx.query(time=True) as query:sh.run(group_x=(n+127)//128);cx.memory_barrier()
        cx.finish();gpu_ms.append(query.elapsed/1e6)
        mapped=np.frombuffer(b.read(),np.float32).reshape(n,4).copy();col=np.frombuffer(c.read(),np.float32).reshape(n,4)[:,:3].copy()
        if sample==0:fields=mapped
        rgb+=col
    elapsed=time.perf_counter()-started;rgb=(rgb/spp).reshape(height,width,3)
    size_label=str(res) if width==height==res else f'{width}x{height}'
    out=ROOT/("outputs/baseline" if method=="baseline" else "outputs/best" )/f"{scene}-{size_label}-{spp}spp";out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"fields.npz",first_sample_field=fields.reshape(height,width,4),linear_rgb=rgb)
    clipped=np.clip(rgb,0,1);srgb=np.where(clipped<=.0031308,clipped*12.92,1.055*clipped**(1/2.4)-.055)
    Image.fromarray(np.uint8(np.clip(srgb,0,1)*255+.5)).save(out/"image.png")
    cfg.update(compile_seconds=compile_s,end_to_end_seconds=elapsed,gpu_dispatch_ms=gpu_ms,finite_field=bool(np.isfinite(fields).all()),finite_rgb=bool(np.isfinite(rgb).all()))
    (out/"metrics.json").write_text(json.dumps(cfg,indent=2));print(json.dumps({k:cfg[k] for k in ["id","res","spp","compile_seconds","end_to_end_seconds","gpu_dispatch_ms","finite_field"]}),flush=True)
    for buf in [a,b,c]:buf.release()
    return cfg

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--method",default="baseline");p.add_argument("--scene",default="birdwing");p.add_argument("--res",type=int,default=512);p.add_argument("--spp",type=int,default=4);p.add_argument('--width',type=int);p.add_argument('--height',type=int);a=p.parse_args();render(a.scene,a.res,a.spp,a.method,a.width,a.height)
