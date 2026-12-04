import json,time,subprocess
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.gpu.runner import GPU
from round2.render.runner import library,Renderer
from round2.bench.cases import generate

def stats(a):return dict(median=float(np.median(a)),p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)),samples=list(map(float,a)))

def hardware():
    return subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,utilization.gpu,clocks.sm,clocks.mem,memory.used','--format=csv'],text=True)

def workloads(n):
    c,_,_=generate(n);rng=np.random.default_rng(202612044);active=c.copy();active[:,:]=0;active[:,2]=1;active[:,4]=50;active[:,:2]=rng.uniform([0,-2],[10,2],(n,2))
    near=active.copy();near[:,0]=rng.uniform(1e-4,1,n);near[:,1]=10**rng.uniform(-12,-5,n);near[:,4]=100
    mixed=c.copy();mixed[:,3]=1
    compact=active.copy();compact[::2,1]=rng.uniform(11,30,(n+1)//2)
    order=np.argsort(compact[:,1]);sortedc=compact[order];shuffle=sortedc[rng.permutation(n)]
    return dict(active=active,mixed_lengths=mixed,compact_mixed=compact,spatial_sorted=sortedc,spatial_shuffled=shuffle,near_axis=near)

def main():
    while not ((ROOT/'experiments/precision.json').exists() and (ROOT/'experiments/precision_artifacts.json').exists()):time.sleep(10)
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];g=GPU();ctx=g.ctx;rng=np.random.default_rng(202612044)
    methods=[('official_mask',None,.1,2),('body02',None,.2,2),('body01',None,.1,2),('quintic_naive',spec(),.1,-1),('quintic_capsule',spec(),.1,0),('quintic_entry',spec(),.1,1),('quintic_exit',spec(),.1,2),('best',best,.1,2)]
    robust=json.loads((ROOT/'experiments/precision.json').read_text())['provisional_robust_kernel']
    if robust:methods.extend([('best_robust_naive',robust,.1,-1),('best_robust',robust,.1,2)])
    shaders={};header='''#version 430
''';main='''
layout(local_size_x=128)in;
layout(std430,binding=0)readonly buffer I{vec4 cases[];};layout(std430,binding=1)writeonly buffer O{vec4 outputData[];};uniform uint n;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=n)return;vec4 c=cases[i*2u],ab=cases[i*2u+1u];vec2 d=rdSegment(c.xy,c.z,ab.xy,ab.zw);outputData[i]=vec4(d,0,0);}
'''
    for name,s,alpha,event in methods:shaders[name]=ctx.compute_shader(header+library(name if s is None else 'compact',s,alpha,event,False)+main)
    report=dict(hardware_start=hardware(),renderer=ctx.info.get('GL_RENDERER'),protocol='single EGL context, precompiled shaders, persistent buffers, five warmups, fifteen randomized alternating rounds, full output read/checksum',throughput=[],frames=[],cold_pipeline=[],profiler='occupancy/registers/branch divergence NOT MEASURED; no profiler tool used')
    for n in [65536,262144,1048576]:
        a=ctx.buffer(reserve=n*32);b=ctx.buffer(reserve=n*16);a.bind_to_storage_buffer(0);b.bind_to_storage_buffer(1)
        for workload,c in workloads(n).items():
            a.write(c.astype('f4').tobytes());record={name:dict(device=[],wall=[],checksums=[]) for name,_,_,_ in methods}
            for name in shaders:shaders[name]['n']=n
            for _ in range(5):
                for idx in rng.permutation(len(methods)):
                    name=methods[idx][0];shaders[name].run(group_x=(n+127)//128);ctx.memory_barrier()
            ctx.finish()
            for _ in range(15):
                for idx in rng.permutation(len(methods)):
                    name=methods[idx][0];start=time.perf_counter()
                    with ctx.query(time=True) as query:shaders[name].run(group_x=(n+127)//128);ctx.memory_barrier()
                    ctx.finish();device=query.elapsed/1e6;wall=(time.perf_counter()-start)*1000
                    output=np.frombuffer(b.read(),dtype='f4');record[name]['device'].append(device);record[name]['wall'].append(wall);record[name]['checksums'].append(float(np.sum(output,dtype=float)))
            for name,s,alpha,event in methods:
                report['throughput'].append(dict(n=n,workload=workload,method=name,kernel=s,alpha=alpha,events=event,device_ms=stats(record[name]['device']),dispatch_sync_wall_ms=stats(record[name]['wall']),output_checksum=record[name]['checksums']))
            print('throughput',n,workload,flush=True);(ROOT/'experiments/performance.json').write_text(json.dumps(report,indent=2))
        a.release();b.release()
    render=Renderer(ctx);frame_methods=[('official_mask',None),('body01',None),('quintic',spec()),('best',best)]
    if robust:frame_methods.append(('best_robust',robust))
    for width,height in [(512,512),(1920,1080)]:
        for spp in [1,4,16]:
            rec={name:dict(device=[],wall=[],read=[]) for name,_ in frame_methods}
            for name,s in frame_methods:render.prepare('single',name,s,width,height,spp)
            for k in range(20):
                for idx in rng.permutation(len(frame_methods)):
                    name,s=frame_methods[idx];start=time.perf_counter();render.prepare('single',name,s,width,height,spp)
                    with ctx.query(time=True) as query:render.dispatch()
                    ctx.finish();dev=query.elapsed/1e6;t=time.perf_counter();rgb,field=render.read();read=(time.perf_counter()-t)*1000;wall=(time.perf_counter()-start)*1000
                    assert np.isfinite(rgb).all() and np.isfinite(field).all()
                    if k>=5:rec[name]['device'].append(dev);rec[name]['wall'].append(wall);rec[name]['read'].append(read)
            for name,s in frame_methods:report['frames'].append(dict(scene='single',width=width,height=height,spp=spp,method=name,kernel=s,device_ms=stats(rec[name]['device']),persistent_frame_ms=stats(rec[name]['wall']),readback_ms=stats(rec[name]['read'])))
            print('frame',width,height,spp,flush=True);(ROOT/'experiments/performance.json').write_text(json.dumps(report,indent=2))
    for width,height,spp in [(512,512,4),(1920,1080,16)]:
        for name,s in frame_methods:
            t=time.perf_counter();cold=Renderer();context=time.perf_counter()-t;m,_,_=cold.render('single',name,s,width,height,spp);m['context_seconds']=context;m['cold_pipeline_seconds']=context+m['offline_seconds'];report['cold_pipeline'].append(m);cold.ctx.release()
    report['hardware_end']=hardware();(ROOT/'experiments/performance.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
