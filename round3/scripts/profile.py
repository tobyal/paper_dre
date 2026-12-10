"""Single-context persistent-buffer timing after correctness search completes."""
import json,time,subprocess
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.bench.decisions import provisional,candidates
from round3.gpu.runner import GPU
from round3.render.runner import library,Renderer
from round2.scripts.profile import workloads,stats,hardware
from round2.kernels.spec import spec

def main():
    assert (ROOT/'experiments/search_complete.json').exists();chosen=provisional();g=GPU();ctx=g.ctx;rng=np.random.default_rng(202612108)
    methods=[('official_mask',None,.1,2),('body02',None,.2,2),('original_unmasked',None,.1,2),('round2_C1_E2',{**spec(),'_round2':True},.1,2)]
    for mode in ['mixed','world64']:
        for alpha in [.05,.1]:
            for event in [-1,3]:methods.append((f'{mode}_a{alpha}_e{event}',method(mode),alpha,event))
    methods.extend([('selected_naive',chosen['kernel'],chosen['alpha'],-1),('selected',chosen['kernel'],chosen['alpha'],chosen['events'])])
    shaders={}
    for name,s,a,e in methods:
        scalar='double' if s and s.get('io')=='float64' else 'float';v2='dvec2' if scalar=='double' else 'vec2'
        code='#version 430\n'+library(name,s,a,e,False)+f'''
layout(local_size_x=128)in;
layout(std430,binding=0)readonly buffer I{{{scalar} data[];}};
layout(std430,binding=1)writeonly buffer O{{{scalar} outputData[];}};
uniform uint n;
void main(){{uint i=gl_GlobalInvocationID.x;if(i>=n)return;uint j=8u*i;
{v2} d=rdSegment({v2}(data[j],data[j+1u]),data[j+2u],{v2}(data[j+4u],data[j+5u]),{v2}(data[j+6u],data[j+7u]));
outputData[2u*i]=d.x;outputData[2u*i+1u]=d.y;}}
'''
        shaders[name]=ctx.compute_shader(code)
    out=dict(hardware_start=hardware(),renderer=ctx.info.get('GL_RENDERER'),protocol='One context, precompiled shaders, persistent per-dtype buffers, 5 warmups and 15 randomized alternating rounds, all outputs read and consumed; same-model same-alpha controls.',selection_provisional=chosen,local_gates=candidates(),throughput=[],frames=[],cold_pipeline=[],profiler='Hardware occupancy/register/branch counters not measured')
    def save():(ROOT/'experiments/performance.json').write_text(json.dumps(out,indent=2))
    for n in [65536,262144,1048576]:
        buffers={dtype:(ctx.buffer(reserve=n*8*np.dtype(dtype).itemsize),ctx.buffer(reserve=n*2*np.dtype(dtype).itemsize)) for dtype in ['f4','f8']}
        for workload,c in workloads(n).items():
            for dtype,(ib,ob) in buffers.items():ib.write(c.astype('f4').astype(dtype).tobytes())
            rec={name:dict(device=[],wall=[],checksum=[]) for name,_,_,_ in methods}
            for sh in shaders.values():sh['n']=n
            for rep in range(20):
                for idx in rng.permutation(len(methods)):
                    name,s,a,e=methods[idx];dtype='f8' if s and s.get('io')=='float64' else 'f4';ib,ob=buffers[dtype];ib.bind_to_storage_buffer(0);ob.bind_to_storage_buffer(1);t=time.perf_counter()
                    with ctx.query(time=True) as q:shaders[name].run(group_x=(n+127)//128);ctx.memory_barrier()
                    ctx.finish();wall=(time.perf_counter()-t)*1000;data=np.frombuffer(ob.read(),dtype=dtype);assert np.isfinite(data).all()
                    if rep>=5:rec[name]['device'].append(q.elapsed/1e6);rec[name]['wall'].append(wall);rec[name]['checksum'].append(float(data.sum(dtype=float)))
            for name,s,a,e in methods:
                dtype='f8' if s and s.get('io')=='float64' else 'f4';out['throughput'].append(dict(method=name,kernel=s,alpha=a,events=e,n=n,workload=workload,io_dtype=dtype,io_bytes=n*10*np.dtype(dtype).itemsize,device_ms=stats(rec[name]['device']),dispatch_sync_wall_ms=stats(rec[name]['wall']),checksum=rec[name]['checksum']))
            save();print('throughput',n,workload,flush=True)
        for pair in buffers.values():
            for b in pair:b.release()
    render=Renderer(ctx);fm=[('official_mask',None,.1,2),('original_unmasked',None,.1,2),('mixed',method('mixed'),.1,3),('world64',method('world64'),.05,3),('selected',chosen['kernel'],chosen['alpha'],chosen['events'])]
    for w,h in [(512,512),(1920,1080)]:
        for spp in [1,4,16]:
            rec={name:dict(device=[],wall=[],read=[]) for name,_,_,_ in fm}
            for name,s,a,e in fm:render.prepare('single',name,s,w,h,spp,a,e)
            for rep in range(20):
                for idx in rng.permutation(len(fm)):
                    name,s,a,e=fm[idx];t=time.perf_counter();render.prepare('single',name,s,w,h,spp,a,e)
                    with ctx.query(time=True) as q:render.dispatch()
                    ctx.finish();t1=time.perf_counter();rgb,field=render.read();rd=(time.perf_counter()-t1)*1000;wall=(time.perf_counter()-t)*1000;assert np.isfinite(rgb).all() and np.isfinite(field).all()
                    if rep>=5:rec[name]['device'].append(q.elapsed/1e6);rec[name]['wall'].append(wall);rec[name]['read'].append(rd)
            for name,s,a,e in fm:out['frames'].append(dict(method=name,kernel=s,alpha=a,events=e,width=w,height=h,spp=spp,device_ms=stats(rec[name]['device']),persistent_frame_ms=stats(rec[name]['wall']),readback_ms=stats(rec[name]['read'])))
            save();print('frame',w,h,spp,flush=True)
    for w,h,spp in [(512,512,4),(1920,1080,16)]:
        for name,s,a,e in fm:
            t=time.perf_counter();cold=Renderer();ct=time.perf_counter()-t;m,_,_=cold.render('single',name,s,w,h,spp,a,e,save=False);m['context_seconds']=ct;m['cold_pipeline_seconds']=ct+m['offline_seconds'];out['cold_pipeline'].append(m);cold.ctx.release()
    out['hardware_end']=hardware();save();(ROOT/'experiments/profile_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
