"""Remeasure affected frame pipeline after bounded-dispatch driver repair."""
import hashlib,json,time
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.bench.decisions import provisional
from round3.render.runner import Renderer
from round2.scripts.profile import stats,hardware

def main():
    out=json.loads((ROOT/'archive/application_v1/experiments/performance.json').read_text());out['unbatched_frames_v1']=out.pop('frames');out['unbatched_cold_pipeline_v1']=out.pop('cold_pipeline');out['frames']=[];out['cold_pipeline']=[];out['application_protocol_version']=2
    out['application_protocol']='One supersample per dispatch; pixel tiles of max(128,floor(1048576/strokes/128)*128). Identical ordered float color sum and final division, 5 warmups/15 alternating rounds, order seed202612110. Throughput runs unchanged and preserved from v1.'
    out['application_hardware_start']=hardware();out['application_driver_sha256']=hashlib.sha256((ROOT/'render/runner.py').read_bytes()).hexdigest();choice=provisional();r=Renderer();ctx=r.ctx;rng=np.random.default_rng(202612110)
    methods=[('official_mask',None,.1,2),('original_unmasked',None,.1,2),('mixed',method(),.1,3),('world64',method('world64'),.05,3),('selected',choice['kernel'],choice['alpha'],choice['events'])]
    def save():(ROOT/'experiments/performance.json').write_text(json.dumps(out,indent=2))
    for w,h in [(512,512),(1920,1080)]:
        for spp in [1,4,16]:
            rec={name:dict(device=[],wall=[],read=[]) for name,_,_,_ in methods}
            for name,s,a,e in methods:r.prepare('single',name,s,w,h,spp,a,e)
            for rep in range(20):
                for idx in rng.permutation(len(methods)):
                    name,s,a,e=methods[idx];t=time.perf_counter();r.prepare('single',name,s,w,h,spp,a,e)
                    with ctx.query(time=True) as q:r.dispatch()
                    ctx.finish();t1=time.perf_counter();rgb,field=r.read();rd=(time.perf_counter()-t1)*1000;wall=(time.perf_counter()-t)*1000
                    if rep>=5:rec[name]['device'].append(q.elapsed/1e6);rec[name]['wall'].append(wall);rec[name]['read'].append(rd)
            for name,s,a,e in methods:out['frames'].append(dict(method=name,kernel=s,alpha=a,events=e,width=w,height=h,spp=spp,device_ms=stats(rec[name]['device']),persistent_frame_ms=stats(rec[name]['wall']),readback_ms=stats(rec[name]['read'])))
            save();print('v2 frame',w,h,spp,flush=True)
    for w,h,spp in [(512,512,4),(1920,1080,16)]:
        for name,s,a,e in methods:
            t=time.perf_counter();cold=Renderer();ct=time.perf_counter()-t;m,_,_=cold.render('single',name,s,w,h,spp,a,e,save=False);m['context_seconds']=ct;m['cold_pipeline_seconds']=ct+m['offline_seconds'];out['cold_pipeline'].append(m);cold.ctx.release()
    out['application_hardware_end']=hardware();save();(ROOT/'experiments/profile_application_v2_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
