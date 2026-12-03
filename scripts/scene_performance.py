"""Actual offline render pipeline cost, including new context and file encoding."""
import contextlib,io,json,time
import numpy as np
from mixwell import ROOT
from mixwell.render.__main__ import render
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen();rows=[]
    for scene in ['birdwing','random100']:
        for spp in [1,4,16]:
            samples={m:[]for m in ['baseline','bodyrk4_0.2']};loops={m:[]for m in samples}
            for rep in range(20):
                order=list(samples) if rep%2==0 else list(reversed(samples))
                for method in order:
                    start=time.perf_counter()
                    with contextlib.redirect_stdout(io.StringIO()):info=render(scene,512,spp,method)
                    total=time.perf_counter()-start
                    if rep>=5:samples[method].append(total*1000);loops[method].append(info['end_to_end_seconds']*1000)
            row=dict(scene=scene,res=512,spp=spp,pipeline_ms=samples,frame_loop_ms=loops,speedup=float(np.median(samples['baseline'])/np.median(samples['bodyrk4_0.2'])),frame_loop_speedup=float(np.median(loops['baseline'])/np.median(loops['bodyrk4_0.2'])),scope='offline render call including EGL context, shader cache/compilation, buffers, sampling, transfers, GPU, readback, NPZ/PNG encoding and disk; frame_loop excludes allocation/compile/encoding; 5 warmups, 15 alternating repetitions')
            rows.append(row);(ROOT/'experiments/scene_performance.json').write_text(json.dumps(rows,indent=2));print(json.dumps({k:row[k]for k in ['scene','spp','speedup','frame_loop_speedup']}),flush=True)
    verify_frozen()

if __name__=='__main__':main()
