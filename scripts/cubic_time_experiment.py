import json,time,hashlib
from datetime import datetime,timezone
import numpy as np
from mixwell import ROOT
from mixwell.reference.coordinates import speed
from mixwell.bench.acceptance import measure,decide
from scripts.evaluate_gpu_and_lut import cpu_limits,save
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen();start=time.perf_counter();z=np.load(ROOT/'data/lut/time_256.npz');x=z['x'].astype(float);lh=z['logh'].astype(float);T=z['time_f64'];hs=np.exp(lh)
    slope=1/speed(x[None,:],hs[:,None]);clipped=0
    for k in range(len(x)-1):
        sec=(T[:,k+1]-T[:,k])/(x[k+1]-x[k]);a=slope[:,k]/sec;b=slope[:,k+1]/sec;norm=np.hypot(a,b);factor=np.minimum(1,3/norm);clipped+=int((factor<1).sum());slope[:,k]*=factor;slope[:,k+1]*=factor
    path=ROOT/'data/lut/time_cubic_256.npz';np.savez_compressed(path,x=x.astype(np.float32),logh=lh.astype(np.float32),time=T.astype(np.float32),slope=slope.astype(np.float32))
    info=dict(bytes_online=int((T.size*2+len(x)+len(lh))*4),extra_precompute_seconds=time.perf_counter()-start,source_table='time_256.npz',slope_clipped_intervals=clipped,interpolation='monotone cubic Hermite in x with analytical 1/V endpoint slopes and Fritsch-Carlson circle limiter; linear convex mixing in log h',inverse='same cubic; bracketed safeguarded Newton up to 24 iterations',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),experiment_id='R3-02/R4-02')
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))
    b,_=measure('baseline','quick',backend='cpu');q,_=measure('lutcubic256','quick',backend='cpu');dec=decide(q,b,cpu_limits(b,'quick'))
    m=dict(run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-lutcubic256',experiment_id='R3-02-R4-02',method='lutcubic256',backend='cpu',dtype='f32',quick=q,decision=dec,status=dec['status'],table=info)
    save(m);(ROOT/'experiments/cubic_search.json').write_text(json.dumps(m,indent=2));verify_frozen()

if __name__=='__main__':main()
