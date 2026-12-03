import argparse,json,time,subprocess,sys,traceback,hashlib
from datetime import datetime,timezone
import numpy as np
from mixwell import ROOT
from mixwell.bench.data import generate,load
from mixwell.bench.reference import generate as make_reference
from mixwell.bench.metrics import evaluate,distribution
from mixwell.baseline.cpu import run
from mixwell.gpu import GPU

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["generate","reference","run","report"])
    p.add_argument("--config",default="configs/benchmark.yaml");p.add_argument("--split",default="development")
    p.add_argument("--method",default="baseline");p.add_argument("--suite",default="smoke");p.add_argument("--backend",default="cpu",choices=["cpu","gpu"])
    p.add_argument("--dtype",default="f32",choices=["f32","f64"]);p.add_argument("--run-id");p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    if a.command=="generate":print(generate(a.split,a.config));return
    if a.command=="reference":make_reference(a.split,a.workers);return
    if a.command=="report":print((ROOT/f"experiments/runs/{a.run_id}/metrics.json").read_text());return
    rid=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")+f"-{a.method}-{a.backend}-{a.dtype}-{a.suite}"
    out=ROOT/"experiments/runs"/rid;out.mkdir(parents=True)
    def gitsha(path):return subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or 'uncommitted-bootstrap'
    started=time.perf_counter();meta={"run_id":rid,"command":[sys.executable]+sys.argv,"timestamp":datetime.now(timezone.utc).isoformat(),"args":vars(a),"status":"RUNNING","git_sha":gitsha(ROOT),"upstream_sha":gitsha(ROOT/'upstream/mixwell-2026'),"benchmark_sha":hashlib.sha256((ROOT/a.config).read_bytes()).hexdigest()}
    (out/"metrics.json").write_text(json.dumps(meta,indent=2))
    try:
        z,mask=load(a.split,a.suite);c=z["cases"]
        refs=np.load(ROOT/f"data/reference/{a.split}.npz");ref=refs["drift"][mask]
        if a.method!="baseline":raise ValueError("Candidates are not enabled before P5")
        if a.backend=="gpu":
            if a.dtype!="f32":raise ValueError("official GPU source is f32")
            solver=GPU();d,times=solver.run(c,timing=True);steps=run(c)[1];info={k:solver.ctx.info[k] for k in ["GL_VENDOR","GL_RENDERER","GL_VERSION"]}
        else:
            dt=np.float32 if a.dtype=="f32" else np.float64
            for _ in range(5):d,steps=run(c,dt)
            times=[]
            for _ in range(15):
                start=time.perf_counter();d,steps=run(c,dt);times.append((time.perf_counter()-start)*1000)
            info={"threads":1,"compiler":"g++ -O3 -ffp-contract=off; no fast-math","timing":"synchronous wall time including Python/ctypes validation and output allocation"}
        meta.update(evaluate(c,d,ref,z["group"],z["ell"]))
        meta.update(status="MEASURED_BASELINE",exit_code=0,backend_info=info,timing_ms=times,timing=distribution(times),steps=distribution(steps),kernel_evaluations=distribution(2*steps),reference_unresolved=int(refs["unresolved"][mask].sum()),reference_checked=int(refs["checked"][mask].sum()),seconds=time.perf_counter()-started)
        np.savez_compressed(out/"outputs.npz",cases=c,case_id=z["case_id"],drift=d,reference=ref,steps=steps)
        (out/"metrics.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        (out/"stdout.log").write_text(json.dumps({k:meta[k] for k in ["run_id","status","position","timing","reference_unresolved"]},indent=2))
        print((out/"stdout.log").read_text())
    except Exception:
        (out/"stderr.log").write_text(traceback.format_exc());meta.update(status="FAIL",exit_code=1)
        (out/"metrics.json").write_text(json.dumps(meta,indent=2));raise

if __name__=="__main__":main()
