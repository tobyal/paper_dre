import json,hashlib,subprocess,datetime
import numpy as np
from round2 import ROOT
from round2.bench.cases import generate,SEEDS,LENGTHS,REGIONS
from round2.bench.drift import moments
from round2.kernels.spec import spec

def main():
    pilot=json.loads((ROOT/'experiments/pilot.json').read_text())
    assert all(pilot[k]['tight_max']<1e-6 and pilot[k]['invalid']==0 for k in ['quintic','wendland'])
    assert (ROOT/'experiments/guard.json').exists()
    acceptance=dict(version=1,source='Pre-search C1/C3 pilot plus strong same-model RK4 .1 comparison',position=dict(group_p99=2e-4,group_max=.002,invalid=0,reference_tight_max=1e-6),structure=dict(area_p99_factor_vs_rk4_01=1.1,area_abs_floor_float64=1e-4,area_abs_floor_float32=.01,reverse_p99_factor=1.1,reverse_abs_floor=2e-4,folds_trusted=0),behavior=dict(primary_Rc=10,primary_R0=5,Mplus_min_ratio_C1=.9,core_error_max_ratio_C1=1.05,negative_energy_max_ratio_C1=1.05,improvement_fraction=.1,boundary_length_min_ratio_C1=.9,h_core=[1e-4,1.],h_weight='1/h, normalized log interval'),timing=dict(warmups=5,repeats=15,order_seed=202612044,speed_challenge=1.5),budget_groups=24,solver_steps=[.05,.1,.2,.4],events=[-1,0,1,2],midpoint_steps=[.05,.1,.2],design_m=[2,3,4],screen_Rc=[3,5,7.5,10,15],screen_R0_ratio=[.25,.5,.75])
    benchmark=dict(version=1,seeds=SEEDS,lengths=LENGTHS,regions=REGIONS,sizes=dict(smoke=352,quick=2816,standard=22528,heldout=24640),geometry='first 528 stratified rows',reference=dict(method='scalar independent DOP853',rtol=1e-10,atol=1e-22,max_step=.5),input='float32 quantized world inputs shared by all methods',gpu_sizes=[65536,262144,1048576])
    (ROOT/'configs').mkdir(exist_ok=True)
    (ROOT/'configs/acceptance.json').write_text(json.dumps(acceptance,indent=2));(ROOT/'configs/benchmark.json').write_text(json.dumps(benchmark,indent=2))
    for split,n in [('development',22528),('validation',22528),('heldout',24640)]:
        c,g,l=generate(n,split);path=ROOT/'data'/split;path.mkdir(parents=True,exist_ok=True);np.savez_compressed(path/'cases.npz',cases=c,regions=g,lengths=l)
    m=moments(spec());(ROOT/'experiments/pilot_moments.json').write_text(json.dumps({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in m.items()},indent=2))
    files=[]
    for folder in ['bench','reference','tests','configs','data/development','data/validation','data/heldout']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='frozen_manifest.json')
    files.extend([ROOT/'experiments/hypotheses.md',ROOT/'experiments/pilot.json',ROOT/'experiments/guard.json'])
    manifest=dict(version=1,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})
    (ROOT/'configs/frozen_manifest.json').write_text(json.dumps(manifest,indent=2));print('FROZEN',len(files))

if __name__=='__main__':main()
