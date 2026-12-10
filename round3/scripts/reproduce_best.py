"""Fresh GPU execution of the locked candidate; does not overwrite published runs."""
import argparse,hashlib,json
import numpy as np
from round3 import ROOT
from round3.bench.evaluate import verify,cases
from round3.bench.reference_cache import reference
from round3.bench.metrics import distribution
from round3.gpu.runner import GPU
from round3.solvers.runtime import source

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',choices=['smoke','standard','heldout'],default='smoke');p.add_argument('--split',choices=['development','validation','heldout'],default='validation');args=p.parse_args();verify()
    lock=json.loads((ROOT/'experiments/final_selection.json').read_text());s=lock['kernel']
    for path,h in lock['hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h,path
    c,_,_=cases(args.suite,args.split);ref,meta=reference(c,s,workers=8);out=GPU().run(c,s,lock['alpha'],lock['events']);err=np.linalg.norm(out[:,:2]-ref,axis=1)/c[:,2]
    result=dict(suite=args.suite,split=args.split,kernel=s,alpha=lock['alpha'],events=lock['events'],error=distribution(err),reference=meta,generated_source_sha256=hashlib.sha256(source(s).encode()).hexdigest(),invalid=int(np.sum(~np.isfinite(out))),fallback=int(np.sum(out[:,5]>0)),step_failure=int(np.sum(out[:,5]<0)),note='Fresh GPU execution. This command checks position only; the published structural gate is in final_heldout.json.')
    print(json.dumps(result,indent=2));assert not result['invalid'] and not result['fallback'] and not result['step_failure']

if __name__=='__main__':main()
