"""Re-evaluate fixed finalists without overwriting selection or original evidence."""
import json,hashlib,subprocess,sys
from datetime import datetime,timezone
from mixwell import ROOT
from mixwell.bench.acceptance import measure,decide
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen();selection=json.loads((ROOT/'experiments/final_selection.json').read_text())
    limits=json.loads((ROOT/'configs/acceptance_standard.json').read_text())
    rid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'-recheck-fixed-finalists'
    path=ROOT/'experiments/rechecks'/rid;path.mkdir(parents=True)
    result=dict(run_id=rid,timestamp=datetime.now(timezone.utc).isoformat(),command=[sys.executable]+sys.argv,git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),selection_sha256=hashlib.sha256((ROOT/'experiments/final_selection.json').read_bytes()).hexdigest(),benchmark_sha256=hashlib.sha256((ROOT/'configs/frozen_manifest.json').read_bytes()).hexdigest(),results=[])
    for split in ['validation','heldout']:
        base,_=measure('baseline','standard',split=split)
        for name in selection['methods']:
            m,_=measure(name,'standard',split=split);dec=decide(m,base,limits)
            result['results'].append(dict(split=split,method=name,metrics=m,baseline=base,decision=dec))
            print(json.dumps(dict(split=split,method=name,status=dec['status'],position=m['position'])),flush=True)
            (path/'metrics.json').write_text(json.dumps(result,indent=2))
    result['exit_code']=0;result['geometry_scope']='Repeated fixed development geometry, not new heldout geometry'
    (path/'metrics.json').write_text(json.dumps(result,indent=2));verify_frozen()

if __name__=='__main__':main()
