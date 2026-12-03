import json,time,hashlib
from datetime import datetime,timezone
from mixwell import ROOT
from mixwell.bench.acceptance import measure,decide
from mixwell.bench.reference import generate
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen();selection=ROOT/'experiments/final_selection.json'
    if selection.exists():raise RuntimeError('Final selection already made; do not retune and reuse heldout')
    methods=['bodyrk4_0.2','bodyrk4_0.1']
    selection.write_text(json.dumps(dict(timestamp=datetime.now(timezone.utc).isoformat(),methods=methods,primary=methods[0],selection_evidence='GPU development standard correctness; R1/R2 CPU sweeps; monotone linear/cubic/hybrid LUT failures. Stop candidate tuning before heldout.',benchmark_sha=hashlib.sha256((ROOT/'configs/frozen_manifest.json').read_bytes()).hexdigest()),indent=2))
    if not (ROOT/'data/reference/heldout.npz').exists():generate('heldout',8)
    results=[];limits=json.loads((ROOT/'configs/acceptance_standard.json').read_text())
    for split in ['validation','heldout']:
        base,_=measure('baseline','standard',split=split)
        for name in methods:
            m,d=measure(name,'standard',split=split);decision=decide(m,base,limits)
            entry=dict(method=name,split=split,decision=decision,metrics=m,baseline=base,geometry_scope='Fixed development geometry is repeated here; independent composition/stress diagnostics are reported separately')
            results.append(entry);(ROOT/'experiments/final_validation.json').write_text(json.dumps(results,indent=2))
            print(json.dumps(dict(method=name,split=split,status=decision['status'],violations=decision['violations'],speedup=decision['speedup'],position=m['position'])),flush=True)
    verify_frozen()

if __name__=='__main__':main()
