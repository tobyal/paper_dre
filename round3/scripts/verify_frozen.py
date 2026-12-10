import hashlib,json
from pathlib import Path
from round3 import ROOT

def main():
    from scripts.research_integrators import verify_frozen
    from round2.bench.evaluate import verify as verify_r2
    from round3.bench.evaluate import verify as verify_r3
    verify_frozen();verify_r2();verify_r3();rows=[]
    for name,base in [('inherited_manifest.json',ROOT.parent),('frozen_manifest.json',ROOT),('application_manifest.json',ROOT),('application_driver_manifest_v2.json',ROOT/'archive/application_v2'),('application_driver_manifest_v3.json',ROOT/'archive/application_v3'),('application_driver_manifest_v4.json',ROOT)]:
        m=json.loads((ROOT/'configs'/name).read_text());bad=[p for p,h in m['files'].items() if not (base/p).exists() or hashlib.sha256((base/p).read_bytes()).hexdigest()!=h]
        rows.append(dict(manifest=name,count=len(m['files']),mismatches=bad));assert not bad,rows[-1]
    print(json.dumps(dict(passed=True,checks=rows),indent=2));return rows

if __name__=='__main__':main()
