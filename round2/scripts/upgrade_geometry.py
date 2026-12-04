"""Apply a documented framework correction only after the v2 evaluation finishes."""
import json,hashlib,datetime,shutil
from round2 import ROOT

def main():
    assert (ROOT/'experiments/numerical_index.json').exists(),'finish v2 first'
    assert (ROOT/'experiments/geometry_v2_defect_evidence.json').exists(),'independent evidence first'
    evidence=json.loads((ROOT/'experiments/geometry_v2_defect_evidence.json').read_text())
    assert any(abs(r['independent_reference_fd_det'][1]-1)>.1 for r in evidence)
    p=ROOT/'bench/metrics.py';src=p.read_text()
    needle='trusted=np.isfinite(det[1])&(cond<1e8)&(spread<np.maximum(.02,5*np.abs(det[1]-1)))'
    replacement="from round2.reference.geometry import qualify\n    reference_geometry=qualify(c,s,dtype)\n    trusted=(reference_geometry[:,0]>0)&np.isfinite(det[1])&(cond<1e8)&(spread<.02)"
    assert src.count(needle)==1
    src=src.replace(needle,replacement).replace('n=len(c),folds_all=',"reference_qualified_count=int(np.sum(reference_geometry[:,0]>0)),n=len(c),folds_all=")
    src=src.replace('trusted=trusted,invariant=', 'trusted=trusted,reference_geometry=reference_geometry,invariant=');p.write_text(src)
    archive=ROOT/'experiments/archive_v2';assert not archive.exists();archive.mkdir()
    for name in ['runs','numerical_index.json','numerical.log']:
        origin=ROOT/'experiments'/name
        assert ROOT.resolve() in origin.resolve().parents
        shutil.move(str(origin),str(archive/name))
    (ROOT/'experiments/runs').mkdir()
    manifest=ROOT/'configs/frozen_manifest.json';old=json.loads(manifest.read_text());(ROOT/'configs/frozen_manifest_v2.json').write_text(json.dumps(old,indent=2));new=dict(old);new['files']=dict(old['files']);new['version']=3;new['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();new['reason']='Independent evidence: finite differences can straddle the cusp; reference-only qualification and absolute convergence test, all affected methods rerun. Acceptance thresholds unchanged.'
    for name in ['bench/metrics.py','reference/geometry.py']:
        new['files'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    manifest.write_text(json.dumps(new,indent=2));print('Upgraded geometry framework; full numerical reevaluation required',flush=True)

if __name__=='__main__':main()
