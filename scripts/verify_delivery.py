"""Check the completed round and inventory preserved binary artifacts."""
import csv,hashlib,json
from datetime import datetime,timezone
import numpy as np
from mixwell import ROOT
from scripts.research_integrators import verify_frozen

def main():
    verify_frozen()
    expected=['README.md','AGENTS.md','docs/source_audit.md','docs/literature.md','docs/derivation.md','docs/replication_report.md','docs/research_report.md','experiments/results.tsv','experiments/grouped_results.tsv','experiments/final_validation.json','experiments/heldout_geometry.json','experiments/stress_composition.json','experiments/scene_performance.json','experiments/pytest_clean_environment.log']
    assert all((ROOT/p).is_file()and (ROOT/p).stat().st_size for p in expected)
    final=json.loads((ROOT/'experiments/final_validation.json').read_text());assert len(final)==4
    for r in final:assert r['decision']['pass_correctness']and r['metrics']['invalid']==0
    hg=json.loads((ROOT/'experiments/heldout_geometry.json').read_text());assert all(not r['violations']for r in hg['methods'].values())
    with (ROOT/'experiments/results.tsv').open()as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)>=76 and all(r['status']for r in rows)
    assert '22 passed' in (ROOT/'experiments/pytest_clean_environment.log').read_text()
    assert 'verified' in (ROOT/'experiments/clean_gpu_smoke.log').read_text()
    images=[]
    for folder in ['baseline','best']:
        for scene in ['single','cross','nonpareil','birdwing','random20','random100','zoom']:
            p=ROOT/f'outputs/{folder}/{scene}-512-4spp/fields.npz';z=np.load(p)
            assert np.isfinite(z['linear_rgb']).all()and np.isfinite(z['first_sample_field']).all();images.append(str(p.relative_to(ROOT)))
        for scene in ['single','birdwing']:
            p=ROOT/f'outputs/{folder}/{scene}-1920x1080-16spp/fields.npz'
            if not p.exists():
                opts=list((ROOT/f'outputs/{folder}').glob(scene+'*1080*16spp/fields.npz'));assert len(opts)==1;p=opts[0]
            z=np.load(p);assert z['linear_rgb'].shape[:2]==(1080,1920);images.append(str(p.relative_to(ROOT)))
        for scene in ['single_crop','birdwing_crop']:
            for spp in [64,256,1024]:assert (ROOT/f'outputs/{folder}/{scene}-128-{spp}spp/fields.npz').is_file()
    files=[]
    for root in ['data','outputs','experiments/runs']:
        for p in sorted((ROOT/root).rglob('*')):
            if p.is_file()and p.suffix in ['.npz','.npy','.png','.pdf']:
                files.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (ROOT/'experiments/artifact_inventory.json').write_text(json.dumps(dict(timestamp=datetime.now(timezone.utc).isoformat(),scope='Preserved binary evidence not tracked in Git; remains on server',files=files),indent=2))
    result=dict(timestamp=datetime.now(timezone.utc).isoformat(),frozen_files=44,ledger_rows=len(rows),required_files=len(expected),binary_artifacts=len(files),binary_bytes=sum(r['bytes']for r in files),render_fields_checked=images,tests='22 passed in original and clean isolated environments',heldout_geometry=dict(samples=hg['samples'],reliable=hg['reliable'],unreliable=hg['unreliable']),status='DELIVERY_VERIFIED_WITH_DOCUMENTED_LIMITATIONS')
    (ROOT/'experiments/delivery_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
