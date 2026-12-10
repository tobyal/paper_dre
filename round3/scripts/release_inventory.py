"""Hash retained scientific artifacts and every staged Round 3 delivery file."""
import hashlib,json,subprocess
from pathlib import Path
from round3 import ROOT

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    assert (ROOT/'experiments/final_complete.json').exists();assert (ROOT/'experiments/clean_reproduction.json').exists()
    rows=[]
    for folder in [ROOT/'data/cache',ROOT/'outputs',ROOT/'archive',ROOT/'experiments']:
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.name!='artifact_inventory.json':rows.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path)))
    inventory=ROOT/'experiments/artifact_inventory.json';inventory.write_text(json.dumps(dict(scope='Round3 reference caches and numerical/visual output artifacts; build binaries and detached worktree excluded',count=len(rows),total_bytes=sum(r['bytes'] for r in rows),files=rows),indent=2))
    subprocess.run(['git','add','round3/experiments/artifact_inventory.json'],cwd=ROOT.parent,check=True)
    names=subprocess.check_output(['git','ls-files','round3'],cwd=ROOT.parent,text=True).splitlines();files={p:sha(ROOT.parent/p) for p in names if p!='round3/configs/release_manifest.json'}
    (ROOT/'configs/release_manifest.json').write_text(json.dumps(dict(scope='All staged/tracked Round3 delivery files except this self-referential manifest',files=files),indent=2));print(json.dumps(dict(artifacts=len(rows),bytes=sum(r['bytes'] for r in rows),release_files=len(files))))

if __name__=='__main__':main()
