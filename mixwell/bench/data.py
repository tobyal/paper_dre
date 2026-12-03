import hashlib,json
from pathlib import Path
import numpy as np
import yaml
from mixwell import ROOT

def generate(split="development",config="configs/benchmark.yaml"):
    cfg=yaml.safe_load((ROOT/config).read_text());seed=cfg["seeds"][split];rng=np.random.default_rng(seed)
    held=split=="heldout";lengths=cfg["heldout_lengths"] if held else cfg["lengths"]
    n=cfg["heldout_per_group_length"] if held else cfg["standard_per_group_length"]
    cases=[];groups=[];ells=[];local_index=[]
    for L in lengths:
        for group in cfg["groups"]:
            p=np.column_stack((rng.uniform(-2,L+2,n),rng.uniform(-2,2,n)))
            eps=np.ones(n);a=np.tile([L,0.],(n,1));b=np.zeros((n,2))
            if group=="G1":
                angle=rng.uniform(0,2*np.pi,n);r=10**rng.uniform(-8,np.log10(2),n)
                p=np.column_stack((np.cos(angle)*r,np.sin(angle)*r));p[:,0]+=rng.choice([0,L/2,L],n)
                p[:3]=[[0,0],[L,0],[L/2,0]]
            elif group=="G2":
                y=np.array([0]+[s*10.**k for k in range(-8,1) for s in [-1,1]])
                p[:,1]=np.resize(y,n);p[:6,0]=[-2,-.1,0,L/2,L,L+2]
            elif group=="G3":
                d=np.resize([4.9,5,5.1,6,7.5,9.9,10,10.1],n)
                p[:,0]=rng.uniform(0,L,n);p[:,1]=d*rng.choice([-1,1],n)
                angle=rng.uniform(-np.pi/2,np.pi/2,n//2)
                p[:n//2,0]=L+d[:n//2]*np.cos(angle);p[:n//2,1]=d[:n//2]*np.sin(angle)
            elif group=="G4":
                p[:,1]=10**rng.uniform(1,2,n)*rng.choice([-1,1],n)
            elif group=="G5":
                angles=np.resize([0,np.pi/7,np.pi/2,np.pi],n);eps=np.resize([1e-3,1,1e3],n)
                shifts=rng.uniform(-3,3,(n,2))*eps[:,None]
                cos=np.cos(angles);sin=np.sin(angles)
                p=np.column_stack((cos*p[:,0]-sin*p[:,1],sin*p[:,0]+cos*p[:,1]))*eps[:,None]+shifts
                a=np.column_stack((cos*L,sin*L))*eps[:,None]+shifts;b=shifts
            c=np.column_stack((p,eps,np.zeros(n),a,b)).astype(np.float32)
            cases.append(c);groups.extend([group]*n);ells.extend([L]*n);local_index.extend(range(n))
    c=np.concatenate(cases);g=np.array(groups);l=np.array(ells);index=np.array(local_index)
    masked=c.copy();masked[:,3]=1
    c=np.concatenate((c,masked));g=np.tile(g,2);l=np.tile(l,2);index=np.tile(index,2)
    path=ROOT/f"data/cases/{split}.npz";path.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,cases=c,group=g,ell=l,local_index=index,case_id=np.arange(len(c)),seed=seed)
    meta=dict(seed=seed,count=len(c),dtype=str(c.dtype),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2));return meta

def load(split="development",suite="standard"):
    z=np.load(ROOT/f"data/cases/{split}.npz");mask=np.ones(len(z["cases"]),dtype=bool)
    cfg=yaml.safe_load((ROOT/"configs/benchmark.yaml").read_text())
    if suite in ["smoke","quick"]:mask=z["local_index"]<cfg[suite+"_per_group_length"]
    return {k:z[k][mask] for k in ["cases","group","ell","case_id"]},mask
