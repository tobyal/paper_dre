"""Prespecified follow-up on a third disjoint set of path realizations."""
import argparse
import hashlib
import json
import subprocess
import time
import numpy as np
from open_mixing import ROOT
from open_mixing.experiment import FullScan, image_error, save_image
from open_mixing.pipeline import Pipeline, RenderJob
from open_mixing.fused import FusedJob, shader_source

SEEDS={'pilot':(202612121,202612122,202612123),'confirm':(202612151,202612152,202612153)}
MODES=('official_full','staged_grid64','fused_scan','fused_grid64')
DOMAIN=(-1.,1.,-1.,1.)


def inputs(family,seed):
    rng=np.random.default_rng(seed)
    count={'sparse':1024,'dense':275,'ribbons':192}[family]
    out=np.zeros((count,8),'f4')
    if family=='ribbons':
        t=np.arange(count)*np.pi/27+rng.uniform(0,1)
        out[:,:2]=np.c_[np.cos(t)*.66,np.sin(t*1.51)*.57]
        out[:,2:4]=np.c_[np.cos(t+.17)*.66,np.sin((t+.17)*1.51)*.57]
        out[:,4]=rng.uniform(.008,.016,count)
    else:
        r=.36 if family=='dense' else 1.4
        a=rng.uniform(-r,r,(count,2))
        out[:,:4]=np.column_stack((a,a+rng.uniform(-.28,.28,(count,2))))
        out[:,4]=rng.uniform(.009,.032,count) if family=='dense' else rng.uniform(.002,.011,count)
    return out,{'sparse':2,'dense':1,'ribbons':0}[family]


def run(gpu,st,color,shape,spp,name,seed):
    variants={'official_full':(FullScan,'scan'),'staged_grid64':(RenderJob,'grid64'),
              'fused_scan':(FusedJob,'scan'),'fused_grid64':(FusedJob,'grid64')}
    jobs={}
    cold={}
    for tag,(cls,mode) in variants.items():
        t=time.perf_counter()
        args=(gpu,st,color,shape,DOMAIN)
        jobs[tag]=cls(*args,mode) if cls is FusedJob else cls(*args,'official',mode)
        cold[tag]=time.perf_counter()-t
    samples={tag:[] for tag in variants}
    rgb={}
    rng=np.random.default_rng(202612118)
    for i in range(7):
        for tag in rng.permutation(list(variants)):
            im,result=jobs[tag].advance(spp,restart=True)
            rgb[tag]=im
            if i>=2:samples[tag].append(result)
    rows=[]
    output=ROOT/'outputs'/f'fused-{name}-{seed}-{shape[0]}x{shape[1]}-{spp}spp'
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(ROOT/'data'/f'fused-{name}-{seed}.npz',strokes=st,color=color)
    for tag,j in jobs.items():
        quality=image_error(rgb[tag],rgb['official_full'])
        median=float(np.median([r['end_ms'] for r in samples[tag]]))
        rows.append(dict(mode=tag,family=name,seed=seed,width=shape[0],height=shape[1],spp=spp,
                         median_ms=median,samples=samples[tag],cold_seconds=cold[tag],index_build_seconds=j.index_seconds,index_bytes=j.index_bytes,
                         pixel_error=quality,exact=bool(np.array_equal(rgb[tag],rgb['official_full'])),
                         finite=bool(np.isfinite(rgb[tag]).all())))
        save_image(output/f'{tag}.png',rgb[tag])
        j.close()
        print(name,seed,shape,spp,tag,round(median,4),quality,flush=True)
    np.savez_compressed(output/'fields.npz',**rgb)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=SEEDS)
    split=p.parse_args().split
    lock_path=ROOT/'experiments/fused_lock.json'
    gpu=Pipeline()
    rows=[]
    hashes={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in ['fused.py','fused_experiment.py','pipeline.py','index.py','scenes.py']}
    if split=='confirm':
        lock=json.loads(lock_path.read_text())
        assert lock['files']==hashes
        subprocess.run(['git','cat-file','-e','HEAD:open_mixing/experiments/fused_lock.json'],check=True)
    for family,seed in zip(['sparse','dense','ribbons'],SEEDS[split]):
        st,color=inputs(family,seed)
        for shape,spp in ([((384,256),1),((384,256),4)] if family!='sparse' or split=='pilot' else [((384,256),1),((1920,1080),4)]):
            rows.extend(run(gpu,st,color,shape,spp,family,seed))
            (ROOT/'experiments'/f'fused_{split}.json').write_text(json.dumps(rows,indent=2))
    if split=='pilot':
        score={mode:float(np.exp(np.mean(np.log([r['median_ms'] for r in rows if r['mode']==mode])))) for mode in MODES}
        selected=min((mode for mode in MODES if all(r['exact'] and r['finite'] for r in rows if r['mode']==mode)),key=score.get)
        lock_path.write_text(json.dumps(dict(files=hashes,shader_sha256=hashlib.sha256(shader_source().encode()).hexdigest(),selected=selected,score_ms=score),indent=2))
        subprocess.run(['git','add','open_mixing/experiments/fused_lock.json'],check=True)
        subprocess.run(['git','commit','-m','Lock fused rendering choice before new path seeds'],check=True)


if __name__=='__main__':
    main()
