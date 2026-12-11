"""Paired timing and image/field validation, with a committed holdout lock."""
import argparse
import hashlib
import json
import subprocess
import time
import numpy as np
from PIL import Image
from open_mixing import ROOT
from open_mixing.pipeline import Pipeline, RenderJob
from open_mixing.scenes import VIEWS, scene
from open_mixing.quality import image_error
from round3.bench.metrics import distribution

CFG = json.loads((ROOT/'protocol.json').read_text())
VARIANTS = ['scan','block','grid32','grid64']


class FullScan(RenderJob):
    """Strong single-dispatch-per-sample control using the official library."""
    def advect(self,n,debug=0):
        self.dispatch('advect',n,start_group=0,end_group=self.groups,groups=self.groups,
                      strokes=len(self.strokes),mode=0,side=1,origin=(0,0),scale=1.,debug_visits=debug)


def save_image(path,rgb):
    c = np.clip(np.nan_to_num(rgb,nan=0.),0,1)
    c = np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
    Image.fromarray(np.uint8(255*c+.5)).save(path)


def paths(name, model, label):
    job_path = ROOT/'outputs'/f'{name}-{model}-{label}'
    job_path.mkdir(parents=True,exist_ok=True)
    return job_path


def interface_density(rgb):
    # Local colour jumps measure transported source interfaces and high
    # frequencies, not absolute physical quality or an area estimate.
    gx = np.mean(abs(np.diff(rgb,axis=1)))
    gy = np.mean(abs(np.diff(rgb,axis=0)))
    return float(gx+gy)


def capacity(gpu, name, width, height, samples, model, modes, view, timings=True):
    strokes, kind = scene(name)
    domain = VIEWS[view]
    key = f'{name}-{view}-{width}x{height}-{samples}spp'
    np.savez_compressed(ROOT/'data'/f'{name}.npz', strokes=strokes, color=kind)
    jobs = {}
    init_times = {}
    for mode in modes:
        t = time.perf_counter()
        cls = FullScan if mode=='official_full' else RenderJob
        jobs[mode] = cls(gpu,strokes,kind,(width,height),domain,model,'scan' if mode=='official_full' else mode)
        init_times[mode] = time.perf_counter()-t
    rng = np.random.default_rng(202612111)
    passes = CFG['timing']['warmups']+CFG['timing']['repeats'] if timings else 1
    runs = {mode:[] for mode in modes}
    images = {}
    for i in range(passes):
        for mode in rng.permutation(modes):
            rgb, meta = jobs[mode].advance(samples,restart=True)
            if i>=CFG['timing']['warmups'] or not timings:
                runs[mode].append(meta)
            images[mode] = rgb
    p = rng.uniform([domain[0],domain[2]],[domain[1],domain[3]],(min(4096,width*height-1),2)).astype('f4')
    raw = dict(points=p, strokes=strokes)
    scan = modes.index('scan') if 'scan' in modes else 0
    control = modes[scan]
    truth, baseline_visits = jobs[control].map(p)
    rows = []
    for mode,job in jobs.items():
        out, visits = job.map(p)
        rgb = images[mode]
        valid_map = np.isfinite(out).all() and np.isfinite(truth).all()
        map_delta = float(np.max(abs(out-truth))) if valid_map else None
        invalid = int(np.sum(~np.isfinite(out).all(axis=1)))
        row = dict(scene=name, view=view, width=width, height=height, spp=samples, strokes=len(strokes),
                   model=model, mode=mode, cold_setup_seconds=init_times[mode], index_build_seconds=job.index_seconds,
                   index_bytes=job.index_bytes, device_buffer_bytes=job.device_buffer_bytes,
                   runs=runs[mode], median_ms=float(np.median([x['end_ms'] for x in runs[mode]])),
                   map_max_component_delta=map_delta, map_invalid=invalid,
                   visits_mean=float(visits.mean()), baseline_visits_mean=float(baseline_visits.mean()),
                   image= image_error(rgb,images[control]) if np.isfinite(rgb).all() and np.isfinite(images[control]).all() else None,
                   interface_density=interface_density(rgb) if np.isfinite(rgb).all() else None,
                   equivalent=bool(valid_map and map_delta==0 and np.array_equal(rgb,images[control]) and all(x['finite'] for x in runs[mode])))
        rows.append(row)
        path = paths(key,model,mode)
        save_image(path/'image.png',rgb)
        np.savez_compressed(path/'fields.npz',rgb=rgb,points=p,mapped=out,visits=visits)
        raw[mode+'_mapped'] = out
        raw[mode+'_visits'] = visits
        raw[mode+'_color_probe'] = rgb[::max(1,height//32),::max(1,width//32)]
        job.close()
        print(name,view,model,mode,samples,round(row['median_ms'],3),row['equivalent'],round(row['visits_mean'],2),flush=True)
    np.savez_compressed(ROOT/'experiments'/f'{key}-{model}.npz',**raw)
    return rows


def progressive(gpu, mode, name='curve'):
    strokes,kind=scene(name)
    shape=(192,128)
    job=RenderJob(gpu,strokes,kind,shape,VIEWS['crop'],'official',mode)
    stages={}
    records=[]
    for n in [1,4,16,64,256]:
        rgb, meta=job.advance(n)
        records.append(dict(spp=n,**meta))
        stages[n]=rgb
    job.close()
    control=FullScan(gpu,strokes,kind,shape,VIEWS['crop'],'official','scan')
    path=paths(name,'official','progressive')
    for row in records:
        n=row['spp']
        rgb,_=control.advance(n,restart=True)
        row['identical_to_restart']=bool(np.array_equal(stages[n],rgb))
        row['sampling_difference_to_256']=image_error(stages[n],stages[256])
        save_image(path/f'{n}spp.png',stages[n])
    np.savez_compressed(path/'progression.npz',**{f'spp{n}':a for n,a in stages.items()})
    control.close()
    return records


def make_lock(rows):
    scores = {}
    for mode in VARIANTS:
        matches = [r for r in rows if r['mode']==mode and r['model']=='official']
        scores[mode] = dict(passed=bool(matches) and all(r['equivalent'] for r in matches),
                            geometric_mean_ms=float(np.exp(np.mean(np.log([r['median_ms'] for r in matches])))))
    chosen = min((mode for mode in scores if scores[mode]['passed']),key=lambda mode:scores[mode]['geometric_mean_ms'])
    frozen = ['protocol.json','scenes.py','pipeline.py','index.py','quality.py','reference.py','dipole.glsl','experiment.py']
    lock = dict(chosen=chosen, scores=scores, data_policy='One global index variant from the five development scenes; no selection from heldout.',
                files={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in frozen})
    (ROOT/'experiments/selection.json').write_text(json.dumps(lock,indent=2))
    return lock


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','development','heldout'])
    args=parser.parse_args()
    stage=args.stage
    gpu=Pipeline()
    rows=[]
    out=ROOT/'experiments'/f'{stage}.json'
    def save():
        out.write_text(json.dumps(rows,indent=2))
    if stage=='smoke':
        rows.extend(capacity(gpu,'curve',64,48,4,'official',VARIANTS+['official_full'],'overview',False))
        rows.extend(capacity(gpu,'curve',64,48,4,'dipole',['scan','grid32'],'overview',False))
        rows.extend(capacity(gpu,'curve',64,48,4,'world64',['scan','grid32'],'overview',False))
        assert all(r['equivalent'] for r in rows),rows
        save()
    elif stage=='development':
        for name in CFG['development']:
            rows.extend(capacity(gpu,name,384,256,4,'official',VARIANTS+['official_full'],'overview'));save()
        lock=make_lock(rows)
        chosen=lock['chosen']
        for name in CFG['development']:
            modes=list(dict.fromkeys(['scan',chosen]))
            for model in ['mixed','dipole']:
                rows.extend(capacity(gpu,name,384,256,4,model,modes,'overview'));save()
        rows.extend(capacity(gpu,'single',384,256,4,'world64',list(dict.fromkeys(['scan',chosen])),'overview'));save()
        p = progressive(gpu,chosen)
        (ROOT/'experiments/progressive.json').write_text(json.dumps(p,indent=2))
        subprocess.run(['git','add','open_mixing/experiments/selection.json'],check=True)
        subprocess.run(['git','commit','-m','Lock the spatial index using only development results'],check=True)
    else:
        lock=json.loads((ROOT/'experiments/selection.json').read_text())
        for name,h in lock['files'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
        subprocess.run(['git','cat-file','-e','HEAD:open_mixing/experiments/selection.json'],check=True)
        chosen=lock['chosen']
        for name in CFG['heldout']:
            for w,h,spp,view in [(384,256,1,'overview'),(384,256,4,'crop')]:
                rows.extend(capacity(gpu,name,w,h,spp,'official',list(dict.fromkeys(['scan',chosen,'official_full'])),view));save()
        rows.extend(capacity(gpu,'heldout_sparse',1920,1080,4,'official',list(dict.fromkeys(['scan',chosen,'official_full'])),'overview'));save()
        for model in ['mixed','dipole']:
            rows.extend(capacity(gpu,'heldout_curve',384,256,4,model,list(dict.fromkeys(['scan',chosen])),'crop'));save()


if __name__=='__main__':
    main()
