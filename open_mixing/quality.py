"""Independent references for map accuracy, geometry, transport and image crops."""
import json
import numpy as np
from open_mixing import ROOT
from open_mixing.pipeline import Pipeline, RenderJob
from open_mixing.reference import dipole, analytic_color
from open_mixing.scenes import offsets, scene
from round3.bench.cases import mask
from round3.bench.metrics import distribution
from round3.bench.reference_cache import reference
from round3.configs.methods import method


def make_cases(points, stroke):
    c = np.zeros((len(points),8),'f4')
    c[:,:2] = points
    c[:,2] = stroke[4]
    c[:,4:] = stroke[:4]
    return c


def model_truth(p, stroke, model, tight=False):
    if model=='dipole':
        return dipole(p,stroke[:2],stroke[2:4],stroke[4]), {'algorithm':'Independent polar composition of exact swirl subflows'}
    s = dict(family='ideal',rc=10.,r0=5.) if model=='official' else method()
    c = make_cases(p,stroke)
    d,meta = reference(c,s,tight=tight,workers=16)
    if model=='official':
        d *= mask(c)[:,None]
    return p.astype(float)+d,meta


def image_error(a,b):
    mse = float(np.mean((a-b)**2))
    return dict(mse=mse, psnr=-10*np.log10(mse) if mse>0 else None,
                maximum=float(np.max(abs(a-b))))


def main():
    gpu = Pipeline()
    rng = np.random.default_rng(202612113)
    rows = []
    raw = {}
    levels = [.20,1.4,8.0,26.0]
    for j, length in enumerate(levels):
        radius = np.float32([.036,.024,.044,.021][j])
        angle = [-1.03,.59,1.18,-.78][j]
        e = np.array([np.cos(angle),np.sin(angle)])
        n = np.array([-e[1],e[0]])
        b = np.array([.062,-.052])
        a = b+radius*length*e
        st = np.array([*a,*b,radius,0,0,0],'f4')
        body = rng.uniform([-3,-5],[length+3,5],size=(384,2))
        body[128:192,1] = rng.choice([-1,1],64)*10**rng.uniform(-9,-2,64)
        body[192:256,1] = rng.choice([-1,1],64)*rng.uniform(9,11,64)
        body[256:320] = rng.uniform([-.25,-.25],[.25,.25],(64,2))
        body[320:] = rng.uniform([-40,-40],[40,40],(64,2))
        p = (b+radius*(body[:,0,None]*e+body[:,1,None]*n)).astype('f4')
        core = slice(256,320)
        ideal, _ = reference(make_cases(p,st),dict(family='ideal',rc=10.,r0=5.),workers=8)
        reference_drag = np.mean(ideal[core]@e)
        for model in ['official','mixed','world64','dipole']:
            a_job = RenderJob(gpu,st[None],0,(2048,1),(-1.,1.,-1.,1.),model,'scan')
            reverse = st.copy()
            reverse[:4] = st[[2,3,0,1]]
            b_job = RenderJob(gpu,reverse[None],0,(2048,1),(-1.,1.,-1.,1.),model,'scan')
            out,_ = a_job.map(p)
            back,_ = b_job.map(out)
            truth,meta = model_truth(p,st,model)
            regular = np.arange(128)[abs(body[:128,1])>.15]
            dets = []
            refdets = []
            # Two FD steps guard against an apparent area result that is only
            # a sampling artifact. A per-model reference validates the stencil.
            for step in [radius*.006,radius*.003]:
                v = p[regular]
                ex,ey = np.eye(2)*step
                probes = np.concatenate((v+ex,v-ex,v+ey,v-ey)).astype('f4')
                mapped,_ = a_job.map(probes)
                ref,_ = model_truth(probes,st,model)
                def determinants(values):
                    xp,xm,yp,ym = np.split(values.astype(float),4)
                    return np.linalg.det(np.stack([(xp-xm)/(2*step),(yp-ym)/(2*step)],axis=-1))
                dets.append(determinants(mapped))
                refdets.append(determinants(ref))
            qualified = np.isfinite(refdets).all(axis=0)&(abs(refdets[0]-refdets[1])<.005)
            folds = int(np.sum(np.isfinite(dets[-1][qualified])&(dets[-1][qualified]<=0)))
            row = dict(model=model,length_r=length,radius=float(radius),
                       position_over_r=distribution(np.linalg.norm(out-truth,axis=1)/radius),
                       near_axis=distribution(np.linalg.norm(out[128:192]-truth[128:192],axis=1)/radius),
                       inverse=distribution(np.linalg.norm(back-p,axis=1)),
                       area=distribution(abs(dets[-1][qualified]-1)),folds=folds,
                       area_reference=distribution(abs(refdets[-1][qualified]-1)),
                       qualified=int(qualified.sum()),excluded=int((~qualified).sum()),
                       core_drag_ratio=float(np.mean((out-p)[core]@e)/reference_drag), reference=meta)
            rows.append(row)
            raw[f'{model}_{j}_inputs'] = p
            raw[f'{model}_{j}_output'] = out
            raw[f'{model}_{j}_truth'] = truth
            raw[f'{model}_{j}_restored'] = back
            raw[f'{model}_{j}_jacobians'] = np.array(dets)
            raw[f'{model}_{j}_qualified'] = qualified
            print('single',model,length,row['core_drag_ratio'],row['area'].get('p99'),flush=True)
            a_job.close()
            b_job.close()
    np.savez_compressed(ROOT/'experiments/physical_arrays.npz',**raw)
    (ROOT/'experiments/physics.json').write_text(json.dumps(rows,indent=2))
    # 64 identical sampling positions per pixel for both GPU and independent
    # map, retaining positional errors even if discontinuous colors agree.
    w,h,spp = 24,16,64
    stroke = scene('single')[0][0]
    Y,X = np.indices((h,w))
    coords = []
    for ox,oy in offsets(spp):
        coords.append(np.column_stack(((X.ravel()+ox)/w*.54-.27,.13-(Y.ravel()+oy)/h*.26)))
    p = np.vstack(coords).astype('f4')
    results = []
    archive = dict(inputs=p)
    for model in ['official','mixed','world64','dipole']:
        job = RenderJob(gpu,stroke[None],0,(256,128),(-1.,1.,-1.,1.),model,'scan')
        gpu_map,_ = job.map(p)
        ref,meta = model_truth(p,stroke,model)
        ids = np.linspace(0,len(p)-1,128).astype(int)
        tight,m = model_truth(p[ids],stroke,model,tight=True)
        actual = analytic_color(gpu_map,0).reshape(spp,h,w,3).mean(axis=0)
        expected = analytic_color(ref,0).reshape(spp,h,w,3).mean(axis=0)
        row = dict(model=model, reference=meta, tightened=m, result=image_error(actual,expected),
                   position=distribution(np.linalg.norm(gpu_map-ref,axis=1)),
                   reference_convergence=distribution(np.linalg.norm(ref[ids]-tight,axis=1)))
        results.append(row)
        archive[model+'_actual'] = actual
        archive[model+'_reference'] = expected
        archive[model+'_position_error'] = np.linalg.norm(gpu_map-ref,axis=1)
        print('crop',model,row['result'],flush=True)
        job.close()
    np.savez_compressed(ROOT/'outputs/independent_crop.npz',**archive)
    (ROOT/'experiments/independent_crop.json').write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
