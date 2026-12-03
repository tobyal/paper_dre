import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,binary_erosion,distance_transform_edt
from mixwell import ROOT
from mixwell.render.__main__ import render,scenes
from mixwell.bench.metrics import distribution
from scripts.reference_scenes import point
from scripts.research_integrators import verify_frozen

def ssim(a,b):
    vals=[]
    for k in range(3):
        x=a[...,k];y=b[...,k];mx=gaussian_filter(x,1.5,truncate=3.3333);my=gaussian_filter(y,1.5,truncate=3.3333)
        vx=gaussian_filter(x*x,1.5,truncate=3.3333)-mx*mx;vy=gaussian_filter(y*y,1.5,truncate=3.3333)-my*my;cov=gaussian_filter(x*y,1.5,truncate=3.3333)-mx*my
        vals.append(np.mean(((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))))
    return float(np.mean(vals))

def main():
    verify_frozen();primary='bodyrk4_0.2';rows=[]
    (ROOT/'outputs/best/method.json').write_text(json.dumps(dict(method=primary,note='all images in this directory use this fixed finalist'),indent=2))
    for name in ['single','cross','nonpareil','birdwing','random20','random100','zoom']:
        timing=render(name,512,4,primary)
        base=np.load(ROOT/f'outputs/baseline/{name}-512-4spp/fields.npz');cand=np.load(ROOT/f'outputs/best/{name}-512-4spp/fields.npz')
        a=base['linear_rgb'];b=cand['linear_rgb'];diff=b-a;rmse=float(np.sqrt(np.mean(diff**2)));mae=float(np.mean(abs(diff)))
        maska=np.mean(a,axis=2)>.5;maskb=np.mean(b,axis=2)>.5;ba=maska^binary_erosion(maska);bb=maskb^binary_erosion(maskb)
        boundary=float((distance_transform_edt(~ba)[bb].mean()+distance_transform_edt(~bb)[ba].mean())/2)if ba.any()and bb.any()else None
        delta=np.linalg.norm(cand['first_sample_field'][...,:2]-base['first_sample_field'][...,:2],axis=-1)
        row=dict(scene=name,linear_rgb_mae=mae,linear_rgb_rmse=rmse,psnr_db=float(-20*np.log10(rmse))if rmse>0 else 'infinite',ssim=ssim(a,b),ssim_definition='RGB channel mean, gaussian sigma1.5 window11, C1=.01^2 C2=.03^2, range1',boundary_classification_error=float(np.mean(maska!=maskb)),symmetric_boundary_distance_pixels=boundary,coordinate_difference_vs_B0=distribution(delta.ravel()),candidate_timing=timing)
        rows.append(row)
        heat=np.minimum(np.linalg.norm(diff,axis=2)*10,1);Image.fromarray(np.uint8(np.stack((heat,np.zeros_like(heat),np.zeros_like(heat)),axis=-1)*255)).save(ROOT/f'outputs/best/{name}-512-4spp/color_difference_x10.png')
        (ROOT/'experiments/image_comparison.json').write_text(json.dumps(rows,indent=2));print('rendered',name,flush=True)
    for name in ['single','birdwing']:render(name,1080,16,primary,width=1920,height=1080)
    for name in ['single_crop','birdwing_crop']:
        for spp in [64,256]:render(name,128,spp,primary)
    # Independent DOP853 crop fields on fixed sample coordinates, not a candidate ground truth.
    records=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name,size in [('single',64),('cross',64),('birdwing',32),('random20',32),('random100',32)]:
            start=time.perf_counter();cfg=scenes()[name];xmin,xmax,ymin,ymax=cfg['domain'];lo=(512-size)//2;inds=np.arange(lo,lo+size)
            X,Y=np.meshgrid(xmin+(inds+.25)/512*(xmax-xmin),ymax-(inds+.25)/512*(ymax-ymin));p=np.column_stack((X.ravel(),Y.ravel())).astype(np.float32)
            ref=np.array(list(pool.map(point,((name,q)for q in p),chunksize=16))).reshape(size,size,2)
            baseline=np.load(ROOT/f'outputs/baseline/{name}-512-4spp/fields.npz')['first_sample_field'][lo:lo+size,lo:lo+size,:2]
            candidate=np.load(ROOT/f'outputs/best/{name}-512-4spp/fields.npz')['first_sample_field'][lo:lo+size,lo:lo+size,:2]
            eb=np.linalg.norm(baseline-ref,axis=-1);ec=np.linalg.norm(candidate-ref,axis=-1)
            out=ROOT/f'outputs/reference/{name}';out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'crop.npz',points=p,reference=ref,baseline=baseline,candidate=candidate,baseline_error=eb,candidate_error=ec)
            info=dict(scene=name,crop_size=size,base_pixel_offset=lo,sampling='first of fixed 4 spp, offsets .25,.25; identical quantized p and stroke parameters',source='DOP853 f64 finite strokes; published infinite-line series f64 for mixed patterns',units='world-coordinate error, no single eps normalization for composites',baseline_error=distribution(eb.ravel()),candidate_error=distribution(ec.ravel()),seconds=time.perf_counter()-start)
            records.append(info);(ROOT/'experiments/reference_crops.json').write_text(json.dumps(records,indent=2));print(json.dumps(info),flush=True)
    verify_frozen()

if __name__=='__main__':main()
