import json
import numpy as np
from round2 import ROOT
from round2.kernels.spec import spec
from round2.render.runner import Renderer

def comparison(a,b):
    mse=float(np.mean((a[:,:,:3]-b[:,:,:3])**2));psnr=float('inf') if mse==0 else -10*np.log10(mse)
    # Global SSIM statistic explicitly labelled; no claim this is windowed SSIM.
    x=a[:,:,:3].ravel().astype(float);y=b[:,:,:3].ravel().astype(float);mx=x.mean();my=y.mean();vx=x.var();vy=y.var();cov=np.mean((x-mx)*(y-my))
    ssim=(2*mx*my+.01**2)*(2*cov+.03**2)/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    return dict(mse=mse,psnr=psnr,global_ssim=float(ssim))

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];r=Renderer();rows=[]
    methods=[('official_mask',None),('original_unmasked',None),('quintic',spec()),('best',best)]
    robust=json.loads((ROOT/'experiments/precision.json').read_text())['provisional_robust_kernel']
    if robust:methods.append(('best_robust',robust))
    for scene in ['single','cross','nonpareil','birdwing','random20','random100','zoom']:
        for res,spp in [(256,4),(512,4),(512,16)]:
            arrays={}
            for method,s in methods:
                m,rgb,field=r.render(scene,method,s,res,res,spp);rows.append(m);arrays[method]=rgb
                print(scene,res,spp,method,m['device_ms'],flush=True)
            for row in rows[-len(methods):]:row['behavior_vs_original_unmasked']=comparison(arrays[row['method']],arrays['original_unmasked']);row['behavior_vs_official_mask']=comparison(arrays[row['method']],arrays['official_mask'])
            (ROOT/'experiments/images.json').write_text(json.dumps(rows,indent=2))
    for scene in ['birdwing','single','zoom']:
        for method,s in methods:
            m,_,_=r.render(scene,method,s,1920,1080,16);rows.append(m);print('final',scene,method,m['device_ms'],flush=True)
    # Sampling convergence uses identical model and increasingly dense fixed lattice.
    for scene in ['single_crop','birdwing_crop']:
        for method,s in [('quintic',spec()),('best',best)]:
            prev=None
            for spp in [64,256,1024]:
                m,rgb,field=r.render(scene,method,s,64,64,spp)
                if prev is not None:m['sampling_difference_previous']=comparison(rgb,prev)
                m['reference_kind']='sampling convergence only; not independent solver truth';rows.append(m);prev=rgb
    (ROOT/'experiments/images.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
