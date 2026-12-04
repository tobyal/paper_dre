"""Windowed SSIM supplement, distinct from the initial global SSIM statistic."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from round2 import ROOT

def ssim(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    filt=lambda x:gaussian_filter(x,sigma=(1.5,1.5,0),truncate=3.5,mode='reflect')
    u=filt(a);v=filt(b);aa=filt(a*a)-u*u;bb=filt(b*b)-v*v;ab=filt(a*b)-u*v
    val=((2*u*v+.01**2)*(2*ab+.03**2))/((u*u+v*v+.01**2)*(aa+bb+.03**2))
    return float(val[5:-5,5:-5].mean())

def main():
    rows=[]
    for path in (ROOT/'outputs/images').glob('*/fields.npz'):
        metrics=path.parent/'metrics.json'
        if not metrics.exists():continue
        m=json.loads(metrics.read_text());suffix=f'{m["width"]}x{m["height"]}-{m["spp"]}spp';rgb=np.load(path)['rgb']
        for target in ['official_mask','original_unmasked']:
            ref=ROOT/'outputs/images'/f'{m["scene"]}-{target}-{suffix}'/'fields.npz'
            if ref.exists():rows.append(dict(scene=m['scene'],method=m['method'],width=m['width'],height=m['height'],spp=m['spp'],comparison='behavior versus '+target,windowed_ssim=ssim(rgb,np.load(ref)['rgb'])))
    for path in (ROOT/'outputs/images').glob('independent-*/raw.npz'):
        z=np.load(path);rows.append(dict(artifact=str(path.relative_to(ROOT)),comparison='solver versus independent DOP853',windowed_ssim=ssim(z['candidate'],z['reference'])))
    (ROOT/'experiments/windowed_ssim.json').write_text(json.dumps(dict(protocol='Wang et al. 2004 SSIM formula; 11x11 Gaussian sigma=1.5, population covariance, L=1, K1=.01, K2=.03; mean over RGB channels and valid interior. Linear RGB, no additional downsampling.',source='https://ece.uwaterloo.ca/~z70wang/publications/ssim.html',rows=rows),indent=2))

if __name__=='__main__':main()
