"""Tiny independent reference crops; all supersamples use scalar DOP853."""
import json
import numpy as np
from PIL import Image
from round2 import ROOT
from round2.kernels.spec import spec
from round2.bench.reference_cache import reference
from round2.solvers.runtime import CPU
from round2.scripts.images import comparison

def colors(p):
    fract=p*5-np.floor(p*5);dist=np.minimum(abs(fract[:,0]-.5),abs(fract[:,1]-.5));v=(dist<.035).astype(float)
    return np.repeat(v[:,None],3,axis=1)

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];rows=[];res=16
    for name,s in [('quintic',spec()),('best',best)]:
        previous=None
        for spp in [64,256,1024]:
            side=int(np.sqrt(spp));coords=[]
            for sample in range(spp):
                ox=(sample%side+.5)/side;oy=(sample//side+.5)/side;x=-.15+(np.arange(res)+ox)/res*.3;y=.15-(np.arange(res)+oy)/res*.3;X,Y=np.meshgrid(x,y);coords.append(np.c_[X.ravel(),Y.ravel()])
            p=np.vstack(coords).astype('f4');c=np.zeros((len(p),8),'f4');c[:,:2]=p;c[:,2]=.1;c[:,4]=-.7;c[:,6]=.7
            ref,meta=reference(c,s,workers=32);actual=CPU(s,'float32').run(c,.1,2)[:,:2]
            r=colors(p+ref).reshape(spp,res,res,3).mean(axis=0);a=colors(p+actual).reshape(spp,res,res,3).mean(axis=0)
            row=dict(model=name,kernel=s,scene='single_crop',res=res,spp=spp,reference=meta,solver_image_comparison=comparison(a,r),reference_kind='independent scalar DOP853 for EVERY sample; float32 candidate is CPU compiled counterpart, GPU equivalence tested separately',position_error_p99=float(np.quantile(np.linalg.norm(actual-ref,axis=1)/.1,.99)))
            if previous is not None:row['sampling_convergence']=comparison(r,previous)
            previous=r;rows.append(row);path=ROOT/'outputs/images'/f'independent-{name}-{res}-{spp}';path.mkdir(parents=True,exist_ok=True);Image.fromarray(np.uint8(r*255+.5)).save(path/'reference.png');Image.fromarray(np.uint8(a*255+.5)).save(path/'candidate.png');np.savez_compressed(path/'raw.npz',reference=r,candidate=a)
            print(name,spp,row['solver_image_comparison'],flush=True);(ROOT/'experiments/reference_images.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
