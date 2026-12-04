import json,time
import numpy as np
from round2 import ROOT
from round2.render.runner import SequenceGPU
from round2.render.scenes import sequence
from round2.scripts.sequences import inverse
from round2.bench.metrics import distribution
from round2.bench.reference_cache import reference
from round2.scripts.reference_images import colors
from round2.scripts.images import comparison
from round2.gpu.runner import GPU

def main():
    while not (ROOT/'experiments/precision.json').exists():time.sleep(10)
    s=json.loads((ROOT/'experiments/precision.json').read_text())['provisional_robust_kernel']
    if not s:(ROOT/'experiments/precision_artifacts.json').write_text(json.dumps({'status':'REJECTED_QUICK'}));return
    gpu=SequenceGPU();old=json.loads((ROOT/'experiments/sequences.json').read_text());rows=[]
    for row in old:
        if row['method']!='best':continue
        key=f'{row["family"]}-{row["seed"]}-{row["count"]}-best';z=np.load(ROOT/'outputs/metrics/sequences'/(key+'.npz'));p=z['points'];st=sequence(row['family'],row['seed'],row['count']);mapped=gpu.run(p,st,'best_robust',s);back=gpu.run(mapped,inverse(st),'best_robust',s)
        out=dict(family=row['family'],seed=row['seed'],count=row['count'],method='best_robust',kernel=s,n=len(p),reverse=distribution(np.linalg.norm(back-p,axis=1)),reference=None)
        if 'reference' in z:out['reference']=dict(n=len(z['ref_ids']),error=distribution(np.linalg.norm(mapped[z['ref_ids']]-z['reference'],axis=1)),kind='same physical model; independent references reused from original Bernstein experiment')
        rows.append(out);np.savez_compressed(ROOT/'outputs/metrics/sequences'/(key.replace('-best','-best_robust')+'.npz'),points=p,mapped=mapped,back=back)
    (ROOT/'experiments/precision_sequences.json').write_text(json.dumps(rows,indent=2));print('robust sequences complete',flush=True)
    while True:
        try:ready=len(json.loads((ROOT/'experiments/reference_images.json').read_text()))==6
        except (FileNotFoundError,json.JSONDecodeError):ready=False
        if ready:break
        time.sleep(10)
    base=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];g=GPU(gpu.ctx);res=16;images=[]
    for spp in [64,256,1024]:
        side=int(np.sqrt(spp));points=[]
        for sample in range(spp):
            ox=(sample%side+.5)/side;oy=(sample//side+.5)/side;x=-.15+(np.arange(res)+ox)/res*.3;y=.15-(np.arange(res)+oy)/res*.3;X,Y=np.meshgrid(x,y);points.append(np.c_[X.ravel(),Y.ravel()])
        p=np.vstack(points).astype('f4');c=np.zeros((len(p),8),'f4');c[:,:2]=p;c[:,2]=.1;c[:,4]=-.7;c[:,6]=.7
        ref,meta=reference(c,base);actual=g.run(c,s)[:,:2];r=colors(p+ref).reshape(spp,res,res,3).mean(axis=0);a=colors(p+actual).reshape(spp,res,res,3).mean(axis=0)
        images.append(dict(spp=spp,res=res,reference=meta,actual_gpu=True,solver_image_comparison=comparison(a,r),position_error=distribution(np.linalg.norm(actual-ref,axis=1)/.1)))
    (ROOT/'experiments/precision_artifacts.json').write_text(json.dumps(dict(images=images),indent=2));print('robust reference crops complete',flush=True)

if __name__=='__main__':main()
