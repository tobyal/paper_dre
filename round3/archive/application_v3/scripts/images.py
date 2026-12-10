"""Full GPU scenes and actual GPU displacement on independent reference crops."""
import hashlib,json,inspect
import numpy as np
from PIL import Image
from round3 import ROOT
from round3.configs.methods import method
from round3.bench.decisions import provisional,gate
from round3.render.runner import Renderer
from round3.gpu.runner import GPU
from round3.bench.metrics import distribution
from round2 import ROOT as R2
from round2.scripts.images import comparison
from round2.scripts.reference_images import colors
from round2.bench.cases import body as old_body,data_id
from round3.bench.cases import body
from round2.reference.ode import flow as old_flow
from round3.reference.ode import flow

def crops():
    # Reuse only immutable independent references for the identical continuous
    # model and exact same input bytes. The candidate is freshly run on the GPU.
    assert inspect.getsource(flow)==inspect.getsource(old_flow)
    chosen=provisional();g=GPU();rows=[]
    prior=json.loads((R2/'experiments/reference_images.json').read_text())
    methods=[('mixed',method(),.1,3),('selected',chosen['kernel'],chosen['alpha'],chosen['events']),('bernstein_mixed',method('mixed','bernstein'),.05,3)]
    for label,s,a,e in methods:
        physical={k:v for k,v in s.items() if k in ['family','rc','r0','a']}
        prev=None
        for spp in [64,256,1024]:
            res=16;side=int(np.sqrt(spp));coords=[]
            for sample in range(spp):
                ox=(sample%side+.5)/side;oy=(sample//side+.5)/side;x=-.15+(np.arange(res)+ox)/res*.3;y=.15-(np.arange(res)+oy)/res*.3;X,Y=np.meshgrid(x,y);coords.append(np.c_[X.ravel(),Y.ravel()])
            p=np.vstack(coords).astype('f4');c=np.zeros((len(p),8),'f4');c[:,:2]=p;c[:,2]=.1;c[:,4]=-.7;c[:,6]=.7
            key=hashlib.sha256((data_id(c)+json.dumps(physical,sort_keys=True)+str(False)+str(0.)+(R2/'reference/ode.py').read_text()).encode()).hexdigest()
            old=next(r for r in prior if r['kernel']==physical and r['spp']==spp);assert old['reference']['key']==key
            cache=R2/'data/cache'/f'ref_{key}.npz';z=np.load(cache);ref=z['drift'];meta=json.loads(str(z['metadata']));assert not meta['invalid']
            for x,y in zip(body(c),old_body(c)):assert np.array_equal(x,y)
            out=g.run(c,s,a,e);dtype='f8' if s.get('io')=='float64' else 'f4';mapped=p.astype(dtype)+out[:,:2]
            r=colors(p+ref).reshape(spp,res,res,3).mean(axis=0);actual=colors(mapped).reshape(spp,res,res,3).mean(axis=0)
            row=dict(method=label,kernel=s,alpha=a,events=e,res=res,spp=spp,reference_origin=str(cache.relative_to(ROOT.parent)),reference_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),reference=meta,input_sha256=data_id(c),comparison=comparison(actual,r),position_error=distribution(np.linalg.norm(out[:,:2]-ref,axis=1)/c[:,2]),reference_kind='Independent scalar DOP853 at every identical sample, inherited frozen cache; actual GPU displacement, common analytic CPU grid-color evaluation; not full-frame independent truth')
            if prev is not None:row['reference_sampling_convergence']=comparison(r,prev)
            prev=r;path=ROOT/'outputs/images'/f'independent-{label}-{res}-{spp}';path.mkdir(parents=True,exist_ok=True)
            for name,im in [('reference',r),('candidate',actual)]:Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(path/f'{name}.png')
            np.savez_compressed(path/'raw.npz',reference=r,candidate=actual,error=np.linalg.norm(out[:,:2]-ref,axis=1)/c[:,2]);rows.append(row)
            (ROOT/'experiments/reference_images.json').write_text(json.dumps(rows,indent=2));print('crop',label,spp,row['comparison'],flush=True)

def main():
    assert (ROOT/'experiments/sequences_complete.json').exists();chosen=provisional();r=Renderer();rows=[]
    assert gate(method('mixed','bernstein'),.05,3)['passed']
    methods=[('official_mask',None,.1,2),('original_unmasked',None,.1,2),('mixed',method(),.1,3),('selected',chosen['kernel'],chosen['alpha'],chosen['events']),('bernstein_mixed',method('mixed','bernstein'),.05,3)]
    cfg=json.loads((ROOT/'configs/application.json').read_text())
    for scene in cfg['render_scenes']:
        for w,h,spp in cfg['render_sizes']:
            arrays={};batch=[]
            for label,s,a,e in methods:
                m,rgb,field=r.render(scene,label,s,w,h,spp,a,e);batch.append(m);arrays[label]=rgb;print(scene,w,spp,label,m['device_ms'],flush=True)
            for m in batch:
                m['behavior_vs_original_unmasked']=comparison(arrays[m['method']],arrays['original_unmasked']);m['behavior_vs_official_mask']=comparison(arrays[m['method']],arrays['official_mask'])
            rows.extend(batch);(ROOT/'experiments/images.json').write_text(json.dumps(rows,indent=2))
    for scene in ['single','zoom']:
        for label,s,a,e in methods:
            m,_,_=r.render(scene,label,s,1920,1080,16,a,e);rows.append(m);print('1080p',scene,label,m['device_ms'],flush=True)
            (ROOT/'experiments/images.json').write_text(json.dumps(rows,indent=2))
    r.ctx.release();crops();(ROOT/'experiments/images_complete.json').write_text('{"complete":true}')

if __name__=='__main__':main()
