import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from mixwell import ROOT

def main():
    files=sorted((ROOT/'experiments/runs').glob('*baseline-*/metrics.json'))
    chosen={}
    for p in files:
        m=json.loads(p.read_text());a=m['args'];chosen[(a['backend'],a['dtype'])]=(p,m)
    out=ROOT/'outputs/figures';out.mkdir(exist_ok=True,parents=True)
    fig,ax=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for key,(p,m) in chosen.items():
        groups=m['groups'];lengths=sorted(set(float(k.split('/')[0])for k in groups))
        for group in ['G0','G1','G2']:
            values=[groups[f'{L:g}/{group}/mask0']['position']['p99']for L in lengths]
            ax[0].loglog(lengths,values,marker='.',label=f'{key[0]} {key[1]} {group}')
        z=np.load(p.parent/'outputs.npz');cs=z['cases'];steps=z['steps'];ell=np.linalg.norm(cs[:,4:6]-cs[:,6:8],axis=1)/cs[:,2]
        if key==('gpu','f32'):
            ax[1].scatter(ell,steps,s=2,alpha=.12);ax[1].set_xscale('log')
    ax[0].set(xlabel='Stroke length / radius',ylabel='P99 displacement error / radius',title='Official baseline, unmasked');ax[0].legend(fontsize=7,ncol=2)
    ax[1].set(xlabel='Stroke length / radius',ylabel='CPU-port midpoint steps',title='Step counts; not GPU warp profiling')
    fig.savefig(out/'baseline_error_steps.png',dpi=180);plt.close(fig)
    scene_names=['single','cross','nonpareil','birdwing','random20','random100']
    board=Image.new('RGB',(3*512,2*552),'white');draw=ImageDraw.Draw(board)
    for i,name in enumerate(scene_names):
        im=Image.open(ROOT/f'outputs/baseline/{name}-512-4spp/image.png').convert('RGB');x=(i%3)*512;y=(i//3)*552
        board.paste(im,(x,y+40));draw.text((x+12,y+12),name+' | official-library reconstruction',fill='black')
    board.save(out/'baseline_gallery.png')

if __name__=='__main__':main()
