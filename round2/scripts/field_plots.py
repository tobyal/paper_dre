"""Visualize measured fields without changing or rerunning the experiments."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from round2 import ROOT
from round2.kernels.spec import signature
from round2.bench.cases import body

def save(name):
    plt.tight_layout();plt.savefig(ROOT/'outputs/figures'/name,dpi=160);plt.close()

def main():
    selected=json.loads((ROOT/'experiments/final_selection.json').read_text())['kernel']
    folder=ROOT/'experiments/runs'/f'{signature(selected)}-a0.1-e2-s0-gpu-standard-validation'
    data=np.load(folder/'raw.npz');geo=np.load(folder/'geometry.npz');q,_,_,_=body(data['cases']);n=len(geo['trusted'])
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,points,values,title in [
        (axes[0],q,np.log10(np.maximum(data['error'],1e-9)),'Same-model position error, log10'),
        (axes[1],q[:n],np.log10(np.maximum(abs(geo['det'][1]-1),1e-9)),'Discrete area error, log10'),
        (axes[2],q[:n],np.log10(np.maximum(geo['singular_values'][:,0],1e-9)),'Discrete maximum stretch, log10')]:
        sc=ax.scatter(points[:,0],points[:,1],c=values,s=8,cmap='viridis');fig.colorbar(sc,ax=ax);ax.set(xlabel='Initial body x / eps',ylabel='Initial body y / eps',title=title,xlim=(-12,32),ylim=(-12,12))
    axes[1].scatter(q[:n][~geo['trusted'],0],q[:n][~geo['trusted'],1],marker='x',c='red',s=12,label='Excluded from trusted subset');axes[1].legend(fontsize=6)
    fig.suptitle(f'{selected["family"]}, fixed diagnostic selection, validation')
    save('error_area_stretch.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    refined=json.loads((ROOT/'experiments/conservation_refined.json').read_text())
    for ax,name in zip(axes,['quintic','wendland','bernstein']):
        a=np.load(ROOT/'outputs/fields'/f'adaptive-boundary-refined-{name}.npz')
        for key,style in [('initial','--'),('mapped','-')]:
            p=a[key];p=np.vstack([p,p[0]]);ax.plot(p[:,0],p[:,1],style,lw=.8,label=key)
        r=refined[name]['adaptive_boundary'][-1];ax.set(aspect='equal',title=f'{name}: {r["stop_reason"]}',xlabel='World x / eps',ylabel='World y / eps');ax.legend()
    save('adaptive_boundaries.png')
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for i,scene in enumerate(['single','random100']):
        base=ROOT/'outputs/images';a=np.load(base/f'{scene}-best_robust-512x512-16spp/fields.npz');b=np.load(base/f'{scene}-original_unmasked-512x512-16spp/fields.npz')
        axes[i,0].imshow(a['rgb']);axes[i,0].set_title(f'{scene}: Bernstein robust, linear RGB')
        err=np.sqrt(np.mean((a['rgb']-b['rgb'])**2,axis=-1));im=axes[i,1].imshow(err,cmap='magma',vmin=0,vmax=1);fig.colorbar(im,ax=axes[i,1]);axes[i,1].set_title('Behavior difference vs original, RGB RMS')
        delta=a['field'][:,:,:2]-b['field'][:,:,:2];im=axes[i,2].imshow(np.linalg.norm(delta,axis=-1),cmap='magma');fig.colorbar(im,ax=axes[i,2]);axes[i,2].set_title('Behavior difference, inverse coordinates')
        for ax in axes[i]:ax.axis('off')
    save('behavior_difference_fields.png')
    print('Measured error, area, stretch, boundary and behavior plots exported')

if __name__=='__main__':main()
