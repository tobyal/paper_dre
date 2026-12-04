"""Reuses the exact Round 1 scene definitions; new sequence seeds are independent."""
import numpy as np
from mixwell.render.__main__ import scenes as inherited_scenes,scene_code

SEQUENCE_SEEDS=[202612046,202612047,202612048]
FAMILIES=['sparse','cluster','cross','overlap','reversal','near_axis']

def sequence(family,seed,n=1000):
    rng=np.random.default_rng(seed);out=[]
    for i in range(n):
        center=rng.uniform(-1,1,2);angle=rng.uniform(-np.pi,np.pi);L=rng.uniform(.08,.3);eps=.025
        if family=='sparse':center=rng.uniform(-4,4,2)
        if family=='cluster':center*=.2
        if family=='cross':center*=.03;angle=(i%2)*np.pi/2;L=.5
        if family=='overlap':center*=.04;angle=.2*rng.normal();L=.3
        if family=='near_axis':center=np.array([0.,1e-6*(i%3-1)]);angle=0;L=.3
        e=np.array([np.cos(angle),np.sin(angle)]);a=center-e*L/2;b=center+e*L/2
        if family=='reversal' and i%2:
            prev=out[-1];a=np.array(prev['b']);b=np.array(prev['a']);eps=prev['eps']
        out.append(dict(a=a.tolist(),b=b.tolist(),eps=eps))
    return out

def fixed_config():
    return dict(inherited=inherited_scenes(),families=FAMILIES,seeds=SEQUENCE_SEEDS,lengths=[20,100,500,1000],reference_point_levels=[100,1000,4096],sequence_domain=[-5,5,-5,5],render=dict(quick=[256,4],standard=[512,4,16],final=[1920,1080,16],crop_spp=[64,256,1024]),infinite_semantics='original rdLine1DS/nonpareil/gelgit unchanged; only finite rdSegment replaced')
