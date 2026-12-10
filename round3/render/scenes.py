"""Fresh deterministic composition inputs; old scenes remain immutable."""
import numpy as np
from round2.render.scenes import sequence as inherited_sequence

def angle(seed):return float(np.random.default_rng(seed+17).uniform(-np.pi,np.pi))

def sequence(family,seed,n=1000):
    st=inherited_sequence(family,seed,n)
    if family=='near_axis':
        t=angle(seed);Q=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        st=[dict(a=(Q@np.array(s['a'])).tolist(),b=(Q@np.array(s['b'])).tolist(),eps=s['eps']) for s in st]
    return st

def points(seed=202612109,family=None,path_seed=None):
    rng=np.random.default_rng(seed)
    p=np.r_[rng.uniform(-5,5,(1024,2)),rng.uniform(-.6,.6,(2048,2)),np.c_[rng.uniform(-.2,.2,1024),rng.choice([-1,1],1024)*10**rng.uniform(-12,-2,1024)]]
    if family=='near_axis':
        t=angle(path_seed);Q=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]);p=p@Q.T
    return p.astype('f4')

def inverse(strokes):return [dict(a=s['b'],b=s['a'],eps=s['eps']) for s in reversed(strokes)]
