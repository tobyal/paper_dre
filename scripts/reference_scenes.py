"""Offline f64 scene reference: DOP853 finite strokes and published line fit."""
import numpy as np
from mixwell.reference.ode import reverse_drift,mask_weight
from mixwell.baseline.patterns import nonpareil,gelgit
from mixwell.render.__main__ import scenes

def segment(p,r,a,b):
    if mask_weight(p,r,np.asarray(a),np.asarray(b))==0:return np.zeros(2)
    return reverse_drift(p,r,a,b,masked=True,rtol=1e-12,atol=1e-24,max_step=.25)[0]

def wave(p,r,direction,L,A):
    p=np.asarray(p,dtype=float).copy();p0=p.copy();dire=np.asarray(direction,dtype=float);dire/=np.linalg.norm(dire);normal=np.array([-dire[1],dire[0]])
    x=p@dire;y=np.linalg.norm(p-x*dire);R=10*r+np.sqrt(A*A+L*L/16);disc=R*R-y*y
    if disc<=0:return np.zeros(2)
    H=L/2;rx=np.sqrt(disc);ir=int(np.ceil((x+rx)/H));il=int(np.floor((x-rx)/H))
    for i in range(ir,il-1,-1):
        si=-1 if abs(i)%2==0 else 1;qi=dire*H*i;a=qi-.5*H*dire+si*A*normal;b=qi+.5*H*dire-si*A*normal
        p+=segment(p,r,a,b)
    return p-p0

def wavecomb(p,r,direction,L,A,gap):
    dire=np.asarray(direction,dtype=float);dire/=np.linalg.norm(dire);normal=np.array([-dire[1],dire[0]]);y=p@normal
    dk=int(np.ceil((A+10*r)/gap));kp=int(np.floor(y/gap+.5));d=np.zeros(2)
    for k in range(kp-dk,kp+dk+1):d+=wave(p-k*gap*normal,r,dire,L,A)
    return d

def point(item):
    name,p=item;p=np.asarray(p,dtype=float).copy();cfg=scenes()[name]
    if 'strokes' in cfg:
        for s in reversed(cfg['strokes']):p+=segment(p,float(np.float32(s['eps'])),np.asarray(s['a'],np.float32).astype(float),np.asarray(s['b'],np.float32).astype(float))
        return p
    if cfg['pattern']=='birdwing':
        p+=wavecomb(p,float(np.float32(.035)),[-1,0],float(np.float32(.8)),float(np.float32(-.18)),float(np.float32(.6)));p+=wavecomb(p,float(np.float32(.035)),[1,0],float(np.float32(.8)),float(np.float32(.18)),float(np.float32(.6)))
    Q=np.array([[0,-1],[1,0]]);p+=Q@nonpareil(Q.T@p,float(np.float32(.025)),float(np.float32(.14)),7);p+=gelgit(p,float(np.float32(.07)),float(np.float32(.35)),7)
    return p
