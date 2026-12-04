import hashlib,json
import numpy as np
from round2 import ROOT

REGIONS=['core','near_axis','R0_seam','Rc_seam','capsule_end','outside','exit','tangent','stagnation','far','scale_rotation']
SEEDS={'development':202612041,'validation':202612042,'heldout':202612043}
LENGTHS={'development':[.1,1,2,5,10,20,50,100],'validation':[.3,3,7,15,35,75],'heldout':[.17,.7,4,12,28,63,120]}

def generate(n=22528,split='development',rc=10.,r0=5.):
    rng=np.random.default_rng(SEEDS[split]); lengths=LENGTHS[split]; rows=[];regions=[];ells=[]
    for i in range(n):
        group=(i//len(lengths))%len(REGIONS); ell=lengths[i%len(lengths)]
        x=rng.uniform(-3,ell+3);y=rng.uniform(-3,3)
        if group==1: x=rng.uniform(0,ell+1);y=rng.choice([-1,1])*10**rng.uniform(-12,-2)
        if group in (2,3):
            r=(r0 if group==2 else rc)+rng.choice([-1,1])*10**rng.uniform(-7,-1);angle=rng.uniform(-np.pi,np.pi);x=r*np.cos(angle);y=r*np.sin(angle)
        if group==4: angle=rng.uniform(-np.pi,np.pi);x=rng.choice([0,ell])+rc*np.cos(angle);y=rc*np.sin(angle)
        if group==5: y=rng.choice([-1,1])*rng.uniform(rc+1e-3,rc+10)
        if group==6: x=rng.uniform(0,min(ell,rc));y=rng.uniform(.2,rc-.2)
        if group==7: y=rc+rng.choice([-1,1])*10**rng.uniform(-7,-1)
        if group==8: x=10**rng.uniform(-10,-2);y=rng.choice([-1,1])*10**rng.uniform(-14,-5)
        if group==9:x=rng.uniform(-1e4,1e4);y=rng.uniform(-1e4,1e4)
        eps=10**rng.uniform(-3,3) if group==10 else 1.
        theta=rng.uniform(-np.pi,np.pi) if group==10 or split=='heldout' else 0.
        e=np.array([np.cos(theta),np.sin(theta)]);perp=np.array([-e[1],e[0]])
        b=rng.uniform(-2,2,2)*eps if group==10 else np.zeros(2)
        p=b+eps*(x*e+y*perp);a=b+eps*ell*e
        rows.append([*p,eps,0.,*a,*b]);regions.append(group);ells.append(ell)
    c=np.asarray(rows,dtype='f4')
    # References use exactly the quantized input seen by the GPU.
    return c,np.array(regions),np.array(ells)

def body(c):
    c=np.asarray(c,dtype=float);dif=c[:,4:6]-c[:,6:8];L=np.linalg.norm(dif,axis=1);e=np.divide(dif,L[:,None],out=np.zeros_like(dif),where=L[:,None]!=0)
    n=np.c_[-e[:,1],e[:,0]];r=(c[:,:2]-c[:,6:8])/c[:,2,None]
    return np.c_[np.sum(r*e,axis=1),np.sum(r*n,axis=1)],L/c[:,2],e,n

def mask(c):
    q,l,_,_=body(c);dx=q[:,0]-np.clip(q[:,0],0,l);r=np.hypot(dx,q[:,1]);t=np.clip((r-5)/5,0,1)
    return 1-t*t*(3-2*t)

def data_id(c):return hashlib.sha256(np.asarray(c).tobytes()).hexdigest()
