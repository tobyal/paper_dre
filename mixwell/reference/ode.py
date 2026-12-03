"""Independent float64 mathematical reference. Never imports candidate code."""
import numpy as np
from scipy.integrate import solve_ivp

def ideal_kernel(r,eps=1.):
    r=np.asarray(r,dtype=float);R=np.linalg.norm(r,axis=-1);S=np.hypot(R,eps)
    # Stable 1-R/S and radial derivative, continuous center limit.
    f=eps*eps/(S*(S+R));rfp=-eps*eps*R/S**3
    unit=np.divide(r,R[...,None],out=np.zeros_like(r),where=R[...,None]!=0)
    return (f+rfp)[...,None,None]*np.eye(2)-rfp[...,None,None]*unit[...,None]*unit[...,None,:]

def velocity(t,q):
    x,y=q;R=np.hypot(x,y)
    if R==0:return np.zeros(2)
    S=np.hypot(1.,R)
    # body velocity from derivatives of h, not official matrix arithmetic.
    return np.array([-R/S-y*y/(R*S**3),x*y/(R*S**3)])

def invariant(q):
    q=np.asarray(q);R=np.linalg.norm(q,axis=-1)
    return q[...,1]*R/np.hypot(1.,R)

def advect_body(q0,ell,rtol=1e-10,atol=1e-22,max_step=.5,guard_eps=None):
    if ell==0:return np.asarray(q0,dtype=float).copy(),0
    fun=velocity
    if guard_eps is not None:
        # Independent implementation of the physical absolute 1e-20 guard.
        def fun(t,q):
            r=np.asarray(q)*guard_eps;R2=r@r;e2=guard_eps**2;s=R2+e2
            ir=1/np.sqrt(max(R2,1e-20));isq=1/np.sqrt(s);id3=isq**3
            a=1-R2*ir*(R2+2*e2)*id3;b=e2*ir*id3
            return np.array([a+b*r[0]*r[0]-1,b*r[0]*r[1]])
    sol=solve_ivp(fun,(0,ell),np.asarray(q0,dtype=float),method="DOP853",rtol=rtol,atol=atol,max_step=max_step)
    if not sol.success:raise RuntimeError(sol.message)
    return sol.y[:,-1],sol.nfev

def mask_weight(p,eps,a,b):
    pa=np.asarray(p)-a;ba=np.asarray(b)-a
    if ba@ba==0:return np.ones(np.asarray(p).shape[:-1])
    h=np.clip((pa@ba)/(ba@ba),0,1)
    d=np.linalg.norm(pa-h[...,None]*ba,axis=-1)
    t=np.clip((d/eps-5)/5,0,1)
    return 1-t*t*(3-2*t)

def reverse_drift(p,eps,a,b,masked=False,**kwargs):
    p,a,b=np.asarray(p,dtype=float),np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    L=np.linalg.norm(a-b)
    if L==0:return np.zeros(2),0
    e=(a-b)/L;Q=np.column_stack((e,[-e[1],e[0]]));q0=Q.T@(p-b)/eps
    q1,n=advect_body(q0,L/eps,**kwargs)
    d=eps*(Q@(q1-q0+np.array([L/eps,0])))
    if masked:d*=mask_weight(p,eps,a,b)
    return d,n
