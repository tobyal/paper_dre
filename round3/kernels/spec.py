"""Runtime kernel specification and polynomial generation (not used by reference)."""
import hashlib, json, math
import numpy as np
from numpy.polynomial import Polynomial as P

def spec(family='quintic', rc=10., r0=5., a=None):
    s=dict(family=family, rc=float(rc), r0=float(r0))
    if family == 'bernstein':
        a=np.array(a,dtype=float)
        if len(a) not in (3,4,5) or np.any(a<0) or a.sum()<=0: raise ValueError('invalid Bernstein weights')
        s['a']=(a/a.sum()).tolist()
    if not 0<=r0<rc: raise ValueError('support radii')
    return s

def signature(s):
    return hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:16]

def cutoff_coeff(s):
    """chi as polynomial of u=1-t. Bernstein integral generated exactly in power basis."""
    fam=s['family']
    if fam=='cubic': return [0,0,3,-2]
    if fam=='quintic': return [0,0,0,10,-15,6]
    if fam=='septic': return [0,0,0,0,35,-84,70,-20]
    if fam!='bernstein': return [1]
    m=len(s['a'])-1; u=P([0,1]); t=P([1,-1]); w=P([0])
    for k,a in enumerate(s['a']): w+=a*math.comb(m,k)*t**(k+2)*u**(m-k+2)
    c=w.integ(); c=c/c(1)
    return c.coef.tolist()

def radial(r,s):
    """Vectorized exploratory/runtime math. Independent reference is in reference/ode.py."""
    r=np.asarray(r); S=np.hypot(1,r); f=1/(S*(S+r)); fp=-1/S**3
    if s['family'] in ('ideal','guarded'): return f,fp
    if s['family']=='wendland':
        t=np.clip(r/s['rc'],0,1); u=1-t
        return u**5*(1+5*t),-30*t*u**4/s['rc']
    t=np.clip((r-s['r0'])/(s['rc']-s['r0']),0,1); u=1-t
    c=P(cutoff_coeff(s)); chi=c(u); cp=-c.deriv()(u)/(s['rc']-s['r0'])
    return f*chi,fp*chi+f*cp

def velocity_body(q,kernel,params=None):
    q=np.asarray(q,dtype=float); r=np.hypot(q[...,0],q[...,1]); f,fp=radial(r,kernel)
    unit=np.divide(q,r[...,None],out=np.zeros_like(q),where=r[...,None]!=0)
    om=1-f
    core=(r<=kernel['r0']) if kernel['family'] not in ('ideal','guarded','wendland') else np.ones_like(r,dtype=bool)
    if kernel['family']!='wendland': om=np.where(core,r/np.hypot(1,r),om)
    else:
        t=np.minimum(r/kernel['rc'],1); om=t*t*(15+t*(-40+t*(45+t*(-24+5*t))))
    v=np.stack([-om+r*fp*unit[...,1]**2,-r*fp*unit[...,0]*unit[...,1]],axis=-1)
    if kernel['family']=='guarded': v*=np.minimum(1,r/np.sqrt((params or {}).get('g',1e-20)))[...,None]
    return v

def velocity_world(q,kernel,params=None):
    q=np.asarray(q,dtype=float); r=np.hypot(q[...,0],q[...,1]); f,fp=radial(r,kernel)
    unit=np.divide(q,r[...,None],out=np.zeros_like(q),where=r[...,None]!=0)
    u=np.stack([f+r*fp*unit[...,1]**2,-r*fp*unit[...,0]*unit[...,1]],axis=-1)
    if kernel['family']=='guarded':
        b=np.minimum(1,r/np.sqrt((params or {}).get('g',1e-20))); u*=b[...,None]; u[...,0]+=1-b
    return u
