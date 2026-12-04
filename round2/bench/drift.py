"""Deterministic quadrature for model screening; audited against independent Brent+QUADPACK."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from round2.kernels.spec import radial

def drift(h,s,nx=256):
    h=np.asarray(h);scale=h**(1/3) if s['family']=='wendland' else np.sqrt(h)
    xmax=np.full_like(h,1e5) if s['family']=='ideal' else np.sqrt(np.maximum(0,s['rc']**2-h*h))
    umax=np.arcsinh(xmax/scale);z,w=leggauss(nx);u=(z[None,:]+1)*umax[:,None]/2
    x=scale[:,None]*np.sinh(u);jac=scale[:,None]*np.cosh(u)
    lo=np.zeros_like(x);hi=np.full_like(x,max(s['rc'],float(h.max())+1))
    for _ in range(48):
        y=(lo+hi)*.5;r=np.hypot(x,y);f,fp=radial(r,s);om=1-f
        if s['family']!='wendland':om=np.where(r<s['r0'],r/np.hypot(1,r),om)
        else:
            t=np.minimum(r/s['rc'],1);om=t*t*(15+t*(-40+t*(45+t*(-24+5*t))))
        below=y*om<h[:,None];lo=np.where(below,y,lo);hi=np.where(below,hi,y)
    y=(lo+hi)*.5;r=np.hypot(x,y);f,fp=radial(r,s)
    ux=f+fp*y*y/r;V=(1-f)-fp*y*y/r
    if s['family']!='wendland':V=np.where(r<s['r0'],r/np.hypot(1,r)-fp*y*y/r,V)
    else:
        t=np.minimum(r/s['rc'],1);V=t*t*(15+t*(-40+t*(45+t*(-24+5*t))))-fp*y*y/r
    return np.sum(ux/V*jac*w,axis=1)*umax

def moments(s,nh=128,nx=256):
    z,w=leggauss(nh);t=(z+1)/2;h=s['rc']*t**3;weights=w/2*3*s['rc']*t*t
    d=drift(h,s,nx)
    return dict(Mplus=float(2*np.sum(weights*np.maximum(d,0))),Mminus=float(2*np.sum(weights*np.maximum(-d,0))),zero_moment=float(2*np.sum(weights*d)),negative_peak=float(max(0,-d.min())),negative_energy=float(2*np.sum(weights*np.minimum(d,0)**2)),h=h,D=d,weights=weights)
