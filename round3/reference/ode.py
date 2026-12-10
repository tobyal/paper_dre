"""Independent scalar f64 reference: incomplete beta cutoffs; no candidate imports.

World drift is integrated as its own state, avoiding subtraction of large positions.
There is NO numerical-event pruning here. References traverse the complete time interval.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import betainc, beta
from scipy.optimize import brentq

def radial(r,s):
    z=math.hypot(1,r); f=1/(z*(z+r)); fp=-1/z**3; fpp=3*r/z**5
    if s['family'] in ('ideal','guarded'): return f,fp,fpp,r/z
    if r>=s['rc']: return 0.,0.,0.,1.
    if s['family']=='wendland':
        t=r/s['rc']; u=1-t
        return u**5*(1+5*t),-30*t*u**4/s['rc'],-30*u**3*(1-5*t)/s['rc']**2,t*t*(15+t*(-40+t*(45+t*(-24+5*t))))
    if r<=s['r0']: return f,fp,fpp,r/z
    width=s['rc']-s['r0']; t=(r-s['r0'])/width
    if s['family']=='bernstein':
        m=len(s['a'])-1; c=cp=cpp=norm=0.
        for k,a in enumerate(s['a']):
            A=k+3; B=m-k+3; weight=a*math.comb(m,k)*beta(A,B); norm+=weight
            pdf=t**(A-1)*(1-t)**(B-1)/beta(A,B)
            c+=weight*betainc(B,A,1-t); cp-=weight*pdf/width
            cpp-=weight*pdf*((A-1)/t-(B-1)/(1-t))/width**2
        c/=norm; cp/=norm; cpp/=norm
    else:
        order={'cubic':2,'quintic':3,'septic':4}[s['family']]
        c=betainc(order,order,1-t)
        cp=-t**(order-1)*(1-t)**(order-1)/beta(order,order)/width
        cpp=cp*(order-1)*(1/t-1/(1-t))/width
    return f*c,fp*c+f*cp,fpp*c+2*fp*cp+f*cpp,1-f*c

def field(q,s,g=0.,jac=False):
    x,y=q; r=math.hypot(x,y)
    if r==0: return (np.zeros(2),np.array([1.,0.]),np.full((2,2),np.nan))
    f,fp,fpp,om=radial(r,s); nx=x/r; ny=y/r
    v=np.array([-om+r*fp*ny*ny,-r*fp*nx*ny])
    u=np.array([f+r*fp*ny*ny,v[1]])
    J=None
    if jac:
        # Express Dv in unit directions to avoid inverse powers of tiny r.
        a=fp; b=r*fpp-fp
        J=np.array([[a*nx+b*nx*ny*ny,3*a*ny+b*ny**3],
                    [-a*ny-b*nx*nx*ny,-a*nx-b*nx*ny*ny]])
    if g>0 and r<math.sqrt(g):
        fac=r/math.sqrt(g)
        if jac: J=fac*J+np.outer(v,np.array([nx,ny])/math.sqrt(g))
        v=fac*v; u=fac*u; u[0]+=1-fac
    return v,u,J

def flow(q,length,s,g=0.,tight=False,variational=False):
    q=np.asarray(q,dtype=float)
    if not np.isfinite(q).all() or not math.isfinite(length) or length<0: raise ValueError('invalid reference input')
    if length==0: return dict(d=np.zeros(2),q=q.copy(),J=np.eye(2) if variational else None,nfev=0,success=True)
    if np.all(q==0): return dict(d=np.array([length,0.]),q=q.copy(),J=np.full((2,2),np.nan) if variational else None,nfev=0,success=True)
    z=np.r_[q,[0.,0.],np.eye(2).ravel()] if variational else np.r_[q,[0.,0.]]
    def rhs(t,z):
        v,u,j=field(z[:2],s,g,variational)
        return np.r_[v,u,(j@z[4:].reshape(2,2)).ravel()] if variational else np.r_[v,u]
    out=solve_ivp(rhs,[0,length],z,method='DOP853',rtol=2e-12 if tight else 1e-10,atol=1e-24 if tight else 1e-22,max_step=.125 if tight else .5)
    if not out.success: raise RuntimeError(out.message)
    end=out.y[:,-1]
    return dict(d=end[2:4],q=end[:2],J=end[4:].reshape(2,2) if variational else None,nfev=out.nfev,success=out.success)

def recover_y(x,h,s):
    if h==0: raise ValueError('axis is a separate branch')
    sign=1 if h>0 else -1; h=abs(h)
    def residual(y): return y*radial(math.hypot(x,y),s)[3]-h
    hi=max(s['rc'],h+1)
    while residual(hi)<0: hi*=2
    # Start at zero: at y=h the mathematically nonpositive residual may round
    # slightly positive at the support edge. This is a reference bracket fix.
    return sign*brentq(residual,0.,hi,xtol=1e-24,rtol=1e-14)

def drift_integral(h,s,tol=2e-9):
    if h==0: return float('inf'),float('nan')
    if abs(h)>=s['rc'] and s['family'] not in ('ideal','guarded'): return 0.,0.
    xmax=math.sqrt(s['rc']**2-h*h) if s['family'] not in ('ideal','guarded') else np.inf
    scale=abs(h)**(1/3) if s['family']=='wendland' else math.sqrt(abs(h))
    umax=math.asinh(xmax/scale) if np.isfinite(xmax) else np.inf
    def fun(z):
        x=scale*math.sinh(z); y=recover_y(x,h,s); v,u,_=field((x,y),s)
        return u[0]/(-v[0])*scale*math.cosh(z)
    # Infinite original: truncated at x=1e5, analytic O(1/x) tail bound reported.
    if not np.isfinite(umax): umax=math.asinh(1e5/scale)
    value,error=quad(fun,0,umax,epsabs=tol,epsrel=tol,limit=180)
    return 2*value,2*error

def axis_time(x0,x1,s):
    if x0*x1<=0: raise ValueError('axis cannot cross the stagnation point in finite time')
    def fun(z):
        x=math.exp(z); return x/radial(x,s)[3]
    val,err=quad(fun,math.log(abs(x1)),math.log(abs(x0)),epsabs=1e-11,epsrel=1e-11)
    return val if x0>0 else -val
