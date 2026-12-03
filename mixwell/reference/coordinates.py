"""Independent R2 mathematical verification, not an online performance solver."""
import numpy as np
from scipy.integrate import quad,solve_ivp
from scipy.optimize import brentq
from mixwell.reference.ode import invariant

def recover_y(x,h):
    x,h=np.asarray(x,dtype=float),np.asarray(h,dtype=float)
    d=np.hypot(x*x+h*h,2*h);t=x*x-h*h
    den=d+t
    stable=np.abs(h)*np.sqrt(np.divide(2*(x*x+1),den,out=np.zeros_like(den),where=den>0))
    direct=np.sqrt(np.maximum(0,(d-t)/2))
    return np.sign(h)*np.where(t>=0,stable,direct)

def speed(x,h):
    y=recover_y(x,h);r=np.hypot(x,y);s=np.hypot(1,r)
    return r/s+np.divide(y*y,r*s**3,out=np.zeros_like(r),where=r!=0)

def axis_A(logz):
    # A(exp(u)) = sqrt(1+exp(2u)) + u - log(1+sqrt(1+exp(2u)))
    s=np.hypot(1,np.exp(logz));return s+logz-np.log1p(s)

def axis_flow(x,ell):
    if x==0:return 0.
    u=np.log(abs(x));target=axis_A(u)-np.sign(x)*ell
    if x>0:lo=u-ell-2;hi=u
    else:lo=u;hi=np.log(abs(x)+ell+2)
    v=brentq(lambda z:axis_A(z)-target,lo,hi,xtol=1e-13)
    return np.sign(x)*np.exp(v)

def time_coordinate(x,h,epsabs=2e-11):
    if h==0:raise ValueError("T(0,h) anchor is singular on h=0; use axis_flow")
    if x==0:return 0.
    scale=np.sqrt(abs(h));upper=np.arcsinh(abs(x)/scale)
    value,error=quad(lambda u:scale*np.cosh(u)/float(speed(scale*np.sinh(u),h)),0,upper,epsabs=epsabs,epsrel=2e-12,limit=200)
    return np.sign(x)*value

def quadrature_flow(q,ell):
    x,y=np.asarray(q,dtype=float);h=float(invariant(q))
    if h==0:return np.array([axis_flow(x,ell),0.])
    target=time_coordinate(x,h)-ell
    lo=x-2*ell-2;hi=x
    x1=brentq(lambda z:time_coordinate(z,h)-target,lo,hi,xtol=2e-12,rtol=1e-14)
    return np.array([x1,float(recover_y(x1,h))])

def reduced_flow(q,ell):
    x,y=np.asarray(q,dtype=float);h=float(invariant(q))
    if h==0:return np.array([axis_flow(x,ell),0.])
    sol=solve_ivp(lambda s,x:[-float(speed(x[0],h))],(0,ell),[x],method="DOP853",rtol=1e-12,atol=1e-14,max_step=.1)
    if not sol.success:raise RuntimeError(sol.message)
    x1=sol.y[0,-1];return np.array([x1,float(recover_y(x1,h))])
