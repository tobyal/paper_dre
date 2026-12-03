import ctypes as ct
import subprocess
import numpy as np
from mixwell import ROOT

_lib = None
def library():
    global _lib
    if _lib is None:
        src=ROOT/"mixwell/baseline/official.cpp"; so=src.with_suffix(".so")
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-ffp-contract=off",str(src),"-o",str(so)],check=True)
        _lib=ct.CDLL(str(so))
        for dtype in ("f32","f64"):
            f=getattr(_lib,"baseline_"+dtype);f.argtypes=[ct.c_void_p]*3+[ct.c_size_t];f.restype=None
            f=getattr(_lib,"kernel_"+dtype);f.argtypes=[ct.c_void_p]*2+[ct.c_size_t];f.restype=None
    return _lib

def validate(cases):
    if cases.ndim!=2 or cases.shape[1]!=8 or not np.isfinite(cases).all() or np.any(cases[:,2]<=0):
        raise ValueError("finite Nx8 [px,py,eps,masked,ax,ay,bx,by], eps>0 required")

def run(cases,dtype=np.float32):
    c=np.ascontiguousarray(cases,dtype=dtype);validate(c)
    out=np.empty((len(c),2),dtype=dtype);steps=np.empty(len(c),dtype=np.int32)
    getattr(library(),"baseline_f32" if c.dtype==np.float32 else "baseline_f64")(c.ctypes.data,out.ctypes.data,steps.ctypes.data,len(c))
    return out,steps

def kernel(r,eps=1,dtype=np.float64):
    r=np.asarray(r); single=r.ndim==1;r=np.atleast_2d(r)
    c=np.empty((len(r),3),dtype=dtype);c[:,:2]=r;c[:,2]=eps
    if not np.isfinite(c).all() or np.any(c[:,2]<=0):raise ValueError("invalid kernel input")
    o=np.empty((len(c),2,2),dtype=dtype)
    getattr(library(),"kernel_f32" if c.dtype==np.float32 else "kernel_f64")(c.ctypes.data,o.ctypes.data,len(c))
    return o[0] if single else o

def cases_from_points(p,eps,a,b,masked=False,dtype=np.float32):
    p=np.atleast_2d(p);c=np.empty((len(p),8),dtype=dtype)
    c[:,:2]=p;c[:,2]=eps;c[:,3]=masked;c[:,4:6]=a;c[:,6:8]=b
    return c

def reverse_drift(p,eps,a,b,method="official_f32",masked=False):
    dtype=np.float32 if method=="official_f32" else np.float64
    if method not in ("official_f32","official_f64_port"):raise ValueError(method)
    result=run(cases_from_points(p,eps,a,b,masked,dtype),dtype)[0]
    return result[0] if np.asarray(p).ndim==1 else result

def advect_body(q0,ell,method="official_f64_port"):
    d=reverse_drift(q0,1,[ell,0],[0,0],method,False)
    return np.asarray(q0)+d-np.array([ell,0])
