import ctypes as ct
import subprocess
import numpy as np
from mixwell import ROOT
from mixwell.baseline.cpu import validate
_lib=None
_data=None

def run(cases,name='lutcubic256'):
    global _lib,_data
    if name not in ['lutcubic256','hybridcubic256']:raise ValueError(name)
    if _lib is None:
        src=ROOT/'mixwell/candidates/cubic.cpp';so=src.with_name('_native_cubic.so')
        if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-ffp-contract=off',str(src),'-o',str(so)],check=True)
        _lib=ct.CDLL(str(so));_lib.cubic_run.argtypes=[ct.c_void_p]*3+[ct.c_size_t]+[ct.c_void_p]*4+[ct.c_int,ct.c_int];_lib.cubic_run.restype=None
        _lib.hybrid_run.argtypes=_lib.cubic_run.argtypes;_lib.hybrid_run.restype=None
        z=np.load(ROOT/'data/lut/time_cubic_256.npz');_data=[np.ascontiguousarray(z[k],np.float32)for k in ['x','logh','time','slope']]
    c=np.ascontiguousarray(cases,np.float32);validate(c);out=np.empty((len(c),2),np.float32);fallback=np.empty(len(c),np.int32)
    x,h,t,s=_data;fun=_lib.hybrid_run if name.startswith('hybrid') else _lib.cubic_run
    fun(c.ctypes.data,out.ctypes.data,fallback.ctypes.data,len(c),*[v.ctypes.data for v in _data],len(x),len(h))
    return out,fallback
