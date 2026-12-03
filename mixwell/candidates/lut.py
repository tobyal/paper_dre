import ctypes as ct
import json,subprocess
import numpy as np
from mixwell import ROOT
from mixwell.baseline.cpu import validate
_lib=None
_tables={}

def table(name):
    if name not in _tables:
        n=int(name[3:]);z=np.load(ROOT/f'data/lut/time_{n}.npz')
        _tables[name]=tuple(np.ascontiguousarray(z[k],np.float32) for k in ['x','logh','time'])
    return _tables[name]

def run(cases,name):
    global _lib
    if _lib is None:
        src=ROOT/'mixwell/candidates/lut.cpp';so=src.with_name('_native_lut.so')
        if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-ffp-contract=off',str(src),'-o',str(so)],check=True)
        _lib=ct.CDLL(str(so));_lib.lut_run.argtypes=[ct.c_void_p]*3+[ct.c_size_t]+[ct.c_void_p]*3+[ct.c_int,ct.c_int];_lib.lut_run.restype=None
    c=np.ascontiguousarray(cases,np.float32);validate(c);x,h,t=table(name)
    out=np.empty((len(c),2),np.float32);fallback=np.zeros(len(c),np.int32)
    _lib.lut_run(c.ctypes.data,out.ctypes.data,fallback.ctypes.data,len(c),x.ctypes.data,h.ctypes.data,t.ctypes.data,len(x),len(h))
    return out,fallback

def library_transform(name):
    raise RuntimeError('LUT GPU dispatch is not admitted before CPU correctness passes')
