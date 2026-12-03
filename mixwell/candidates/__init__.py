"""Candidate algorithms; frozen evaluator lives outside this package."""
import ctypes as ct
import re,subprocess
import numpy as np
from mixwell import ROOT
from mixwell.baseline.cpu import validate

KINDS={'midpoint':0,'rk4':1,'ralston':2,'rk3':3,'bodymid':4,'bodyrk4':5,'project':6}
_lib=None

def parameters(name):
    kind,alpha=name.rsplit('_',1)
    if kind not in KINDS:raise ValueError(name)
    alpha=float(alpha)
    if not 0<alpha<=1:raise ValueError(alpha)
    return KINDS[kind],alpha

def run(cases,name):
    global _lib
    if name.startswith('lutcubic') or name.startswith('hybridcubic'):
        from .cubic import run as cr
        return cr(cases,name)
    if name.startswith('lut'):
        from .lut import run as lr
        return lr(cases,name)
    mode,alpha=parameters(name);c=np.ascontiguousarray(cases,dtype=np.float32);validate(c)
    src=ROOT/'mixwell/candidates/integrators.cpp';so=src.with_suffix('.so')
    if _lib is None:
        if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-ffp-contract=off',str(src),'-o',str(so)],check=True)
        _lib=ct.CDLL(str(so));_lib.candidate_f32.argtypes=[ct.c_void_p]*3+[ct.c_size_t,ct.c_int,ct.c_float];_lib.candidate_f32.restype=None
    out=np.empty((len(c),2),np.float32);steps=np.empty(len(c),np.int32)
    _lib.candidate_f32(c.ctypes.data,out.ctypes.data,steps.ctypes.data,len(c),mode,alpha)
    return out,steps

def library_transform(name):
    if name.startswith('lut'):
        from .lut import library_transform as lt
        return lt(name)
    mode,alpha=parameters(name)
    source=(ROOT/'mixwell/candidates/integrators.glsl').read_text().replace('@MODE@',str(mode)).replace('@ALPHA@',f'{alpha:.9f}')
    def transform(original):
        needle='return rdMixwellBrushAdaptiveMidpoint(p, r, a, b);'
        if original.count(needle)!=1:raise ValueError('Unexpected upstream entry point')
        return 'vec2 candidateMBrush(vec2 p,float r,vec2 a,vec2 b);\n'+original.replace(needle,'return candidateMBrush(p, r, a, b);')+'\n'+source
    return transform
