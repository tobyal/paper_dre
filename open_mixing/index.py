"""Conservative bounds on a chronology already stored in query order."""
import math
import numpy as np


def make_index(strokes, size):
    endpoints_a = strokes[:,:2].astype(float)
    endpoints_b = strokes[:,2:4].astype(float)
    radius = 10*strokes[:,4:5].astype(float)
    # Float32 official sdSegment can round near a support edge. The padding
    # covers its arithmetic in the benchmark domain and is checked end-to-end.
    padding = 64*np.finfo('f4').eps*(1+abs(endpoints_a)+abs(endpoints_b)+radius)
    lo = np.minimum(endpoints_a,endpoints_b)-radius-padding
    hi = np.maximum(endpoints_a,endpoints_b)+radius+padding
    groups = (len(strokes)+31)//32
    bounds = np.zeros((groups,4),'f4')
    for group in range(groups):
        sl = slice(group*32,(group+1)*32)
        bounds[group,:2] = np.nextafter(lo[sl].min(axis=0).astype('f4'),np.float32(-np.inf))
        bounds[group,2:] = np.nextafter(hi[sl].max(axis=0).astype('f4'),np.float32(np.inf))
    span = (hi.max(axis=0)-lo.min(axis=0)).max()
    scale = 2.**math.floor(math.log2((size-2)/span))
    origin = np.floor(lo.min(axis=0)*scale).astype('i4')
    i0 = np.floor(lo*scale).astype('i4')-origin
    i1 = np.floor(hi*scale).astype('i4')-origin
    if not (i0.min() >= 0 and i1.max() < size):
        raise ValueError('Grid bounds exceed its allocated dimensions')
    data = np.zeros((size,size,groups),'u4')
    for j, (lower, upper) in enumerate(zip(i0,i1)):
        x0,y0 = lower
        x1,y1 = upper
        data[y0:y1+1,x0:x1+1,j//32] |= np.uint32(1 << (j%32))
    return data, bounds, origin, scale
