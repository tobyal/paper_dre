"""Independent double composition of the exact radial Hamiltonian maps."""
import math
import numpy as np


def dipole(points, a, b, radius):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    radius = float(radius)
    p = np.asarray(points,dtype=float).copy()
    d = a-b
    length = np.linalg.norm(d)
    if length==0:
        return p
    tangent = d/length
    sign = -1 if (tangent[0],tangent[1])<(0.,0.) else 1
    normal = sign*np.array([-tangent[1],tangent[0]])
    n = math.ceil(2*length/radius)
    theta = sign*length/(n*2*radius*(8/9)**3)
    for j in range(n):
        center = b+d*((j+.5)/n)
        u = center+radius*normal
        v = center-radius*normal
        for pivot,angle in [(u,theta/2),(v,-theta),(u,theta/2)]:
            rel = p-pivot
            weight = np.maximum(0,1-np.sum(rel**2,axis=1)/(3*radius)**2)
            if not weight.any():
                continue
            ids = weight>0
            polar = np.arctan2(rel[ids,1],rel[ids,0])+angle*weight[ids]**3
            dist = np.linalg.norm(rel[ids],axis=1)
            p[ids] = pivot+dist[:,None]*np.column_stack((np.cos(polar),np.sin(polar)))
    return p


def analytic_color(p, kind):
    if kind==0:
        f = p*3-np.floor(p*3)
        gray = (np.min(abs(f-.5),axis=1)<.047).astype(float)
        return np.repeat(gray[:,None],3,axis=1)
    if kind==1:
        wave = np.sin(72*p[:,1]+2*np.sin(23*p[:,0]))>=0
        return np.where(wave[:,None],[.95,.71,.21],[.09,.17,.29])
    raise ValueError('Independent analytic color specified for grid and stripes')
