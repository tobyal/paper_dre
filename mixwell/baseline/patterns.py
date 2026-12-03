# SPDX-License-Identifier: MIT
# Port of GLSL Copyright (c) 2026 Doug L. James and Ethan James.
import numpy as np
from .cpu import reverse_drift

def rdline(height,r):
    y=np.sqrt((np.asarray(height)/r)**2+.002**2);z=y*y;dy=y-2.3;h=1/y;h2=h*h
    far=-(np.pi/256)*h*h2*((((6615*h2-1960)*h2+600)*h2-192)*h2+64)
    num=((((-1.01973e-7*dy+1.77539e-6)*dy-.0068946)*dy-.043355)*dy-.0937878)*dy-.0413839
    den=(((((.00875686*dy+.115772)*dy+.665761)*dy+2.08615)*dy+3.66495)*dy+3.26035)*dy+1
    A=(((.00015811568*z-.00096477622)*z+.0076619254)*z-.16369764)*z-.039720771
    B=(((-.00018775463*z+.0010681152)*z-.0073242188)*z+.09375)*z+.5
    return 2*r*np.where(y>6.50416858646776,far,np.where(y>.8220844420096408,num/den,A+B*np.log(y)))

def comb_dist(y,gap):return gap*np.abs((y/gap-.5)%1-.5)

def nonpareil(p,r,gap,n):
    p=np.asarray(p);d=np.zeros_like(p,dtype=float)
    for k in range(n):d[...,0]+=rdline(comb_dist(p[...,1]+k*gap,n*gap),r)
    return d

def gelgit(p,r,gap,n):
    p=np.asarray(p);d=np.zeros_like(p,dtype=float)
    for k in range(n):d[...,0]-=rdline(comb_dist(p[...,1]+(.5+k)*gap*2,n*gap*2),r)
    for k in range(n):d[...,0]+=rdline(comb_dist(p[...,1]+k*gap*2,n*gap*2),r)
    return d

def triwave(p,r,L,A):
    p=np.asarray(p,dtype=float).copy();p0=p.copy();R=10*r+np.sqrt(A*A+L*L/16);disc=R*R-p[1]*p[1]
    if disc<=0 or L<=0:return np.zeros(2)
    H=L*.5;rx=np.sqrt(disc);ir=int(np.ceil((p[0]+rx)/H));il=int(np.floor((p[0]-rx)/H))
    for i in range(ir,il-1,-1):
        si=-1 if abs(i)%2==0 else 1
        a=np.array([H*i-.5*H,si*A]);b=np.array([H*i+.5*H,-si*A])
        p+=reverse_drift(p,r,a,b,"official_f64_port",True)
    return p-p0
