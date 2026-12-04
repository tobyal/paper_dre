import json,time
import numpy as np
from round2 import ROOT
from round2.reference.ode import flow,field
from round2.kernels.spec import spec
from round2.bench.cases import body,mask
from round2.bench.reference_cache import reference
from round2.bench.metrics import distribution
from round2.solvers.runtime import CPU

def v32(q):
    x,y=np.asarray(q,dtype='f4');r=np.hypot(x,y);z=np.hypot(np.float32(1),r)
    if r==0:return np.zeros(2,'f4'),np.array([1,0],'f4')
    f=(np.float32(1)/z)/(z+r);fp=-(np.float32(1)/z)**3;nx=x/r;ny=y/r
    v=np.array([-r/z+r*fp*ny*ny,-r*fp*nx*ny],'f4');u=np.array([f+r*fp*ny*ny,v[1]],'f4');return v,u

def arithmetic():
    rows=[]
    for offset in [0.,1e3,1e6]:
        for q0 in [[.3,.1],[1e4,.1],[.1,1e-5]]:
            p0=(np.array(q0)+[offset,0]).astype('f4');c0=np.array([offset,0],'f4');q=p0-c0;p=p0.copy();center=c0.copy();d=np.zeros(2,'f4');dt=np.float32(.05)
            for k in range(40):
                a,ua=v32(q);b,ub=v32(q+dt*.5*a);c,uc=v32(q+dt*.5*b);e,ue=v32(q+dt*c)
                q=np.asarray(q+dt/6*(a+2*b+2*c+e),dtype='f4');d=np.asarray(d+dt/6*(ua+2*ub+2*uc+ue),dtype='f4')
                # Same RK4 and step schedule, but world position/center updates at every stage.
                _,a=v32(p-center);_,b=v32((p+dt*.5*a)-(center+[dt*.5,0]));_,c=v32((p+dt*.5*b)-(center+[dt*.5,0]));_,e=v32((p+dt*c)-(center+[dt,0]))
                p=np.asarray(p+dt/6*(a+2*b+2*c+e),dtype='f4');center=np.asarray(center+[dt,0],dtype='f4')
            ref=flow((p0-c0).astype(float),2,spec('ideal'))['d']
            rows.append(dict(offset=offset,intended_q=q0,quantized_q=(p0-c0).tolist(),body_error=float(np.linalg.norm(d-ref)),world_error=float(np.linalg.norm((p-p0)-ref)),body_drift=d.tolist(),world_drift=(p-p0).tolist(),reference=ref.tolist(),note='fixed RK4 dt=.05, 40 steps; no guard; both start from same quantized input'))
    return rows

def masked_jacobian():
    rows=[]
    for x in [-2,2,8,22]:
        for y in [4.9,5.1,7.,9.9]:
            q=np.array([x,y],float);L=20.;r=flow(q,L,spec('ideal'),variational=True,tight=True);rho=np.hypot(x-np.clip(x,0,L),y);t=np.clip((rho-5)/5,0,1);m=1-t*t*(3-2*t)
            grad=-6*t*(1-t)/5*np.array([x-np.clip(x,0,L),y])/rho if 5<rho<10 else np.zeros(2)
            J=np.eye(2)+m*(r['J']-np.eye(2))+np.outer(r['d'],grad)
            def F(p):
                rr=np.hypot(p[0]-np.clip(p[0],0,L),p[1]);tt=np.clip((rr-5)/5,0,1);return p+flow(p,L,spec('ideal'),tight=True)['d']*(1-tt*tt*(3-2*tt))
            h=1e-4;fd=np.column_stack([(F(q+np.eye(2)[k]*h)-F(q-np.eye(2)[k]*h))/(2*h) for k in range(2)])
            rows.append(dict(q=q.tolist(),det=float(np.linalg.det(J)),fd_det=float(np.linalg.det(fd)),J_disagreement=float(np.max(abs(J-fd))),condition=float(np.linalg.cond(J)),omitting_mask_gradient_det=float(np.linalg.det(np.eye(2)+m*(r['J']-np.eye(2))))))
    return rows

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];c=[]
    for eps in [1e-3,1.,1e3]:
        for ell in [0,200,500]:
            for theta in [0.,.713]:
                for q in [[0,0],[1e-12,1e-14],[1,.00001],[50,1],[.1,10],[1000,1000]]:
                    e=np.array([np.cos(theta),np.sin(theta)]);n=np.array([-e[1],e[0]]);b=np.array([3,-2])*eps;p=b+eps*(q[0]*e+q[1]*n);a=b+ell*eps*e;c.append([*p,eps,0,*a,*b])
    c=np.array(c,dtype='f4');stress=[]
    for s in [spec(),spec('wendland'),best]:
        ref,meta=reference(c,s)
        for dtype in ['float32','float64']:
            out=CPU(s,dtype).run(c,.1,2);err=np.linalg.norm(out[:,:2]-ref,axis=1)/c[:,2]
            stress.append(dict(kernel=s,dtype=dtype,error=distribution(err),reference=meta,worst_input=c[np.argmax(err)].tolist(),steps=distribution(out[:,2]),failed=int(np.sum(out[:,5]<0))))
        np.savez_compressed(ROOT/'outputs/metrics'/f'stress-{s["family"]}.npz',cases=c,reference=ref)
    out=dict(arithmetic=arithmetic(),mask_chain_rule=masked_jacobian(),stress=stress)
    (ROOT/'experiments/diagnostics.json').write_text(json.dumps(out,indent=2));print('diagnostics complete',flush=True)

if __name__=='__main__':main()
