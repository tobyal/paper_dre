"""Resolve the thin near-axis contribution missed by uniform finite-map quadrature."""
import json,time
import numpy as np
from numpy.polynomial.legendre import leggauss
from round2 import ROOT
from round2.kernels.spec import spec
from round2.solvers.runtime import CPU
from round2.scripts.conservation import polygon,makecases
from round2.reference.ode import flow

def main():
    best=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];out={}
    for s in [spec(),spec('wendland'),best]:
        cpu=CPU(s);rows=[];boundaries=[]
        for n,alpha in [(32,.025),(64,.025),(128,.025),(256,.025),(128,.0125),(256,.0125)]:
            z,w=leggauss(n);t=(z+1)/2;y=10*t**4;wy=w/2*40*t**3
            edges=[-10,0,5,10,20,30];x=np.concatenate([(a+b)/2+(b-a)/2*z for a,b in zip(edges[:-1],edges[1:])]);wx=np.concatenate([w*(b-a)/2 for a,b in zip(edges[:-1],edges[1:])]);X,Y=np.meshgrid(x,y);p=np.c_[X.ravel(),Y.ravel()];c=makecases(p);start=time.perf_counter();d=cpu.run(c,alpha,2)[:,:2];dm=cpu.run(makecases(p*np.array([1,-1])),alpha,2)[:,:2]
            total=np.einsum('i,ijc,j->c',wy,(d+dm).reshape(n,5*n,2),wx);pos=np.einsum('i,ij,j->',wy,np.maximum(d[:,0],0).reshape(n,5*n),wx)*2;neg=np.einsum('i,ij,j->',wy,np.maximum(-d[:,0],0).reshape(n,5*n),wx)*2
            rows.append(dict(n=n,alpha=alpha,domain=[-10,30,-10,10],y_transform='y=+/-10t^4',x_intervals=edges,integral=total.tolist(),positive=pos,negative=neg,seconds=time.perf_counter()-start))
            print(s['family'],rows[-1],flush=True)
        # Adaptive angular subdivision with an explicit iteration and representability limit.
        for tol in [1e-3,1e-4,1e-5]:
            angles=np.arange(128)*2*np.pi/128;reason=''
            for level in range(42):
                nxt=np.r_[angles[1:],2*np.pi];mid=(angles+nxt)/2;p=np.c_[5+3*np.cos(angles),1+3*np.sin(angles)];pm=np.c_[5+3*np.cos(mid),1+3*np.sin(mid)];mapped=p+cpu.run(makecases(p),.0125,2)[:,:2];mappedmid=pm+cpu.run(makecases(pm),.0125,2)[:,:2];error=np.linalg.norm(mappedmid-(mapped+np.roll(mapped,-1,axis=0))/2,axis=1);refine=error>tol
                if not np.any(refine):reason='converged';break
                if len(angles)>65536:reason='point budget';break
                possible=(mid>angles)&(mid<nxt)
                if np.any(refine&~possible):reason='angle representation limit';break
                angles=np.sort(np.r_[angles,mid[refine]])
            if not reason:reason='42-level budget'
            boundaries.append(dict(tolerance=tol,n=len(p),levels=level+1,stop_reason=reason,max_chord_error=float(error.max()),relative_area_error=float(polygon(mapped)/(9*np.pi)-1),length=float(np.linalg.norm(np.roll(mapped,-1,axis=0)-mapped,axis=1).sum())))
            if tol==1e-5:np.savez_compressed(ROOT/'outputs/fields'/f'adaptive-boundary-refined-{s["family"]}.npz',initial=p,mapped=mapped)
        probes=[]
        for y in [1e-12,1e-9,1e-6,.01]:
            q=np.array([5.,y]);ref=flow(q,20,s,tight=True)['d'];a=cpu.run(makecases(q[None,:]),.0125,2)[0,:2];probes.append(dict(q=q.tolist(),error=float(np.linalg.norm(a-ref))))
        out[s['family']]=dict(kernel=s,finite_integral=rows,adaptive_boundary=boundaries,independent_probes=probes);(ROOT/'experiments/conservation_refined.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
