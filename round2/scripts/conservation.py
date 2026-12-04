import json,time
import numpy as np
from numpy.polynomial.legendre import leggauss
from round2 import ROOT
from round2.kernels.spec import spec
from round2.bench.drift import moments
from round2.reference.ode import flow
from round2.solvers.runtime import CPU
from round2.bench.cases import mask,generate,body
from round2.bench.metrics import distribution

def makecases(p,L=20.):
    c=np.zeros((len(p),8));c[:,:2]=p;c[:,2]=1;c[:,4]=L;return c

def polygon(p):return .5*np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))

def main():
    selected=json.loads((ROOT/'experiments/design_search.json').read_text())['provisional_kernel'];models=[spec(),spec('wendland'),selected];result={}
    for s in models:
        key=s['family'];cpu=CPU(s);data=dict(kernel=s,moments=[],finite_integral=[],boundary=[],variational=[])
        for nh,nx in [(64,128),(128,256),(256,512),(512,768)]:
            m=moments(s,nh,nx);data['moments'].append(dict(nh=nh,nx=nx,**{k:v for k,v in m.items() if not isinstance(v,np.ndarray)}))
        for n in [64,128,256,512]:
            z,w=leggauss(n);x=10+20*z;y=10*z;X,Y=np.meshgrid(x,y);c=makecases(np.c_[X.ravel(),Y.ravel()]);d=cpu.run(c,.025,2)[:,:2]
            val=np.einsum('i,ijc,j->c',w,d.reshape(n,n,2),w)*200
            data['finite_integral'].append(dict(n=n,domain=[-10,30,-10,10],integral=val.tolist(),solver='float64 RK4 .025; independent DOP853 spot check below',invalid=int(np.sum(~np.isfinite(d)))))
        data['adaptive_boundary']=[]
        for tol in [1e-3,1e-4,1e-5]:
            angles=np.arange(128)*2*np.pi/128
            for level in range(18):
                next_angles=np.r_[angles[1:],2*np.pi];mid=(angles+next_angles)/2
                p=np.c_[5+3*np.cos(angles),1+3*np.sin(angles)];pm=np.c_[5+3*np.cos(mid),1+3*np.sin(mid)]
                mapped=p+cpu.run(makecases(p),.025,2)[:,:2];mappedmid=pm+cpu.run(makecases(pm),.025,2)[:,:2]
                error=np.linalg.norm(mappedmid-(mapped+np.roll(mapped,-1,axis=0))/2,axis=1);refine=error>tol
                if not np.any(refine) or len(angles)>65536:break
                angles=np.sort(np.r_[angles,mid[refine]])
            data['adaptive_boundary'].append(dict(tolerance=tol,n=len(angles),max_chord_error=float(error.max()),budget_reached=bool(len(angles)>65536),relative_area_error=abs(polygon(mapped)/(9*np.pi)-1),length=float(np.linalg.norm(np.roll(mapped,-1,axis=0)-mapped,axis=1).sum())))
        previous=None
        for n in [512,2048,8192,32768]:
            t=np.arange(n)*2*np.pi/n;p=np.c_[5+3*np.cos(t),1+3*np.sin(t)];c=makecases(p);d=cpu.run(c,.025,2)[:,:2];mapped=p+d
            area=polygon(mapped);length=np.linalg.norm(np.roll(mapped,-1,axis=0)-mapped,axis=1).sum()
            data['boundary'].append(dict(n=n,area=area,initial_polygon_area=polygon(p),relative_area_error=abs(area/polygon(p)-1),length=float(length),area_change_from_previous=None if previous is None else abs(area-previous)));previous=area
            if n==8192:np.savez_compressed(ROOT/'outputs/fields'/f'boundary-{key}.npz',initial=p,mapped=mapped)
        # Continuous variational determinant vs actual discrete derivatives is kept separate.
        c,regions,lengths=generate(88);q,l,e,n=body(c)
        for i in range(len(c)):
            if i%11 not in [0,2,4,6,8]:continue
            r=flow(q[i],l[i],s,tight=True,variational=True);j=r['J'];cond=float(np.linalg.cond(j));sv=np.linalg.svd(j,compute_uv=False)
            d=cpu.run(c[i:i+1],.025,2)[0,:2]/c[i,2];expected=r['d'][0]*e[i]+r['d'][1]*n[i]
            data['variational'].append(dict(index=i,region=int(regions[i]),length=float(l[i]),det=float(np.linalg.det(j)),condition=cond,singular_values=sv.tolist(),trusted=bool(cond<1e8),discrete_position_error=float(np.linalg.norm(d-expected))))
        result[key]=data;print(key,data['moments'][-1],data['boundary'][-1],flush=True)
    # Same ideal reference plus the official 5--10 displacement mask, at the same geometry.
    cpu=CPU(spec('ideal'));data=[]
    for n in [512,2048,8192,32768]:
        t=np.arange(n)*2*np.pi/n;p=np.c_[5+3*np.cos(t),1+3*np.sin(t)];c=makecases(p);mapped=p+cpu.run(c,.025,-1)[:,:2]*mask(c)[:,None]
        data.append(dict(n=n,relative_area_error=abs(polygon(mapped)/polygon(p)-1),length=float(np.linalg.norm(np.roll(mapped,-1,axis=0)-mapped,axis=1).sum())))
    result['ideal_displacement_mask_boundary']=data
    (ROOT/'experiments/conservation.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
