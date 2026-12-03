import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import solve_ivp
from mixwell import ROOT
from mixwell.baseline.cpu import cases_from_points
from mixwell.bench.acceptance import solver
from mixwell.bench.metrics import distribution
from mixwell.reference.ode import reverse_drift,mask_weight
from scripts.research_integrators import verify_frozen

def reference_case(c):
    kw=dict(rtol=1e-12,atol=1e-24,max_step=.25)
    d,_=reverse_drift(c[:2],c[2],c[4:6],c[6:8],bool(c[3]),**kw)
    p,eps,a,b=c[:2],c[2],c[4:6],c[6:8];L=np.linalg.norm(a-b)
    if L==0:return d,np.zeros(2)
    e=(a-b)/L;Q=np.column_stack((e,[-e[1],e[0]]));q0=Q.T@(p-b)/eps;guard=1e-20/eps**2
    # Same real guarded kernel, but evaluate A-1 directly. Subtracting 1
    # after constructing A adds numerical noise incompatible with atol=1e-24.
    def fun(t,q):
        r2=q@q;ir=1/np.sqrt(max(r2,guard));rr=r2*ir;isd=1/(1+r2)**1.5;am=-rr*(r2+2)*isd;bb=ir*isd
        return np.array([am+bb*q[0]*q[0],bb*q[0]*q[1]])
    sol=solve_ivp(fun,(0,L/eps),q0,method='DOP853',**kw)
    if not sol.success:raise RuntimeError(sol.message)
    guarded=eps*Q@(sol.y[:,-1]-q0+np.array([L/eps,0]))
    if c[3]:guarded*=mask_weight(p,eps,a,b)
    return d,guarded

def reference_composite(item):
    p,strokes,masked=item;p=np.asarray(p,dtype=float).copy();p0=p.copy()
    for s in reversed(strokes):
        if masked and mask_weight(p,s[4],s[:2],s[2:4])==0:continue
        p+=reverse_drift(p,s[4],s[:2],s[2:4],masked,rtol=1e-11,atol=1e-23,max_step=.25)[0]
    end=p.copy()
    for s in strokes:
        if masked and mask_weight(p,s[4],s[2:4],s[:2])==0:continue
        p+=reverse_drift(p,s[4],s[2:4],s[:2],masked,rtol=1e-11,atol=1e-23,max_step=.25)[0]
    return end,p-p0

def main():
    verify_frozen();cases=[]
    for ell in [200,500]:
        for eps in [1e-3,1,1e3]:
            for x in [-1e-8,0,1e-8,1,ell/2]:
                for y in [0,1e-16,-1e-12,1e-8,-1e-4,1]:cases.append([x*eps,y*eps,eps,0,ell*eps,0,0,0])
    # Quantized large translations: reference receives exactly the same f32 input.
    for shift in [1e4,1e6,1e8]:
        for eps in [1e-3,1,1e3]:cases.extend(cases_from_points(np.array([[.5,.2],[0,0],[3,1]])*eps+shift,eps,np.array([10,0])*eps+shift,[shift,shift]).tolist())
    c=np.asarray(cases,np.float32);out=ROOT/'outputs/stress';out.mkdir(parents=True,exist_ok=True)
    cache=out/'reference.npz'
    if cache.exists():
        old=np.load(cache);np.testing.assert_array_equal(old['cases'],c);rr=np.stack((old['ideal'],old['official_guard']),axis=1)
    else:
        with ProcessPoolExecutor(max_workers=8)as pool:rr=np.asarray(list(pool.map(reference_case,c.astype(float),chunksize=4)))
    result={'stress':{},'composition':[],'selection_fixed':True};np.savez_compressed(out/'reference.npz',cases=c,ideal=rr[:,0],official_guard=rr[:,1])
    for name in ['baseline','bodyrk4_0.2','bodyrk4_0.1']:
        f,gpu=solver(name,'gpu');d=f(c);error=np.linalg.norm(d-rr[:,0],axis=1)/c[:,2];ge=np.linalg.norm(d-rr[:,1],axis=1)/c[:,2]
        result['stress'][name]=dict(ideal_error=distribution(error),guard_error=distribution(ge),invalid=int((~np.isfinite(d).all(axis=1)).sum()),worst_inputs=c[np.argsort(error)[-8:]].tolist(),note='Out-of-standard-domain stress; absolute guard and input quantization are reported separately, not hidden by changing thresholds')
        np.savez_compressed(out/(name+'.npz'),drift=d,ideal_error=error,guard_error=ge)
    rng=np.random.default_rng(20261205);strokes=np.column_stack((rng.uniform(-.8,.8,(100,4)),rng.uniform(.04,.12,100))).astype(np.float32).astype(float);points=rng.uniform(-1,1,(32,2)).astype(np.float32).astype(float)
    for count in [20,100]:
        ss=strokes[:count]
        for masked in [False,True]:
            with ProcessPoolExecutor(max_workers=8)as pool:refs=list(pool.map(reference_composite,((p,ss,masked)for p in points),chunksize=2))
            reference=np.array([r[0]for r in refs]);reverse=np.array([r[1]for r in refs]);entry=dict(count=count,masked=masked,reference_reverse=distribution(np.linalg.norm(reverse,axis=1)),methods={})
            for name in ['baseline','bodyrk4_0.2','bodyrk4_0.1']:
                f,gpu=solver(name,'gpu');p=points.astype(np.float32)
                for s in reversed(ss):p+=f(cases_from_points(p,s[4],s[:2],s[2:4],masked))
                end=p.copy()
                for s in ss:p+=f(cases_from_points(p,s[4],s[2:4],s[:2],masked))
                entry['methods'][name]=dict(position_error=distribution(np.linalg.norm(end-reference,axis=1)),reverse_error=distribution(np.linalg.norm(p-points,axis=1)),invalid=int((~np.isfinite(end).all(axis=1)).sum()))
            result['composition'].append(entry);print(json.dumps(entry),flush=True);(ROOT/'experiments/stress_composition.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/'composition_inputs.npz',points=points,strokes=strokes);verify_frozen()

if __name__=='__main__':main()
