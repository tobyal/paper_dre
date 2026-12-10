import numpy as np
from round3.bench.cases import body,REGIONS
from round3.reference.ode import radial

def distribution(x):
    x=np.asarray(x);good=np.isfinite(x);v=x[good]
    if not len(v):return dict(invalid=int(len(x)))
    return dict(n=len(x),invalid=int(np.sum(~good)),mean=float(v.mean()),rmse=float(np.sqrt(np.mean(v*v))),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),max=float(v.max()),worst_index=int(np.nanargmax(np.where(good,x,np.nan))))

def grouped(err,c,regions,lengths):
    out=[]
    for i,name in enumerate(REGIONS):
        for ell in np.unique(lengths):
            idx=(regions==i)&(lengths==ell)
            if np.any(idx):out.append(dict(region=name,length=float(ell),**distribution(err[idx])))
    return out

def geometry(c,run,s,dtype='float64'):
    c=np.asarray(c,dtype=float);d=run(c)[:,:2];eps=c[:,2];rev=c.copy();rev[:,:2]+=d;rev[:,4:6]=c[:,6:8];rev[:,6:8]=c[:,4:6]
    reverse=np.linalg.norm(d+run(rev)[:,:2],axis=1)/eps
    # Finite differences evaluate the COMPLETE discrete map, including adaptive dt and events.
    hs=[1e-3,3e-4,1e-4] if dtype=='float32' else [1e-4,3e-5,1e-5]
    matrices=[]
    for h in hs:
        cols=[]
        for k in range(2):
            plus=c.copy();minus=c.copy();plus[:,k]+=eps*h;minus[:,k]-=eps*h
            col=(run(plus)[:,:2]-run(minus)[:,:2])/(2*eps*h)[:,None];col[:,k]+=1;cols.append(col)
        matrices.append(np.stack(cols,axis=-1))
    mats=np.array(matrices);det=np.linalg.det(mats);sv=np.linalg.svd(mats[1],compute_uv=False);cond=sv[:,0]/np.maximum(sv[:,1],1e-30)
    spread=np.max(np.abs(det-det[1]),axis=0)
    from round3.reference.geometry import qualify
    reference_geometry=qualify(c,s,dtype)
    trusted=(reference_geometry[:,0]>0)&np.isfinite(det[1])&(cond<1e8)&(spread<.02)
    q,l,e,n=body(c);dn=d/eps[:,None];dq=np.c_[np.sum(dn*e,axis=1),np.sum(dn*n,axis=1)];q1=q+dq;q1[:,0]-=l
    def H(points):return np.array([p[1]*radial(np.linalg.norm(p),s)[3] for p in points])
    invariant=np.abs(H(q1)-H(q))
    # Semigroup in world coordinates: first inverse b -> midpoint, then midpoint -> a.
    first=c.copy();second=c.copy();mid=(c[:,4:6]+c[:,6:8])/2;first[:,4:6]=mid
    d1=run(first)[:,:2];second[:,:2]+=d1;second[:,6:8]=mid
    semigroup=np.linalg.norm(d1+run(second)[:,:2]-d,axis=1)/eps
    summary=dict(reverse=distribution(reverse),area=distribution(np.abs(det[1,trusted]-1)),area_all=distribution(np.abs(det[1]-1)),trusted_count=int(trusted.sum()),reference_qualified_count=int(np.sum(reference_geometry[:,0]>0)),n=len(c),folds_all=int(np.sum(det[1]<=0)),folds_trusted=int(np.sum(det[1,trusted]<=0)),invariant=distribution(invariant),semigroup=distribution(semigroup),condition=distribution(cond),fd_scales=hs)
    return summary,dict(reverse=reverse,det=det,condition=cond,trusted=trusted,reference_geometry=reference_geometry,invariant=invariant,semigroup=semigroup,singular_values=sv)
