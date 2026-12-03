import numpy as np
from mixwell.reference import invariant

def distribution(a):
    a=np.asarray(a,dtype=float);finite=np.isfinite(a);v=a[finite]
    if len(v)==0:return {"count":len(a),"finite":0,"invalid":int((~finite).sum())}
    return dict(count=len(a),finite=int(finite.sum()),invalid=int((~finite).sum()),mean=float(np.mean(v)),rmse=float(np.sqrt(np.mean(v*v))),median=float(np.median(v)),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),max=float(v.max()))

def evaluate(cases,drift,ref,group,ell):
    error=np.linalg.norm(drift-ref,axis=1)/cases[:,2]
    direction=cases[:,4:6].astype(float)-cases[:,6:8];length=np.linalg.norm(direction,axis=1);e=direction/length[:,None]
    def body(p,origin):
        v=(p-origin)/cases[:,2,None]
        return np.column_stack((np.sum(v*e,axis=1),-e[:,1]*v[:,0]+e[:,0]*v[:,1]))
    q0=body(cases[:,:2].astype(float),cases[:,6:8]);q1=body(cases[:,:2].astype(float)+drift,cases[:,4:6])
    ih=np.abs(invariant(q1)-invariant(q0))
    result=dict(position=distribution(error),invalid=int((~np.isfinite(drift).all(axis=1)).sum()),groups={},worst=[])
    for L in np.unique(ell):
        for g in np.unique(group):
            for m in [0,1]:
                s=(ell==L)&(group==g)&(cases[:,3]==m)
                result["groups"][f"{L:g}/{g}/mask{m}"]={"position":distribution(error[s]),"invariant":distribution(ih[s])}
    for i in np.argsort(np.nan_to_num(error,nan=np.inf))[-10:][::-1]:
        result["worst"].append(dict(index=int(i),input=cases[i].tolist(),group=str(group[i]),ell=float(ell[i]),error=float(error[i]),drift=drift[i].tolist(),reference=ref[i].tolist()))
    return result

def geometry(cases,solver,steps=(.01,.003,.001)):
    c=np.array(cases,dtype=float);eps=c[:,2];records={}
    for h in steps:
        columns=[]
        for axis in [0,1]:
            cp=c.copy();cm=c.copy();cp[:,axis]+=h*eps;cm[:,axis]-=h*eps
            columns.append((solver(cp)-solver(cm))/(2*h*eps[:,None]))
        J=np.stack(columns,axis=-1)+np.eye(2);det=np.linalg.det(J)
        records[str(h)]={"error":distribution(np.abs(det-1)),"det_nonpositive":int((det<=0).sum()),"det":det.tolist()}
    d=solver(c);rev=c.copy();rev[:,:2]+=d;rev[:,4:6]=c[:,6:8];rev[:,6:8]=c[:,4:6]
    reverse=np.linalg.norm(d+solver(rev),axis=1)/eps
    return dict(area=records,reverse=distribution(reverse),reverse_values=reverse.tolist())
