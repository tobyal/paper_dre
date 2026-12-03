import json
import numpy as np
from scipy.optimize import brentq
from mixwell import ROOT
from mixwell.reference.coordinates import recover_y,speed,time_coordinate
from mixwell.reference.ode import invariant
from mixwell.bench.metrics import distribution

def main():
    z=np.load(ROOT/'data/lut/time_cubic_256.npz');xs=z['x'].astype(float);lh=z['logh'].astype(float);tab=z['time'].astype(float);sl=z['slope'].astype(float)
    def t_and_der(x,h,cubic):
        v=np.log(abs(h));j=np.clip(np.searchsorted(lh,v)-1,0,len(lh)-2);w=(v-lh[j])/(lh[j+1]-lh[j]);k=np.clip(np.searchsorted(xs,x)-1,0,len(xs)-2);dx=xs[k+1]-xs[k];u=(x-xs[k])/dx
        a=(1-w)*tab[j,k]+w*tab[j+1,k];b=(1-w)*tab[j,k+1]+w*tab[j+1,k+1]
        if not cubic:return a+(b-a)*u,(b-a)/dx
        sa=(1-w)*sl[j,k]+w*sl[j+1,k];sb=(1-w)*sl[j,k+1]+w*sl[j+1,k+1]
        f=(2*u**3-3*u*u+1)*a+(u**3-2*u*u+u)*dx*sa+(-2*u**3+3*u*u)*b+(u**3-u*u)*dx*sb
        d=((6*u*u-6*u)*a+(3*u*u-4*u+1)*dx*sa+(-6*u*u+6*u)*b+(3*u*u-2*u)*dx*sb)/dx
        return f,d
    def flow(q,ell,cubic):
        h=float(invariant(q));target=t_and_der(q[0],h,cubic)[0]-ell
        x=brentq(lambda x:t_and_der(x,h,cubic)[0]-target,-256,256,xtol=1e-12)
        return np.array([x,float(recover_y(x,h))])
    rng=np.random.default_rng(20261203);points=np.column_stack((rng.uniform(-3,3,128),rng.uniform(.2,2,128)));rows=[]
    for cubic in [False,True]:
        errors=[];area=[];jdev=[]
        for q in points:
            ell=5.;q1=flow(q,ell,cubic);h=float(invariant(q));j0=float(speed(q[0],h))*t_and_der(q[0],h,cubic)[1];j1=float(speed(q1[0],h))*t_and_der(q1[0],h,cubic)[1]
            delta=1e-6;J=np.column_stack([(flow(q+np.eye(2)[i]*delta,ell,cubic)-flow(q-np.eye(2)[i]*delta,ell,cubic))/(2*delta)for i in [0,1]])
            det=np.linalg.det(J);errors.append(abs(det-j0/j1));area.append(abs(det-1));jdev.extend([abs(j0-1),abs(j1-1)])
        rows.append(dict(method='cubic' if cubic else 'linear',samples=len(points),det_ratio_residual=distribution(errors),area_error=distribution(area),j_error=distribution(jdev),scope='f64 evaluation of stored f32 coefficients, excluding fallback and near-axis singular region; independent finite differences'))
    far=[]
    for x,h,L in [(100.,1.,.1),(1000.,1.,.1),(10000.,1.,.1),(100.,10.,1.)]:
        target=time_coordinate(x,h)-L;x1=brentq(lambda z:time_coordinate(z,h)-target,x-2*L-1,x)
        d=x1-x+L;D0=time_coordinate(x,h)-x;D1=time_coordinate(x1,h)-x1
        direct32=float(np.float32(np.float32(x1)-np.float32(x))+np.float32(L));delay32=float(np.float32(D0)-np.float32(D1))
        far.append(dict(x=x,h=h,ell=L,reference_drift_x=d,f32_direct_drift=direct32,f32_delay_drift=delay32,direct_error=abs(direct32-d),delay_error=abs(delay32-d),note='D values independently precomputed in f64 then cast; this diagnoses cancellation, not an online speed candidate'))
    result=dict(R4_01=rows,R2_06=far);(ROOT/'experiments/time_coordinate_diagnostics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
