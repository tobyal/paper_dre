import numpy as np
import pytest
from round2.kernels.spec import spec,radial,velocity_body,velocity_world
from round2.reference.ode import radial as radial_ref,field,flow,axis_time,drift_integral
from round2.solvers.runtime import CPU

@pytest.mark.parametrize('family',['ideal','quintic','cubic','septic','wendland','bernstein'])
def test_independent_radial(family):
    s=spec(family,a=[.2,.7,.1] if family=='bernstein' else None)
    r=np.r_[0,np.geomspace(1e-14,4.99,45),np.linspace(5,10,150),10.001,100]
    a,b=radial(r,s);expected=np.array([radial_ref(x,s)[:2] for x in r])
    np.testing.assert_allclose(np.c_[a,b],expected,atol=1e-13,rtol=1e-11)
    assert np.all(b<=1e-13)

@pytest.mark.parametrize('family',['ideal','quintic','wendland','bernstein'])
def test_analytic_derivative_and_divergence(family):
    s=spec(family,a=[.1,.3,.6] if family=='bernstein' else None)
    for q in [[.2,.3],[6.,2.],[9.9,.1],[-.03,.002]]:
        q=np.array(q);v,u,j=field(q,s,jac=True);fd=np.column_stack([(field(q+np.eye(2)[k]*1e-5,s)[0]-field(q-np.eye(2)[k]*1e-5,s)[0])/2e-5 for k in range(2)])
        np.testing.assert_allclose(j,fd,atol=1e-7,rtol=1e-6);assert abs(np.trace(j))<1e-12

def test_guard_identity():
    s=spec('ideal');g=.1
    for q in [[.03,.04],[.2,-.01],[1.,2.]]:
        x,y=q;r2=x*x+y*y;r=np.sqrt(r2);z=np.sqrt(1+r2);rg=r2/np.sqrt(max(r2,g))
        A=1-rg*(r2+2)/z**3;B=1/np.sqrt(max(r2,g))/z**3
        old=np.array([A+B*x*x-1,B*x*y]);new=field(q,s,g=g)[0]
        np.testing.assert_allclose(old,new,atol=2e-16)

def test_axis_quadrature():
    s=spec('quintic');q=np.array([2.,0.]);r=flow(q,8,s,tight=True)
    assert r['q'][0]>0
    assert abs(axis_time(2,r['q'][0],s)-8)<1e-9

def test_candidate_events_and_limits():
    s=spec();c=np.array([[12,.5,1,0,50,0,0,0],[3,.1,1,0,20,0,0,0],[0,11,1,0,20,0,0,0],[0,0,1,0,0,0,0,0]],float)
    cpu=CPU(s);r=cpu.run(c,.05,2)
    for i in range(2): np.testing.assert_allclose(r[i,:2],flow(c[i,:2],c[i,4],s,tight=True)['d'],atol=1e-6)
    assert np.all(r[2:,:2]==0);assert r[0,3]>0;assert r[0,4]==22
    with pytest.raises(ValueError):cpu.run(c*np.nan)

def test_gpu_cpu_equivalence():
    from round2.gpu.runner import GPU
    c=np.array([[6,.5,1,0,50,0,0,0],[3,.1,1,0,20,0,0,0],[0,11,1,0,20,0,0,0],[0,0,1,0,0,0,0,0]],'f4')
    s=spec();a=CPU(s,'float32').run(c);b=GPU().run(c,s)
    np.testing.assert_allclose(a[:,:2],b[:,:2],atol=5e-6,rtol=1e-5)
