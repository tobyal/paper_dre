import numpy as np
from mixwell.reference.coordinates import recover_y,axis_flow,quadrature_flow,reduced_flow,time_coordinate,speed
from mixwell.reference.ode import invariant,advect_body

def test_recovery():
    p=np.array([[x,y] for x in [-100,-1,-1e-12,0,1e-12,1,100] for y in [-1,-1e-12,0,1e-12,1]])
    np.testing.assert_allclose(recover_y(p[:,0],invariant(p)),p[:,1],atol=1e-26,rtol=3e-15)

def test_axis_long():
    for x in [-10,-1,-1e-8,0,1e-8,1,10]:
        for ell in [1,20,100,500]:
            q,_=advect_body([x,0],ell,rtol=1e-12,atol=1e-14,max_step=.1)
            a=axis_flow(x,ell)
            np.testing.assert_allclose(q[0],a,rtol=3e-10,atol=1e-13)
            if x>0:assert q[0]>0

def test_three_independent_solvers():
    for q in [[1,.5],[-1,.1],[0,1e-8],[1e-8,2e-8],[10,1e-5],[1,-1e-7]]:
        for ell in [.1,5,50]:
            a,_=advect_body(q,ell,rtol=1e-12,atol=1e-14,max_step=.1)
            b=quadrature_flow(q,ell);c=reduced_flow(q,ell)
            np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-8)
            np.testing.assert_allclose(a,c,atol=1e-6,rtol=1e-8)

def test_T_derivative():
    for x,h in [(.2,.4),(5,.1),(-2,1e-5)]:
        dx=1e-4;der=(time_coordinate(x+dx,h)-time_coordinate(x-dx,h))/(2*dx)
        assert abs(der*speed(x,h)-1)<2e-7
