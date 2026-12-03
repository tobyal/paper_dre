import numpy as np
import pytest
from mixwell.baseline import kernel, reverse_drift, advect_body
from mixwell.baseline.cpu import cases_from_points,run
from mixwell.reference import ideal_kernel,invariant,mask_weight
from mixwell.reference.ode import advect_body as ref_body,reverse_drift as ref_drift
from mixwell.gpu import GPU

@pytest.fixture(scope="module")
def gpu():return GPU()

def test_kernel_independent():
    r=np.random.default_rng(71).normal(size=(300,2))*3
    np.testing.assert_allclose(kernel(r),ideal_kernel(r),atol=8e-16,rtol=1e-12)
    np.testing.assert_array_equal(kernel([0,0]),np.eye(2))

def test_kernel_symmetries_scale_eigenvalues():
    r=np.array([.7,1.2]);ang=.63;Q=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    np.testing.assert_allclose(kernel(Q@r),Q@kernel(r)@Q.T,atol=1e-15)
    np.testing.assert_allclose(kernel(-r),kernel(r),atol=1e-15)
    for eps in [.001,1,1000]:np.testing.assert_allclose(kernel(eps*r,eps),kernel(r),atol=1e-15)
    R=np.linalg.norm(r);f=1-R/np.hypot(1,R);fp=-1/(1+R*R)**1.5
    np.testing.assert_allclose(np.linalg.eigvalsh(kernel(r)),[f+R*fp,f],atol=1e-15)
    ratio=np.linalg.norm(ideal_kernel([100,0]))/np.linalg.norm(ideal_kernel([200,0]))
    assert abs(ratio-4)<.002

def test_divergence_away_from_cusp():
    p=np.array([.8,.6]);h=1e-5
    dx=(ideal_kernel(p+[h,0])-ideal_kernel(p-[h,0]))/(2*h)
    dy=(ideal_kernel(p+[0,h])-ideal_kernel(p-[0,h]))/(2*h)
    np.testing.assert_allclose(dx[0,:]+dy[1,:],0,atol=2e-9)

def test_sign_center_identity():
    np.testing.assert_allclose(reverse_drift([0,0],1,[2,0],[0,0],"official_f64_port"),[2,0],atol=1e-14)
    np.testing.assert_array_equal(reverse_drift([.1,.2],1,[1,2],[1,2],masked=True),[0,0])
    np.testing.assert_allclose(ref_drift([0,0],1,[2,0],[0,0])[0],[2,0],atol=1e-14)
    assert np.linalg.norm(ref_drift([1e4,1e4],1,[2,0],[0,0])[0])<1e-7

def test_reference_convergence_and_invariant():
    for p in [[2,.4],[-1,.3],[.001,1e-6],[10,1e-4],[0,0],[1,0],[-1,0]]:
        q,_=ref_body(p,5);qt,_=ref_body(p,5,rtol=1e-12,atol=1e-14,max_step=.2)
        np.testing.assert_allclose(q,qt,atol=2e-8,rtol=1e-8)
        assert abs(invariant(q)-invariant(p))<1e-8
    assert ref_body([1,0],20)[0][0]>0

def test_reference_semigroup_and_inverse():
    p=np.array([.7,.4]);q,_=ref_body(p,2)
    np.testing.assert_allclose(ref_body(q,3)[0],ref_body(p,5)[0],atol=2e-9)
    d,_=ref_drift(p,1,[3,0],[0,0]);d2,_=ref_drift(p+d,1,[0,0],[3,0])
    np.testing.assert_allclose(d+d2,0,atol=2e-9)

def test_mask_boundaries():
    p=np.array([[.5,4.9],[.5,5],[.5,7.5],[.5,10],[.5,10.1],[-10,0]])
    np.testing.assert_allclose(mask_weight(p,1,[0,0],[1,0]),[1,1,.5,0,0,0])
    un=reverse_drift(p,1,[1,0],[0,0],"official_f64_port",False)
    ma=reverse_drift(p,1,[1,0],[0,0],"official_f64_port",True)
    np.testing.assert_allclose(ma,un*np.array([1,1,.5,0,0,0])[:,None],atol=2e-15)

def test_invalid():
    for eps in [0,-1,np.nan]:
        with pytest.raises(ValueError):reverse_drift([0,0],eps,[1,0],[0,0])

def test_gpu_kernel(gpu):
    p=np.vstack(([0,0],[1e-15,0],np.random.default_rng(33).normal(size=(128,2))))
    c=cases_from_points(p,1,[1,0],[0,0]);out,_=gpu.run(c,"kernel")
    np.testing.assert_allclose(out.reshape(-1,2,2),kernel(c[:,:2],dtype=np.float32),atol=5e-7,rtol=1e-5)

def test_gpu_port(gpu):
    c=cases_from_points(np.random.default_rng(23).uniform(-3,3,(256,2)),1,[5,0],[0,0])
    a,_=run(c);b,_=gpu.run(c)
    error=np.linalg.norm(a-b,axis=1)
    assert np.quantile(error,.99)<1e-4 and error.max()<1e-3

def test_composition_order():
    p=np.array([.2,.1]);a=np.array([-1,0]);b=np.array([1,0]);c=np.array([0,-1]);d=np.array([0,1])
    def apply(p,a,b):return p+ref_drift(p,.3,a,b)[0]
    assert np.linalg.norm(apply(apply(p,a,b),c,d)-apply(apply(p,c,d),a,b))>.01

def test_line_shear(gpu):
    c=cases_from_points([[1,.3],[2,.3],[1,-.3]],.1,[1,3],[0,0])
    d,_=gpu.run(c,"line")
    np.testing.assert_allclose(d[0],d[1],atol=1e-7)
    np.testing.assert_allclose(d[0],d[2],atol=1e-7)

