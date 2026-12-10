import numpy as np
import pytest
from round3.configs.methods import method,MODES
from round3.gpu.runner import GPU
from round3.solvers.runtime import CPU
from round3.reference.ode import flow
from round3.bench.cases import body

@pytest.fixture(scope='module')
def gpu():return GPU()

@pytest.mark.parametrize('mode',MODES)
def test_rotated_near_axis_reference(gpu,mode):
    c=np.array([[-29.432653427124023,15.574496269226074,1,0,-55.68450164794922,29.46584701538086,0,0]],dtype='f4')
    s=method(mode);q,l,e,n=body(c);r=flow(q[0],l[0],s,tight=True)['d'];truth=r[0]*e[0]+r[1]*n[0]
    actual=gpu.run(c,s,.1,3);assert np.linalg.norm(actual[0,:2]-truth)<2e-4;assert actual[0,5]==0

@pytest.mark.parametrize('mode',MODES)
def test_exterior_zero_and_zero_length(gpu,mode):
    c=np.array([[0,10,1,0,20,0,0,0],[20,10,1,0,20,0,0,0],[-10,0,1,0,20,0,0,0],[1,2,1,0,3,4,3,4]],dtype='f4')
    out=gpu.run(c,method(mode),.1,3);assert np.array_equal(out[:,:2],np.zeros((4,2)))

def test_tail_skip_matches_entry_discrete_solution(gpu):
    rng=np.random.default_rng(541);c=np.zeros((96,8));c[:,:2]=rng.uniform([-5,.2],[15,9],(96,2));c[:,2]=1;c[:,4]=150
    s=method('world64');a=gpu.run(c,s,.05,1);b=gpu.run(c,s,.05,3)
    assert np.max(np.linalg.norm(a[:,:2]-b[:,:2],axis=1))<2e-12
    assert np.all(b[:,2]<=a[:,2]);assert b[:,2].sum()<a[:,2].sum();assert np.all(b[:,4]==0)

def test_gpu_double_matches_cpu_independent_compilation(gpu):
    c=np.array([[2,.02,1,0,12,0,0,0],[8,7,1,0,30,0,0,0],[-4,2,.4,0,2,1,-1,3]],dtype=float);s=method('world64')
    a=gpu.run(c,s,.1,3);b=CPU(s).run(c,.1,3)
    assert np.max(abs(a[:,:2]-b[:,:2]))<1e-10

def test_nonfinite_rejected(gpu):
    c=np.zeros((1,8));c[:,2]=1;c[0,0]=np.nan
    with pytest.raises(ValueError):gpu.run(c,method())
