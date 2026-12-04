import numpy as np
from round2.kernels.spec import spec
from round2.solvers.runtime import CPU
from round2.gpu.runner import GPU
from round2.reference.ode import flow
from round2.bench.cases import body

def test_rotated_long_stroke_precision_ablation():
    base=spec('bernstein',a=[.13437948281744821,.04548825115246455,.8201322660300873]);s=dict(base,coordinates='float64',compensated=True)
    cases=np.array([[3756.396484375,-1345.886474609375,1000,0,381201.46875,325052.96875,3000,-2000],[1e-5,1e-9,1,0,100,0,0,0],[0,20,1,0,100,0,0,0]],'f4')
    cpu=CPU(s,'float32').run(cases);gpu=GPU().run(cases,s);q,l,e,n=body(cases)
    ref=np.array([flow(x,length,base)['d'] for x,length in zip(q,l)])
    world=cases[:,2,None]*(ref[:,0,None]*e+ref[:,1,None]*n)
    assert np.max(np.linalg.norm(gpu[:,:2]-world,axis=1)/cases[:,2])<2e-4
    assert np.max(np.linalg.norm(gpu[:,:2]-cpu[:,:2],axis=1)/cases[:,2])<2e-5
    assert np.all(gpu[-1,:2]==0)
