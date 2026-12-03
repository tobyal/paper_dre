import numpy as np
from mixwell.baseline.patterns import rdline,nonpareil,gelgit,triwave
from mixwell.baseline.cpu import cases_from_points
from mixwell.gpu import GPU

def test_piecewise_line_and_combs():
    gpu=GPU();p=np.column_stack((np.zeros(101),np.linspace(-1.5,1.5,101)))
    c=cases_from_points(p,.1,[.35,7],[0,0])
    for operation,f in [('line',lambda p:np.column_stack((rdline(p[:,1],.1),np.zeros(len(p))))),('nonpareil',lambda p:nonpareil(p,.1,.35,7)),('gelgit',lambda p:gelgit(p,.1,.35,7))]:
        actual,_=gpu.run(c,operation)
        np.testing.assert_allclose(actual,f(c[:,:2].astype(float)),atol=1e-5,rtol=1e-4)

def test_triwave_reverse_composition():
    gpu=GPU();p=np.array([[.1,.1],[.3,-.2],[-.4,.3],[.5,20]])
    c=cases_from_points(p,.035,[.8,.18],[0,0]);d,_=gpu.run(c,'triwave')
    target=np.array([triwave(row[:2],row[2],row[4],row[5]) for row in c])
    np.testing.assert_allclose(d,target,atol=2e-5,rtol=1e-4)

def test_parallel_shears_commute_and_preserve_area():
    p=np.array([[.1,.3],[-.2,.1],[2.,.07]]);a=nonpareil(p,.1,.35,7);b=gelgit(p,.1,.35,7)
    np.testing.assert_allclose(a+gelgit(p+a,.1,.35,7),b+nonpareil(p+b,.1,.35,7),atol=1e-15)
    h=1e-5
    dx=(nonpareil(p+[h,0],.1,.35,7)-nonpareil(p-[h,0],.1,.35,7))/(2*h)
    dy=(nonpareil(p+[0,h],.1,.35,7)-nonpareil(p-[0,h],.1,.35,7))/(2*h)
    np.testing.assert_allclose(np.linalg.det(np.stack((dx,dy),axis=-1)+np.eye(2)),1,atol=1e-12)
