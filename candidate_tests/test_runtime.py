import subprocess,sys
import numpy as np
from mixwell.candidates import run
from mixwell.baseline.cpu import cases_from_points,run as base

def test_baseline_control_identical():
    c=cases_from_points(np.random.default_rng(17).uniform(-3,3,(128,2)),.2,[-1,0],[1,0],True)
    np.testing.assert_array_equal(base(c)[0],run(c,'midpoint_0.1')[0])

def test_finalist_contracts():
    for name in ['bodyrk4_0.2','bodyrk4_0.1']:
        c=cases_from_points([[0,0]],1,[2,0],[0,0]);np.testing.assert_allclose(run(c,name)[0],[[2,0]],atol=3e-5)
        c[:,4:6]=c[:,6:8];np.testing.assert_array_equal(run(c,name)[0],0)

def test_lut_import_after_native_compile():
    # Native libraries must not shadow their Python modules on the next process.
    code="from mixwell.candidates import run;from mixwell.baseline.cpu import cases_from_points;c=cases_from_points([[1,.5]],1,[2,0],[0,0]);[run(c,n) for n in ['lut256','lutcubic256','hybridcubic256']]"
    for _ in range(2):subprocess.run([sys.executable,'-c',code],check=True)
