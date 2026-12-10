import numpy as np
from round3.render.runner import SequenceGPU
from round3.configs.methods import method

def test_failed_sample_remains_nan_and_does_not_corrupt_other_points():
    p=np.array([[np.nan,np.nan],[10.,10.],[.1,.2]])
    strokes=[dict(a=[-.1,0],b=[.1,0],eps=.025)]*40
    out=SequenceGPU(stroke_batch=8).run(p,strokes,'compact',method('world64'),.05,3)
    assert np.isnan(out[0]).all();assert np.array_equal(out[1],p[1]);assert np.isfinite(out[2]).all()
