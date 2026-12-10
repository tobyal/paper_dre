import numpy as np
from round3.configs.methods import method
from round3.render.runner import Renderer

def test_compound_control_keeps_entire_original_library():
    r=Renderer();_,base,field=r.render('zoom','official_mask',None,32,32,4,save=False)
    for s in [method(),method('world64'),method('mixed','bernstein')]:
        m,rgb,f=r.render('zoom','candidate',s,32,32,4,.05,3,save=False)
        assert not m['candidate_applied'];assert np.array_equal(rgb,base);assert np.array_equal(f,field);assert m['device_query_valid']
