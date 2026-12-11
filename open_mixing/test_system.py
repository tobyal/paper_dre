"""Integration checks for animated cell transitions and progressive output."""
import numpy as np
from open_mixing.pipeline import Pipeline, RenderJob
from open_mixing.fused import FusedJob
from open_mixing.scenes import scene, VIEWS


def test_ordered_grid_preserves_points_crossing_cells():
    gpu=Pipeline()
    st,k=scene('comb')
    p=np.random.default_rng(81).uniform(-.8,.8,(2048,2)).astype('f4')
    args=(gpu,st,k,(96,64),VIEWS['overview'],'official')
    scan,_=RenderJob(*args,'scan').map(p)
    job=RenderJob(*args,'grid64')
    indexed,n=job.map(p)
    assert np.count_nonzero(np.any(np.floor(scan*job.scale)!=np.floor(p*job.scale),axis=1))>100
    assert np.array_equal(scan,indexed)
    assert n.mean()<len(st)/2


def test_fused_progression_matches_staged_restart_in_independent_crop():
    gpu=Pipeline()
    st,k=scene('curve')
    args=(gpu,st,k,(96,65),VIEWS['crop'])
    fixed=RenderJob(*args,'official','scan')
    fused=FusedJob(*args,'grid64')
    fused.advance(1)
    a,m=fused.advance(8)
    b,_=fixed.advance(8,restart=True)
    assert m['finite']
    assert np.array_equal(a,b)
