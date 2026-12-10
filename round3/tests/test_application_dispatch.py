"""Application-driver regression tests added in manifest v2, after invalid output."""
import importlib.util,json
import numpy as np
from round3 import ROOT
from round3.configs.methods import method
from round3.render.runner import SequenceGPU,Renderer

def old_module():
    spec=importlib.util.spec_from_file_location('round3_application_v1',ROOT/'archive/application_v1/render/runner.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def test_batched_sequence_preserves_short_discrete_composition():
    old=old_module();g=SequenceGPU(stroke_batch=4);legacy=old.SequenceGPU(g.ctx);p=np.load(ROOT/'data/application/cross-202612104.npz')['points'][1000:1128];st=json.loads((ROOT/'data/application/cross-202612104.json').read_text())[:12]
    for s in [method(),method('world64')]:
        a=legacy.run(p,st,'compact',s,.05,3);b=g.run(p,st,'compact',s,.05,3);assert np.array_equal(a,b)

def test_dense_thousand_strokes_preserves_exterior_and_writes_output():
    g=SequenceGPU();p=np.load(ROOT/'data/application/cross-202612104.npz')['points'];st=json.loads((ROOT/'data/application/cross-202612104.json').read_text());q=g.run(p,st,'selected',method('world64'),.05,3)
    outside=np.max(abs(p),axis=1)>2;assert np.array_equal(q[outside],p[outside]);assert np.any(q[~outside]!=p[~outside]);assert np.isfinite(q).all()

def test_tiled_supersampling_preserves_original_colors_and_fields():
    old=old_module();new=Renderer();legacy=old.Renderer(new.ctx)
    for s in [method(),method('world64')]:
        _,a,af=legacy.render('cross','test',s,32,32,4,.05,3,save=False);_,b,bf=new.render('cross','test',s,32,32,4,.05,3,save=False)
        assert np.array_equal(a,b);assert np.array_equal(af,bf)
