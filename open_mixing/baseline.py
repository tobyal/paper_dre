"""Replay inherited independent single-stroke and actual official pattern controls."""
import hashlib
import json
import subprocess
import time
import numpy as np
from PIL import Image
from open_mixing import ROOT
from mixwell.gpu.runner import GPU
from round3.bench.cases import generate
from round3.bench.reference_cache import reference
from round3.bench.metrics import distribution
from round3.render.runner import Renderer
from round3.configs.methods import method


def main():
    c, regions, lengths = generate(352, 'validation')
    ideal, mi = reference(c, dict(family='ideal', rc=10.,r0=5.), workers=8)
    compact, mc = reference(c, method(), workers=8)
    g = GPU(full=True)
    rows = []
    raw = dict(cases=c, regions=regions, lengths=lengths, ideal=ideal, compact=compact)
    from round3.bench.cases import mask
    for name, operation, use_mask, truth in [('official_midpoint','drift',False,ideal),('official_mask','drift',True,ideal*mask(c)[:,None]),('published_newton','newton',False,ideal)]:
        q = c.copy()
        q[:,3] = use_mask
        out, times = g.run(q, operation, timing=True, warmup=2, repeats=5)
        raw[name] = out
        rows.append(dict(method=name, normalized=distribution(np.linalg.norm(out-truth,axis=1)/c[:,2]), gpu_ms=times))
    # The published fitted infinite shear targets cylinder drift. Compare only
    # positive nonzero offsets, using an independent finite-tail quadrature.
    from round3.reference.ode import drift_integral
    c_line = np.zeros((32,8),'f4')
    c_line[:,1] = np.geomspace(.006,16,len(c_line))
    c_line[:,2] = 1
    line,times = g.run(c_line,'line',timing=True,warmup=2,repeats=5)
    line_truth = np.array([drift_integral(float(y),dict(family='ideal',rc=10.,r0=5.))[0] for y in c_line[:,1]])
    raw.update(line=line, line_truth=line_truth, line_inputs=c_line)
    rows.append(dict(method='official_infinite_fit', absolute_magnitude=distribution(abs(abs(line[:,0])-line_truth)),gpu_ms=times))
    g.ctx.release()
    renderer = Renderer()
    images = []
    folder = ROOT/'outputs/baseline'
    folder.mkdir(parents=True,exist_ok=True)
    for scene in ['single','nonpareil','birdwing','random20']:
        for name,s,a in [('official_mask',None,.1),('r3_world64',method('world64'),.05)] if scene in ['single','random20'] else [('official_mask',None,.1)]:
            m, rgb, field = renderer.render(scene,name,s,192,128,4,a,3,save=False)
            Image.fromarray(np.uint8(np.clip(rgb[:,:,:3],0,1)*255+.5)).save(folder/f'{scene}-{name}.png')
            raw[f'{scene}_{name}_rgb'] = rgb
            images.append(m)
    np.savez_compressed(ROOT/'experiments/baseline_raw.npz',**raw)
    pdfs = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT.parent/'data/papers').glob('mixwell-2026-*.pdf')}
    data = dict(rows=rows, image_runs=images, ideal_reference=mi, compact_reference=mc, source_pdfs=pdfs, renderer=renderer.ctx.info['GL_RENDERER'], environment=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,memory.used,utilization.gpu','--format=csv,noheader'],text=True))
    (ROOT/'experiments/baseline.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(rows,indent=2),flush=True)


if __name__ == '__main__':
    main()
