"""Record an inherited control's nonfinite coordinates without changing it."""
import hashlib,json,time
import numpy as np
from PIL import Image
from round3 import ROOT
from round3.bench.decisions import provisional
from round3.configs.methods import method
from round3.render.runner import Renderer
from round3.scripts.images import crops

def main():
    record=ROOT/'configs/failed_control_recording.json';assert not record.exists()
    rows=json.loads((ROOT/'experiments/images.json').read_text());assert len(rows)==55
    record.write_text(json.dumps(dict(phase='Before remaining five control attempts and fresh heldout',purpose='Record known original-library nonfinite coordinates as explicit failed controls; no upstream, candidate, scene, reference or threshold changes',source_sha256=hashlib.sha256((ROOT/'scripts/complete_images.py').read_bytes()).hexdigest(),driver_manifest_sha256=hashlib.sha256((ROOT/'configs/application_driver_manifest_v4.json').read_bytes()).hexdigest(),previous_images_sha256=hashlib.sha256((ROOT/'experiments/images.json').read_bytes()).hexdigest(),existing_completed=55),indent=2))
    choice=provisional();r=Renderer();methods=[('official_mask',None,.1,2),('original_unmasked',None,.1,2),('mixed',method(),.1,3),('selected',choice['kernel'],choice['alpha'],choice['events']),('bernstein_mixed',method('mixed','bernstein'),.05,3)]
    for label,s,a,e in methods:
        start=time.perf_counter();r.prepare('zoom',label,s,1920,1080,16,a,e);prep=time.perf_counter()-start;t=time.perf_counter();queries=r.dispatch(measure=True);r.ctx.finish();compute=time.perf_counter()-t;t=time.perf_counter();rgb,field=[np.frombuffer(b.read(),dtype='f4').reshape(1080,1920,4).copy() for b in r.bufs];read_s=time.perf_counter()-t;gl=r.ctx.error
        assert gl=='GL_NO_ERROR' and np.any(field[:,:,:2]!=0)
        invalid=int(np.sum(~np.isfinite(field).all(axis=2)));invalid_color=int(np.sum(~np.isfinite(rgb).all(axis=2)));valid_timer=all(0<q<4294967295 for q in queries)
        folder=ROOT/'outputs/images'/f'zoom-{label}-1920x1080-16spp';folder.mkdir(parents=True,exist_ok=True);t=time.perf_counter();col=np.clip(np.nan_to_num(rgb[:,:,:3],nan=0),0,1);srgb=np.where(col<=.0031308,12.92*col,1.055*col**(1/2.4)-.055);Image.fromarray(np.uint8(srgb*255+.5)).save(folder/'image.png');np.savez_compressed(folder/'fields.npz',rgb=rgb[:,:,:3],field=field)
        m=dict(driver_version=4,candidate_applied=False,scene='zoom',method=label,kernel=s,alpha=a,events=e,width=1920,height=1080,spp=16,prepare_seconds=prep,compile_seconds=r.compile_s,device_ms=sum(queries)/1e6 if valid_timer else None,device_query_valid=valid_timer,device_query_ns=queries,compute_wall_seconds=compute,read_seconds=read_s,encode_seconds=time.perf_counter()-t,offline_seconds=time.perf_counter()-start,finite=not(invalid or invalid_color),invalid_field_pixels=invalid,invalid_color_pixels=invalid_color,status='FAILED_NONFINITE_CONTROL' if invalid or invalid_color else 'COMPLETE',gl_error=gl,precision='Complete inherited official library; identical compound control for all labels',input_sampling='Original 1920x1080 float32 subpixels at 16 spp',failure_policy='Raw nonfinite field preserved. PNG contains actual finite colors and is diagnostic, not evidence of a valid map.')
        (folder/'metrics.json').write_text(json.dumps(m,indent=2));rows.append(m);(ROOT/'experiments/images.json').write_text(json.dumps(rows,indent=2));print(label,m['status'],invalid,flush=True)
    r.ctx.release();crops();(ROOT/'experiments/images_complete.json').write_text(json.dumps(dict(completed=True,attempts=len(rows),finite=sum(x['finite'] for x in rows),failed=sum(not x['finite'] for x in rows),failure_kind='Original compound control nonfinite fields explicitly retained')))

if __name__=='__main__':main()
