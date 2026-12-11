"""Render an ordered width/radius path history against an immutable source."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from open_mixing.experiment import save_image
from open_mixing.fused import FusedJob
from open_mixing.pipeline import Pipeline, RenderJob
from open_mixing.scenes import SCENES, scene


def read_strokes(path):
    rows=json.loads(Path(path).read_text())
    if not isinstance(rows,list) or not rows:
        raise ValueError('Stroke JSON must contain a nonempty list')
    a=np.zeros((len(rows),8),'f4')
    for i,stroke in enumerate(rows):
        a[i,:4]=[*stroke['a'],*stroke['b']]
        a[i,4]=stroke['eps']
    return a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--scene',choices=SCENES)
    group.add_argument('--strokes',type=Path,help='JSON list with a, b and eps per segment')
    p.add_argument('--texture',type=Path,help='Source image in sRGB, repeated over [-1,1]^2')
    p.add_argument('--size',type=int,nargs=2,default=[384,256],metavar=('W','H'))
    p.add_argument('--region',type=float,nargs=4,default=[-1,1,-1,1],metavar=('XMIN','XMAX','YMIN','YMAX'))
    p.add_argument('--spp',type=int,nargs='+',default=[1,4,16])
    p.add_argument('--method',choices=['fused_grid64','fused_scan','official','mixed','world64','dipole'],default='fused_grid64')
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if min(args.size)<=0 or not np.isfinite(args.region).all() or args.region[0]>=args.region[1] or args.region[2]>=args.region[3]:
        p.error('Use positive image dimensions and ordered finite region bounds')
    if not args.spp or args.spp!=sorted(set(args.spp)) or min(args.spp)<1 or max(args.spp)>256:
        p.error('Use strictly increasing sample counts from 1 to 256')
    st,kind=scene(args.scene) if args.scene else (read_strokes(args.strokes),0)
    args.output.mkdir(parents=True,exist_ok=True)
    cold_start=time.perf_counter()
    gpu=Pipeline()
    if args.texture:
        with Image.open(args.texture) as im:
            rgb=np.asarray(im.convert('RGB'),dtype='f4')/255
        rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4).astype('f4')
        # Source row zero is image top in both readback and world mapping.
        pixel_data=np.ascontiguousarray(rgb[::-1])
        gpu.image.release()
        gpu.image=gpu.ctx.texture((rgb.shape[1],rgb.shape[0]),3,pixel_data.tobytes(),dtype='f4')
        gpu.image.filter=(9729,9729)
        kind=2
    common=(gpu,st,kind,tuple(args.size),tuple(args.region))
    job=FusedJob(*common,args.method.split('_',1)[1]) if args.method.startswith('fused_') else RenderJob(*common,args.method,'grid64')
    result=dict(method=args.method,size=args.size,region=args.region,history_size=len(st),
                cold_seconds=time.perf_counter()-cold_start,index_bytes=job.index_bytes,
                index_build_seconds=job.index_seconds,device_buffer_bytes=job.device_buffer_bytes,progress=[])
    for spp in args.spp:
        rgb,meta=job.advance(spp)
        if not meta['finite']:
            raise RuntimeError(f'Nonfinite mapped sample at {spp} spp for {args.method}')
        t=time.perf_counter()
        save_image(args.output/f'{spp}spp.png',rgb)
        meta['encode_save_ms']=(time.perf_counter()-t)*1000
        result['progress'].append(dict(spp=spp,**meta))
    job.close()
    (args.output/'run.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
