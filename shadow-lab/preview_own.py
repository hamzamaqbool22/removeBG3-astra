"""Local CPU preview of Vehicle Studio's premium shadow, white by default."""
import argparse
import hashlib
import os
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageOps
LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
sys.path[:0] = [str(LAB/'flux_gps'), str(ROOT)]
from run import own_shadow, EXTENSIONS
from common import composite, write_json
from vehicle_pipeline.segmentation import Segmenter, refine_mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', nargs='?', type=Path, default=ROOT/'images')
    p.add_argument('--background', type=Path, help='Optional backdrop instead of white')
    p.add_argument('--model', choices=['birefnet-general','u2net','u2netp'], default='birefnet-general')
    args = p.parse_args()
    paths = sorted(x for x in args.source.iterdir() if x.suffix.lower() in EXTENSIONS and x.is_file()) if args.source.is_dir() else [args.source]
    if not paths: p.error('No photos in the source folder')
    bg = None
    if args.background:
        with Image.open(args.background) as im:
            bg = ImageOps.exif_transpose(im).convert('RGB')
    out = LAB/'previews'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    cache = LAB/'.preview-masks'
    cache.mkdir(exist_ok=True)
    os.environ['INFERENCE_DEVICE']='cpu'
    os.environ['NUMBA_CACHE_DIR']=str(cache/'numba')
    session = None
    print('Results',out,flush=True)
    for index,path in enumerate(paths,1):
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
        key = hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()+args.model.encode()+
            os.environ.get('SEGMENTATION_MODE','auto').encode()+(ROOT/'vehicle_pipeline/segmentation.py').read_bytes()).hexdigest()
        mask_file = cache/(key+'.png')
        if not mask_file.exists():
            if session is None: session=Segmenter(model=args.model,memory_mode='lean')
            Image.fromarray(refine_mask(session.predict(np.asarray(rgb)))).save(mask_file)
        alpha = Image.open(mask_file).convert('L')
        item = out/f'{index:03d}-{path.stem}'
        item.mkdir(parents=True)
        clean = (ImageOps.fit(bg,rgb.size,method=Image.Resampling.LANCZOS)
                 if bg is not None else Image.new('RGB',rgb.size,'white'))
        rgb.save(item/'00-original.png')
        alpha.save(item/'01-original-mask.png')
        clean.save(item/'05-clean-background.png')
        composite(rgb,alpha,clean).save(item/'without-shadow.png')
        report=own_shadow(item)
        write_json(item/'report.json',dict(report,model=args.model,source=str(path),background=str(args.background or "white")))
        print(path.name,report['mode'],flush=True)


if __name__=='__main__':main()
