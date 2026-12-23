"""Isolated CarShadowNet v1 benchmark. Never uploads images or calls FLUX."""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from common import ROOT
from shadows import save_checked

sys.path.insert(0, str(ROOT))
from vehicle_pipeline.original_shadow import shadow_from_photo

# Apache-2.0 upstream release. Verify the exact source and checkpoint before loading.
REV = '0f20abf2f58f6dc8689e7ac62486b77fe8f28d53'
BASE = f'https://raw.githubusercontent.com/Remove-Background-ai/CarShadowNet/{REV}/'
FILES = {
    'LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
    'model.py': '5112a771f3e4c7bd0de39a0b007679664397919c83eb32db41cbb16ff8418127',
    'predict.py': 'f35485fb57b59a1ae94a2a0f9a911ba51b5d85acef80089a112fb2d324738609',
    'pretrained/v1/20261210-161421_val-car7/shadowNet_v1.pt':
        '7802dcd9025ac10d3de22de0da84cba9d1ef0f9ab470f4189420e97ef3ac4650',
}


def load_model(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        path = cache/Path(name).name
        if not path.exists():
            print('Downloading',name,flush=True)
            with urlopen(BASE+name,timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'Unexpected download for {name}')
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Invalid cache file {path}')
    def module(name):
        spec = importlib.util.spec_from_file_location(name, cache/(name+'.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    net = module('model')
    previous = sys.modules.get('model')
    sys.modules['model'] = net
    try:
        predict = module('predict')
    finally:
        if previous is None:
            del sys.modules['model']
        else:
            sys.modules['model'] = previous
    return net.ShadowUNet.from_checkpoint(cache/'shadowNet_v1.pt'), predict.predict_shadow


def read(path, mode='RGB'):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert(mode))


def cases(run):
    if run is None:
        for photo in sorted((ROOT/'images').glob('*.png')):
            yield photo.stem, photo, None, None, None, None
        return
    manifest = json.loads((run/'manifest.json').read_text())
    for case in manifest['cases']:
        name = case['folder']
        item = run/name
        original = item/'00-original.png'
        if not original.exists():
            original = ROOT/'images'/Path(case['name']).name
        mask = item/'01-original-mask.png'
        background = item/'05-clean-background.png'
        if not background.exists():
            background = run/'backgrounds'/(name+'.png')
        final = item/'final.png'
        if not final.exists():
            final = item/'08-final.png'
        yield name, original, mask if mask.exists() else None, background, final, item/'own.png'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,help='Existing batch directory or latest. Omit for white backgrounds.')
    parser.add_argument('--cache',type=Path,default=ROOT/'.cache/carshadow'/REV)
    parser.add_argument('--masks',type=Path,help='Precomputed masks named <photo stem>.png')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--seg-device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.run == Path('latest'):
        for manifest in sorted((ROOT/'outputs/flux-gps').glob('*/manifest.json'),
                               key=lambda p: p.stat().st_mtime, reverse=True):
            summary = manifest.parent/'summary.json'
            if (summary.exists() and json.loads(summary.read_text()).get('status')=='complete'
                    and json.loads(manifest.read_text()).get('premium')):
                args.run = manifest.parent
                break
        else:
            parser.error('No completed premium run found. Pass --run with a specific path.')
    if args.run:
        print('Saved batch:', args.run, flush=True)
    inputs = list(cases(args.run))
    if not inputs:
        parser.error('No images found')
    for name,photo,mask,bg,final,own in inputs:
        for file in (photo,bg,final):
            if file and not file.is_file():
                parser.error(f'Missing input {file}. Use a saved batch with its original images.')
    out = args.out or ROOT/'outputs/carshadow'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(exist_ok=False,parents=True)
    print('Output:',out,flush=True)
    torch.set_num_threads(4)
    model, predict = load_model(args.cache)
    segmenter = None
    rows = []
    sheet = Image.new('RGB',(4*416,340*len(inputs)),'white')
    draw = ImageDraw.Draw(sheet)
    for i,(name,photo,mask,bg,final,own) in enumerate(inputs):
        original = read(photo)
        if args.masks:
            mask = args.masks/(Path(name).name.split('-',1)[-1]+'.png') if args.run else args.masks/photo.name
        if mask:
            alpha = read(mask,'L')
        else:
            if segmenter is None:
                import os
                os.environ['INFERENCE_DEVICE'] = args.seg_device
                from vehicle_pipeline.segmentation import Segmenter
                segmenter = Segmenter('birefnet-general',threads=4)
            from vehicle_pipeline.segmentation import refine_mask
            alpha = refine_mask(segmenter.predict(original))
        background = read(bg) if bg else np.full_like(original,255)
        if alpha.shape != original.shape[:2] or background.shape != original.shape or not (alpha==255).any():
            raise ValueError(f'Invalid mask or mismatched dimensions for {name}')
        lock = alpha>0
        first = read(final) if final else background.copy()
        if final and not np.array_equal(original[alpha==255],first[alpha==255]):
            raise ValueError(f'{name}: original or mask differs from this saved run. Use matching saved stages.')
        if not final:
            first[lock] = original[lock]
        folder = out/name
        folder.mkdir()
        Image.fromarray(alpha).save(folder/'mask.png')
        matte = alpha.astype(np.float32)/255
        t = time.perf_counter()
        raw, info = predict(model, matte, 'cpu')
        base_time = time.perf_counter()-t
        # Experimental v1 postprocessing, not the unreleased v3b weights.
        flipped,_ = predict(model, np.ascontiguousarray(matte[:,::-1]), 'cpu')
        sigma = 1.5 / info['scale']
        kernel = cv2.getGaussianKernel(2*round(3*sigma)+1,sigma).T
        smooth = cv2.filter2D((raw+flipped[:,::-1])*.5,-1,kernel)
        both_time = time.perf_counter()-t
        def render(shadow, label):
            if not np.isfinite(shadow).all():
                raise ValueError('Non-finite shadow')
            image = np.rint(background*(1-np.clip(shadow,0,1)[:,:,None])).astype('uint8')
            save_checked(folder/(label+'.png'),image,original,lock)
            return image
        v1 = render(raw,'v1')
        fixed = render(smooth,'v1-smooth')
        if own and own.exists():
            custom = read(own)
        else:
            shadow,_ = shadow_from_photo(original,alpha)
            custom = render(shadow,'own')
        panels = [('Method A' if final else 'No shadow',first),
                  ('Own',custom),('CarShadowNet v1',v1),('v1 flip + smooth',fixed)]
        for j,(title,img) in enumerate(panels):
            x,y = j*416,i*340
            draw.text((x+5,y+5),f'{name} / {title}',fill='black')
            preview = ImageOps.contain(Image.fromarray(img),(414,312))
            sheet.paste(preview,(x+(416-preview.width)//2,y+24))
        rows.append(dict(image=name,v1_seconds=round(base_time,4),
                         v1_with_flip_and_blur_seconds=round(both_time,4),protected_pixels=int(lock.sum()),
                         v1_changed=0,smooth_changed=0))
        print(name,rows[-1],flush=True)
    sheet.save(out/'comparison.jpg',quality=96,subsampling=0)
    with (out/'timings.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Review:',out/'comparison.jpg')


if __name__=='__main__':
    main()
