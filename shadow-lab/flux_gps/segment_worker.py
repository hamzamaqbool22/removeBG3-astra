"""Sequential CPU/CUDA segmentation with separately selectable foreground models."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from PIL import Image
from common import ROOT, read_json, write_json, save_image
sys.path.insert(0, str(ROOT))
from vehicle_pipeline.segmentation import Segmenter, refine_mask

MODELS = ('birefnet-general', 'u2net', 'u2netp')


def main(manifest_path, role, segmenter=None):
    manifest = read_json(manifest_path)
    folder = manifest_path.parent
    device = manifest['seg_device']
    roles = ['original', 'generated'] if role == 'both' else [role]
    model = manifest[roles[0]+'_seg_model']
    if role == 'both' and model != manifest['generated_seg_model']:
        raise ValueError('Shared session requires identical models')
    os.environ['INFERENCE_DEVICE'] = device
    os.environ['OMP_NUM_THREADS'] = str(manifest['cpu_threads'])
    if device == 'cuda':
        import torch  # Preload CUDA/cuDNN for ONNX Runtime.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA segmentation requested but unavailable')
    tick = time.perf_counter()
    reused = segmenter is not None
    if segmenter is None:
        with (folder/f'segmentation-{role}-startup.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            segmenter = Segmenter(model=model, threads=manifest['cpu_threads'])
    startup = {'seconds': time.perf_counter()-tick, 'model': model, 'device': device,
               'roles': roles, 'persistent_reuse': reused, 'providers': segmenter.providers,
               'note': 'Includes first-use weight download if not cached; no warm-up excluded.'}
    write_json(folder/f'segmentation-{role}-startup.json', startup)
    if device == 'cuda' and 'CUDAExecutionProvider' not in segmenter.providers:
        raise RuntimeError('CUDA segmentation fell back to CPU')
    print(f"Segmentation ready: {model} on {device}; loading {startup['seconds']:.2f}s", flush=True)
    for current in roles:
        for case in manifest['cases']:
            item = folder/case['folder']
            source = '00-original.png' if current == 'original' else '03-scene.png'
            report_name = 'original-segmentation.json' if current == 'original' else 'scene-segmentation.json'
            tick = time.perf_counter()
            report = {'status': 'running', 'model': model, 'device': device, 'providers': segmenter.providers}
            try:
                image = np.asarray(Image.open(item/source).convert('RGB'))
                with (item/f'{current}-segmentation.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
                    t = time.perf_counter()
                    prediction = segmenter.predict(image)  # ORT returns a CPU array; execution is complete.
                    report['prediction_seconds'] = time.perf_counter()-t
                    t = time.perf_counter()
                    alpha = refine_mask(prediction)
                    report['refinement_seconds'] = time.perf_counter()-t
                if current == 'original':
                    save_image(Image.fromarray(alpha), item/'01-original-mask.png')
                    save_image(Image.fromarray(np.dstack([image, alpha])), item/'01-original-cutout.png')
                else:
                    save_image(Image.fromarray(alpha), item/'03-generated-vehicle-mask.png')
                report.update(status='ok', inference_details=segmenter.last_info)
            except Exception:
                report.update(status='failed', error=traceback.format_exc())
                if 'CUDA' in report['error'] or 'out of memory' in report['error'].lower():
                    raise
            finally:
                report['seconds'] = time.perf_counter()-tick
                write_json(item/report_name, report)
                print(f"{current} {case['name']}: {report['status']} {report['seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('--role', choices=('original','generated','both'), required=True)
    args = p.parse_args()
    main(args.manifest, args.role)
