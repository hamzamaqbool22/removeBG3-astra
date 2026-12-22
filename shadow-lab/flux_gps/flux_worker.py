"""GPU stage: reuse one Klein model for scene editing and vehicle removal."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import time
import traceback
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline
from common import CACHE, MODEL_ID, MODEL_REV, read_json, write_json, save_image, restore


def main(manifest_path, pipe=None):
    manifest = read_json(manifest_path)
    folder = manifest_path.parent
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError('Flux needs a CUDA GPU')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This Flux configuration requires bfloat16 support')
    torch.set_num_threads(2)
    reused = pipe is not None
    if pipe is None:
        with (folder/'flux-startup.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            pipe = Flux2KleinPipeline.from_pretrained(str(CACHE), torch_dtype=torch.bfloat16, local_files_only=True)
            if manifest['flux_offload']:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to('cuda')
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()
    torch.cuda.synchronize()
    write_json(folder/'flux-startup.json', {'seconds': time.perf_counter()-started,
               'model': MODEL_ID, 'revision': MODEL_REV, 'gpu': torch.cuda.get_device_name(0),
               'offload': manifest['flux_offload'], 'persistent_reuse': reused})
    print('Flux loaded once; scene editing and removal use the same model.', flush=True)
    for case in manifest['cases']:
        item = folder/case['folder']
        tick = time.perf_counter()
        report = {'status': 'running', 'steps_per_edit': 4, 'seed': case['seed']}
        try:
            coordinates = read_json(item/'coordinates.json')
            reference = Image.open(item/'02-flux-reference.png').convert('RGB')
            scene_prompt = ('Edit this photograph. Replace only the surroundings with: ' + manifest['scene'] +
                '. Keep the same vehicle at exactly the same position, size and orientation. '
                'Keep the original camera viewpoint, perspective and framing. '
                'The road must meet the existing tyre contact points. Match the environment lighting '
                'to the light and reflections already on the vehicle. Photorealistic automotive photograph. '
                'No additional vehicles, people, text or watermarks.')
            removal_prompt = ('Remove the entire vehicle from this image, including all tyres, mirrors, '
                'windows, vehicle reflections and its entire cast shadow. Fill the removed area with '
                'continuous empty pavement and the scene behind it. Preserve the same camera viewpoint, '
                'perspective, horizon, buildings and lighting. An empty scene with no vehicles, '
                'no vehicle-shaped shadows and no replacement objects.')
            write_json(item/'flux-prompts.json', {'scene': scene_prompt, 'removal': removal_prompt})
            torch.cuda.reset_peak_memory_stats()
            with (item/'flux.log').open('w') as log, redirect_stdout(log), redirect_stderr(log), torch.inference_mode():
                t = time.perf_counter()
                scene = pipe(image=reference, prompt=scene_prompt, width=reference.width, height=reference.height,
                    num_inference_steps=4, guidance_scale=1.,
                    generator=torch.Generator('cuda').manual_seed(case['seed'])).images[0]
                torch.cuda.synchronize()
                report['scene_seconds'] = time.perf_counter()-t
                save_image(scene, item/'03-scene-model.png')
                save_image(restore(scene, coordinates), item/'03-scene.png')
                write_json(item/'scene-ready.json', {'ready': True})
                t = time.perf_counter()
                clean = pipe(image=scene, prompt=removal_prompt, width=reference.width, height=reference.height,
                    num_inference_steps=4, guidance_scale=1.,
                    generator=torch.Generator('cuda').manual_seed(case['seed']+1)).images[0]
                torch.cuda.synchronize()
                report['removal_seconds'] = time.perf_counter()-t
                save_image(clean, item/'04-removal-model.png')
                save_image(restore(clean, coordinates), item/'04-removal-candidate.png')
            report.update(status='ok', seconds=time.perf_counter()-tick,
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
            print(f"FLUX OK {case['name']}: {report['seconds']:.1f}s", flush=True)
        except Exception:
            report.update(status='failed', error=traceback.format_exc(), seconds=time.perf_counter()-tick)
            print(f"FLUX FAILED {case['name']}: see {item/'flux-report.json'}", flush=True)
            # A bad CUDA state is not safe to reuse for subsequent images.
            if 'CUDA' in report['error'] or 'out of memory' in report['error'].lower():
                raise
        finally:
            write_json(item/'flux-report.json', report)
    write_json(folder/'flux-done.json', {'done': True})


if __name__ == '__main__':
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    args = p.parse_args()
    main(args.manifest)
