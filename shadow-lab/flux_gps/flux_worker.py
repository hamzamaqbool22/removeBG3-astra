"""GPU stage: reuse one Klein model for scene editing and vehicle removal."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import time
import traceback
from PIL import Image
import flux5
from common import CACHE, MODEL_ID, MODEL_REV, read_json, write_json, save_image, restore, flux_prompts


def edit(pipe, image, prompt, seed, use_flux5):
    import torch
    params = dict(image=image, prompt=prompt, width=image.width, height=image.height)
    if use_flux5:
        return pipe(**params, num_inference_steps=flux5.STEPS, output='images',
                    generator=torch.Generator('cpu').manual_seed(seed))[0]
    return pipe(**params, num_inference_steps=4, guidance_scale=1.,
                generator=torch.Generator('cuda').manual_seed(seed)).images[0]


def main(manifest_path, pipe=None):
    import torch
    manifest = read_json(manifest_path)
    use_flux5 = manifest.get('flux5', False)
    if use_flux5 and pipe is not None:
        raise RuntimeError('Cannot run --Flux5 with a resident 4B pipeline')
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
            if use_flux5:
                pipe = flux5.load_pipeline()
            else:
                from diffusers import Flux2KleinPipeline
                pipe = Flux2KleinPipeline.from_pretrained(str(CACHE), torch_dtype=torch.bfloat16, local_files_only=True)
                if manifest['flux_offload']:
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to('cuda')
                pipe.vae.enable_slicing()
                pipe.vae.enable_tiling()
    torch.cuda.synchronize()
    write_json(folder/'flux-startup.json', {'seconds': time.perf_counter()-started,
               'model': flux5.MODEL_ID if use_flux5 else MODEL_ID,
               'revision': flux5.REVISION if use_flux5 else MODEL_REV, 'gpu': torch.cuda.get_device_name(0),
               'offload': manifest['flux_offload'], 'persistent_reuse': reused})
    print('Flux loaded once; scene editing and removal use the same model.', flush=True)
    prompts = flux5.captions if use_flux5 else flux_prompts
    scene_prompt, removal_prompt = prompts(manifest['scene'])
    for case in manifest['cases']:
        item = folder/case['folder']
        tick = time.perf_counter()
        report = {'status': 'running', 'steps_per_edit': flux5.STEPS if use_flux5 else 4, 'seed': case['seed']}
        try:
            coordinates = read_json(item/'coordinates.json')
            reference = Image.open(item/'02-flux-reference.png').convert('RGB')
            write_json(item/'flux-prompts.json', {'scene': scene_prompt, 'removal': removal_prompt})
            torch.cuda.reset_peak_memory_stats()
            with (item/'flux.log').open('w') as log, redirect_stdout(log), redirect_stderr(log), torch.inference_mode():
                t = time.perf_counter()
                scene = edit(pipe, reference, scene_prompt, case['seed'], use_flux5)
                torch.cuda.synchronize()
                report['scene_seconds'] = time.perf_counter()-t
                save_image(scene, item/'03-scene-model.png')
                save_image(restore(scene, coordinates), item/'03-scene.png')
                write_json(item/'scene-ready.json', {'ready': True})
                t = time.perf_counter()
                clean = edit(pipe, scene, removal_prompt, case['seed']+1, use_flux5)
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
