"""Optional FLUX 3 Image Klein runtime. Only setup and the worker import model libraries."""
from common import ROOT, read_json, write_json

MODEL_ID = 'black-forest-labs/flux-3-image-klein'
REVISION = '3b767ff9b5261d71645e2ec49d87d298d955238d'
STEPS = 16
SETUP = 'bash shadow-lab/flux_gps/setup-flux5.sh'
HOME = ROOT/'.cache/flux5'
PYTHON = HOME/'venv/bin/python'
WEIGHTS = HOME/'weights'/REVISION
INSTALL = {'model': MODEL_ID, 'revision': REVISION, 'format': 1}


def ready():
    try:
        return (PYTHON.is_file() and read_json(HOME/'ready.json') == INSTALL
                and (WEIGHTS/'modular_model_index.json').is_file()
                and all(any((WEIGHTS/d).glob('*.safetensors')) for d in ('text_encoder', 'transformer', 'vae')))
    except (OSError, ValueError):
        return False


def captions(scene):
    """Full edit captions for the distilled model without its separate 9B prompt expander."""
    edit = (
        'Photorealistic automotive photograph of the same single vehicle from the reference, '
        f'now parked in {scene}. The vehicle has the same paint, trim, tires, mirrors, glass, '
        'lettering, plates and reflections as in the reference. Its size, location in the frame, '
        'orientation, camera height, perspective and crop are identical. The new surroundings '
        'extend naturally behind the vehicle. The ground plane meets the bottoms of the tires. '
        'The ambient light and direction of the cast shadow match the lighting on the vehicle. '
        'Realistic surface texture is visible through the shadow, with tight contact shade at '
        'each tire and softer edges farther away. The surrounding area is free of other vehicles, '
        'people, captions and watermarks.')
    remove = (
        'Empty photographic background plate of the same location shown in the reference. '
        'The vehicle has been removed completely, together with its wheels, mirrors, contact '
        'shade, cast shadow and reflections. The now exposed ground continues the same material, '
        'texture, lines and perspective as the visible ground on both sides. The surroundings, '
        'distant details, horizon, shadows from the environment, exposure, framing and camera '
        'position remain identical. The entire frame is free of vehicles and vehicle-shaped marks.')
    return edit, remove


def load_pipeline(weights=WEIGHTS, device='cuda'):
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    # Diffusers resolves local component subfolders from the pinned modular index.
    source = str(weights)
    blocks = ModularPipeline.from_pretrained(source, local_files_only=True).blocks
    blocks.sub_blocks.pop('prompt_upsampler')
    manager = ComponentsManager()
    pipe = blocks.init_pipeline(source, components_manager=manager)
    pipe.load_components(dtype={'vae': torch.float32, 'default': torch.bfloat16},
                         local_files_only=True)
    # Modular Diffusers can log a component error and return a partial pipeline.
    missing = [k for k in ('transformer', 'text_encoder', 'tokenizer', 'vae')
               if getattr(pipe, k, None) is None]
    if missing:
        raise RuntimeError(f'FLUX 3 components failed to load: {missing}. Check flux-startup.log and run {SETUP}')
    if device == 'cuda':
        manager.enable_auto_cpu_offload(device='cuda', memory_reserve_margin='6GB')
    return pipe


def install(check_access=False):
    import torch
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('FLUX 3 requires a visible CUDA GPU with bfloat16 support.')
    try:
        if check_access:
            # Check access to a gated file before installing another CUDA stack.
            url = hf_hub_url(MODEL_ID, 'modular_model_index.json', revision=REVISION)
            get_hf_file_metadata(url, timeout=30)
            return
        print('Downloading the distilled FLUX 3 Image Klein components into', WEIGHTS, flush=True)
        snapshot_download(MODEL_ID, revision=REVISION, local_dir=WEIGHTS,
                          allow_patterns=['modular_model_index.json', 'transformer/*', 'text_encoder/*',
                                          'vae/*', 'LICENSE.md', 'NOTICE.md'])
    except HfHubHTTPError as exc:
        if isinstance(exc, GatedRepoError) or getattr(exc.response, 'status_code', None) in (401, 403):
            raise SystemExit(f'Grant your account access at https://huggingface.co/{MODEL_ID} '
                             'and rerun setup with a read token that can access gated models.') from None
        raise
    # Resolve the same local files as the worker before publishing readiness.
    print('Validating FLUX 3 weights locally on CPU…', flush=True)
    load_pipeline(device='cpu')
    write_json(HOME/'ready.json', INSTALL)
    print('FLUX 3 Image Klein 5.6B ready. Test with bash shadow-lab/vast/test-startup.sh --Flux5 --limit 1')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-access', action='store_true')
    install(parser.parse_args().check_access)
