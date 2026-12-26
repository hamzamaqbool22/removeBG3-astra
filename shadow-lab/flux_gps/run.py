"""Batch original-preserving Flux scene editing with CPU shadows."""
import argparse
from contextlib import contextmanager
import csv
import shutil
import numpy as np
from shadows import render, save_checked
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
from PIL import Image, ImageDraw, ImageOps
from common import (ROOT, CACHE, DEFAULT_SCENE, read_json, write_json, save_image, reference_image,
                    removal_mask)

sys.path.insert(0, str(ROOT))

EXTENSIONS = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}


@contextmanager
def model_slot(flux5):
    """Keep the optional batch exclusive with CLI and API jobs using run.py."""
    if not flux5 and not (ROOT/'.cache/flux5').exists():
        yield
        return
    import fcntl
    with (ROOT/'.cache/flux5/dispatch.lock').open('a') as guard:
        # Existing 4B jobs still use the resident's own serial queue.
        fcntl.flock(guard, fcntl.LOCK_EX if flux5 else fcntl.LOCK_SH)
        if flux5 and (ROOT/'.cache/resident/service.sock').is_socket():
            # The 4B broker answers only after its current job has finished
            # and its weights are back on CPU. Never send it a 5B manifest.
            from resident import request
            request({'command': 'status'})
        yield


def run_workers(manifest_path, flux_python):
    """One GPU owner at a time; process exit releases ORT/Flux allocations."""
    folder = manifest_path.parent
    manifest = read_json(manifest_path)
    stages = []
    if not manifest.get('reuse_run'):
        stages.append(('flux_worker', flux_python, []))
    roles = (['both'] if manifest['original_seg_model'] == manifest['generated_seg_model']
             else ['original', 'generated'])
    stages.extend(('segment_worker', sys.executable, ['--role', role]) for role in roles)
    timings = []
    for name, python, extra in stages:
        label = name + ('-'+extra[-1] if extra else '')
        print('Starting', label, '— GPU stages run sequentially.', flush=True)
        tick = time.perf_counter()
        options = {}
        if name == 'flux_worker' and manifest.get('flux5'):
            env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONNOUSERSITE='1')
            for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'VEHICLE_API_KEY', 'PYTHONPATH'):
                env.pop(key, None)
            options['env'] = env
        with (folder/(label+'.log')).open('w') as log:
            child = subprocess.Popen([str(python), '-u', str(Path(__file__).with_name(name+'.py')),
                                      str(manifest_path), *extra], stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, **options)
            try:
                code = child.wait()
                if code:
                    raise RuntimeError(f'{label} exited {code}; see {label}.log')
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                timings.append({'stage':label, 'wall_seconds':time.perf_counter()-tick,
                                'exit_code':child.returncode})
                write_json(folder/'worker-timings.json', timings)
        print(f'{label} finished in {timings[-1]["wall_seconds"]:.2f}s', flush=True)


def export_timings(folder, summary, manifest):
    rows = []
    for case in summary['cases']:
        item = folder/case['folder']
        if (folder/'diagnostics'/case['folder']).exists():
            item=folder/'diagnostics'/case['folder']
        row = dict(image=case['name'], status=case['status'], device=manifest['seg_device'],
                   original_model=manifest['original_seg_model'], generated_model=manifest['generated_seg_model'],
                   flux_reused=bool(manifest.get('reuse_run')))
        for file, prefix, keys in [
            ('original-segmentation.json','original',('seconds','prediction_seconds','refinement_seconds')),
            ('scene-segmentation.json','generated',('seconds','prediction_seconds','refinement_seconds')),
            ('flux-report.json','flux',('scene_seconds','removal_seconds'))]:
            data = read_json(item/file) if (item/file).exists() else {}
            for key in keys:
                row[prefix+'_'+key] = data.get(key, '')
        # Copied Flux timings are provenance, never charged to a reuse run.
        if manifest.get('reuse_run'):
            row['flux_scene_seconds'] = row['flux_removal_seconds'] = 0
        row['composition_seconds'] = case.get('composition_seconds','')
        row['save_seconds'] = case.get('save_seconds','')
        row['shadow_method'] = manifest['shadow_method']
        row['shadow_seconds'] = case.get('shadow_seconds','')
        for key in ('premium','ai_shadows'):
            row[key+'_seconds'] = case.get('variants',{}).get(key,{}).get('compute_seconds','')
        row['changed_pixels'] = case.get('protected_pixel_change','')
        rows.append(row)
    if rows:
        with (folder/'timings.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summary['segmentation_startups'] = [read_json(p) for p in sorted(folder.glob('segmentation-*-startup.json'))]
    if (folder/'flux-startup.json').exists():
        summary['flux_startup'] = read_json(folder/'flux-startup.json')
    lines = [f"Status: {summary['status']}", f"Total wall time: {summary['wall_seconds']:.2f}s",
             'Mode: saved Flux comparison (not full pipeline latency)' if manifest.get('reuse_run') else 'Mode: full pipeline',
             'Loading is shared across images. First prediction includes any first-use warm-up.']
    if manifest.get('persistent'):
        lines.append('Persistent request: model disk loading was paid at service startup. Transfers and request IO are included. First request includes warm-up.')
    if manifest.get('flux5'):
        lines.append(f"Model: {manifest['flux_model']} | {manifest['flux_steps']} steps/edit")
    lines.append(f"Flux load: {summary.get('flux_startup',{}).get('seconds',0):.2f}s")
    for startup in summary['segmentation_startups']:
        lines.append(f"Segmentation load {startup['model']} ({','.join(startup['roles'])}): {startup['seconds']:.2f}s")
    lines.append('Seconds per stage. Shared startup, transfers and other IO count toward wall time.')
    lines.append(f"Shadow method: {manifest['shadow_method']} | Premium: {manifest.get('premium', False)} | AI: {manifest.get('ai_shadows', False)}")
    if 'ai_load_seconds' in summary:
        lines.append(f"CarShadowNet v1 CPU load: {summary['ai_load_seconds']:.2f}s")
    columns = [('scene','flux_scene_seconds'), ('remove','flux_removal_seconds'),
               ('mask1','original_seconds'), ('mask2','generated_seconds'),
               ('compose','composition_seconds'), ('shadow','shadow_seconds'),
               ('premium','premium_seconds'), ('AI','ai_shadows_seconds'), ('save','save_seconds')]
    lines.append(f"{'Image':<20}" + ''.join(f'{label:>9}' for label, _ in columns))
    for row in rows:
        cells = [row[key] for _, key in columns]
        lines.append(f"{row['image']:<20}" + ''.join(
            f'{value:9.3f}' if isinstance(value,(int,float)) else f"{'-':>9}" for value in cells))
    if rows and summary['status']=='complete':
        avg = summary['wall_seconds']/len(rows)
        calls = 0 if manifest.get('reuse_run') else 2*len(rows)
        lines.append(f"{len(rows)} photos | {avg:.2f}s/photo batch average | {calls} FLUX calls")
    print('\n'.join(lines), flush=True)
    (folder/'timings.txt').write_text('\n'.join(lines)+'\n')


def keep_deliverables(item):
    """Clean only this newly created successful case, never uploaded originals."""
    final=item/'08-final.png'
    flux=item/'03-scene.png'
    if not final.is_file() or not flux.is_file():
        raise ValueError('Both deliverable images must exist before cleanup')
    final.rename(item/'final.png')
    flux.rename(item/'flux.png')
    background=item/'05-clean-background.png'
    if background.exists():
        saved=item.parent/'backgrounds'
        saved.mkdir(exist_ok=True)
        background.rename(saved/(item.name+'.png'))
    diagnostics=item.parent/'diagnostics'/item.name
    for path in list(item.rglob('*')):
        if not path.is_file() or path in (item/'final.png',item/'flux.png',item/'premium.png',item/'ai-shadow.png'):continue
        if path.suffix.lower() in EXTENSIONS:
            path.unlink()
        else:
            target=diagnostics/path.relative_to(item)
            target.parent.mkdir(parents=True,exist_ok=True)
            path.rename(target)
    for path in sorted(item.rglob('*'),key=lambda p:len(p.parts),reverse=True):
        if path.is_dir():path.rmdir()


def prepare_composite(item, margin):
    for name in ('original-segmentation.json', 'scene-segmentation.json', 'flux-report.json'):
        report = read_json(item/name)
        if report['status'] != 'ok':
            raise RuntimeError(f'{name} failed: {report.get("error", "unknown error")}')
    original = Image.open(item/'00-original.png').convert('RGB')
    alpha = Image.open(item/'01-original-mask.png').convert('L')
    generated_alpha = Image.open(item/'03-generated-vehicle-mask.png').convert('L')
    scene = Image.open(item/'03-scene.png').convert('RGB')
    removed = Image.open(item/'04-removal-candidate.png').convert('RGB')
    mask = removal_mask(alpha, generated_alpha, margin)
    save_image(mask, item/'05-removal-region.png')
    clean = Image.composite(removed, scene, mask)
    save_image(clean, item/'05-clean-background.png')
    return (np.asarray(original), np.asarray(alpha), np.asarray(scene),
            np.asarray(generated_alpha), np.asarray(clean))


def shade(background, opacity, maximum=1.0):
    if opacity.shape != background.shape[:2] or not np.isfinite(opacity).all():
        raise ValueError('Invalid shadow map')
    return np.uint8(np.rint(background * (1 - np.clip(opacity, 0, maximum)[..., None])))


def _own_shadow(layers, row):
    from vehicle_pipeline.original_shadow import shadow_from_photo
    original, alpha, scene, generated, clean = layers
    use_scene = os.environ.get('VEHICLE_SCENE_SHADOWS') == '1'
    if use_scene:
        from scene_shadow import render_scene_shadow
        image, evidence = render_scene_shadow(alpha, scene, generated, clean)
        row['scene_shadow'] = evidence
        if image is not None:
            row['own_mode'] = 'scene-guided'
            return image

    opacity, source = shadow_from_photo(original, alpha)
    if use_scene or os.environ.get('VEHICLE_GUARDED_SHADOWS') == '1':
        from ground_shadow import guard_shadow
        row['original_own_mode'] = source
        opacity, source = guard_shadow(original, alpha, opacity, source)
    row['own_mode'] = source
    return shade(clean, opacity, .97)


def render_variants(item, layers, row, method, premium, ai_predict):
    original, alpha, scene, generated, clean = layers
    lock = alpha > 0
    if not (alpha==255).any() or lock.all() or not (generated>127).any():
        raise ValueError('Invalid vehicle masks')
    variants = [('final', method, '08-final.png')]
    if premium:
        variants.append(('premium','extract','premium.png'))
    if ai_predict is not None:
        variants.append(('ai_shadows','carshadownet-v1','ai-shadow.png'))
    row['variants'] = {}
    row['save_seconds'] = 0.0
    for key, mode, filename in variants:
        tick = time.perf_counter()
        if mode == 'own':
            image = _own_shadow(layers, row)
        elif mode == 'carshadownet-v1':
            image = shade(clean, ai_predict(alpha))
        else:
            image, area = render(scene, clean, lock, generated, mode)
            row['shadow_area'] = area
            if area == 0:
                print('WARNING: no shadow extracted for', row['name'], flush=True)
        compute = time.perf_counter() - tick
        tick = time.perf_counter()
        changed = save_checked(item/filename, image, original, lock)
        elapsed = time.perf_counter() - tick
        row['variants'][key] = dict(method=mode, compute_seconds=compute,
                                    save_seconds=elapsed, changed_pixels=changed)
        row['save_seconds'] += elapsed
        row[key+'_image'] = str(Path(item.name)/filename)
    row['shadow_seconds'] = row['variants']['final']['compute_seconds']
    row['protected_pixel_change'] = max(v['changed_pixels'] for v in row['variants'].values())


def batch_comparison(folder, cases, method):
    columns = [('Original','00-original.png'), ('FLUX reference','03-scene.png'),
               ('Final - '+method,'08-final.png')]
    for key,label,name in [('premium','Premium - Method A','premium.png'),
                           ('ai_shadows','CarShadowNet v1','ai-shadow.png')]:
        if key in cases[0]['variants']:
            columns.append((label,name))
    sheet = Image.new('RGB',(400*len(columns),324*len(cases)),'white')
    draw = ImageDraw.Draw(sheet)
    for i,row in enumerate(cases):
        for j,(label,name) in enumerate(columns):
            x,y = j*400,i*324
            draw.text((x+5,y+5),row['name']+' / '+label,fill='black')
            with Image.open(folder/row['folder']/name) as photo:
                panel = ImageOps.contain(photo.convert('RGB'),(398,300))
            sheet.paste(panel,(x+(400-panel.width)//2,y+24+(300-panel.height)//2))
    sheet.save(folder/'comparison.jpg',quality=95)


def comparison(item):
    panels = [('Original photo', '00-original.png'), ('Flux scene (generated car discarded)', '03-scene.png'),
              ('Clean background — check for remnants', '05-clean-background.png'),
              ('Original car + default shadow', '08-final.png')]
    for label, name in [('Premium - Method A','premium.png'),('CarShadowNet v1','ai-shadow.png')]:
        if (item/name).exists():
            panels.append((label,name))
    sheet = Image.new('RGB', (1280, 520*((len(panels)+1)//2)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (label, name) in enumerate(panels):
        x, y = (i%2)*640, (i//2)*520
        draw.text((x+10,y+8), label, fill='black')
        image = Image.open(item/name).convert('RGB')
        image.thumbnail((640,480))
        sheet.paste(image, (x+(640-image.width)//2, y+32+(480-image.height)//2))
    sheet.save(item/'09-stage-comparison.jpg', quality=95)
    masks = Image.new('RGB',(1280,1040),'white')
    draw = ImageDraw.Draw(masks)
    for i,(name,mask_name) in enumerate([('00-original.png','01-original-mask.png'),('03-scene.png','03-generated-vehicle-mask.png')]):
        rgb=Image.open(item/name).convert('RGB')
        alpha=Image.open(item/mask_name).convert('L')
        for j,color in enumerate(('white',(35,35,35))):
            cut=Image.composite(rgb,Image.new('RGB',rgb.size,color),alpha)
            cut.thumbnail((640,480))
            masks.paste(cut,(j*640+(640-cut.width)//2,i*520+32))
            draw.text((j*640+10,i*520+8),('Original' if i==0 else 'Generated')+' car mask on '+('white' if j==0 else 'dark'),fill='black')
    masks.save(item/'10-segmentation-comparison.jpg',quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=ROOT/'images')
    parser.add_argument('--out', type=Path, help='New output folder; never overwritten')
    parser.add_argument('--prompt', '--scene', dest='scene', default='', metavar='TEXT',
                        help='Background description for this batch. Defaults to a daylight dealership lot.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--flux-size', type=int, choices=(512,768,1024), default=768)
    parser.add_argument('--Flux5', '--flux5', dest='flux5', action='store_true',
                        help='Use distilled FLUX 3 Image Klein 5.6B for both edits. Default is FLUX.2 Klein 4B.')
    parser.add_argument('--flux-offload', action='store_true', help='Lower VRAM, potentially slower')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--shadow-method', choices=('own','extract','direct'), default='own', help='Override the default final image method')
    parser.add_argument('--removal-margin', type=float, default=.5, help='Heuristic ground-edit expansion in vehicle-size units')
    parser.add_argument('--eight-views', action='store_true', help='Process exactly the eight named repository photos')
    parser.add_argument('--limit', type=int, default=0, help='Test first N photos; 0 means all')
    parser.add_argument('--seg-device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--original-seg-model', choices=('birefnet-general','u2net','u2netp'), default='birefnet-general')
    parser.add_argument('--generated-seg-model', choices=('birefnet-general','u2net','u2netp'), default='u2net')
    parser.add_argument('--reuse-run', type=Path, help='Reuse originals and Flux outputs from a previous run for controlled comparisons')
    parser.add_argument('--keep-stages', action='store_true', help='Keep all intermediate images for diagnosis/comparisons')
    parser.add_argument('--premium', action='store_true', help='Also render Method A in premium.png')
    parser.add_argument('--ai-shadows', action='store_true', help='Also render CarShadowNet v1 in ai-shadow.png')
    parser.add_argument('--persistent', action='store_true', help='Use the running local model service')
    args = parser.parse_args()
    args.scene = args.scene.strip()
    if args.flux5 and args.reuse_run:
        parser.error('--Flux5 needs a fresh run. Omit --reuse-run to generate both edits.')
    if args.reuse_run and args.scene:
        parser.error('A new background requires a fresh run. Omit --reuse-run when using --prompt.')
    args.scene = args.scene or DEFAULT_SCENE
    if args.persistent:
        from resident import request
        service = request({'command':'status'})
        if 'gps' in service.get('workers', {}):
            parser.error('Old GPS service still running. Restart the service before testing.')
        config = service['config']
        for key,value in config.items():
            option='--'+key.replace('_','-')
            if not any(a==option or a.startswith(option+'=') for a in sys.argv[1:]):
                setattr(args,key,value)
    if not 1 <= args.cpu_threads <= 32 or not 0 <= args.removal_margin <= 2 or args.limit < 0:
        parser.error('Invalid CPU threads, removal margin, or limit')
    if not args.reuse_run and not args.images.is_dir():
        parser.error('Images directory does not exist')
    images = [] if args.reuse_run else sorted((p.resolve() for p in args.images.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file()), key=lambda p:p.name.casefold())
    if args.eight_views:
        if args.limit or args.reuse_run:
            parser.error('--eight-views requires a fresh batch without --limit or --reuse-run')
        names = ('back','front','frontLeft','frontRight','left','rearLeft','rearRight','right')
        images = [(args.images / (name+'.png')).resolve() for name in names]
        missing = [p.name for p in images if not p.is_file()]
        if missing:
            parser.error('Missing input photos: ' + ', '.join(missing))
    reused_cases = []
    if args.reuse_run:
        args.reuse_run = args.reuse_run.resolve()
        previous = read_json(args.reuse_run/'manifest.json')
        reused_cases = previous['cases']
        if reused_cases and not (args.reuse_run/reused_cases[0]['folder']/'00-original.png').is_file():
            parser.error('Saved stages are unavailable. Create the reference run with --keep-stages first.')
        if args.limit:
            reused_cases = reused_cases[:args.limit]
        images = [args.reuse_run/c['folder']/'00-original.png' for c in reused_cases]
        # Preserve Flux seed and cleanup settings for a controlled mask comparison.
        args.scene = previous['scene']
        args.flux_size = previous['flux_size']
        args.seed = previous['seed']
        args.removal_margin = previous['removal_margin']
    if args.limit:
        images = images[:args.limit]
    if not images:
        parser.error('No supported photos in the images folder')
    flux_python = ROOT/'.venv-flux/bin/python'
    if args.flux5:
        import flux5
        if not flux5.ready():
            parser.error(f'FLUX 3 Image Klein is not installed. Run {flux5.SETUP} first.')
        flux_python = flux5.PYTHON
        args.flux_offload = True
        args.persistent = False
        print('Using FLUX 3 Image Klein 5.6B in an isolated batch. Loading once for both edits.', flush=True)
    elif not args.reuse_run and (not flux_python.exists() or not (CACHE/'ready.json').exists()):
        parser.error('Run bash shadow-lab/flux_gps/setup.sh from the repository root first')
    folder = (args.out or ROOT/'outputs/flux-gps'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    if folder.exists():
        parser.error('Output folder exists; choose a new one')
    folder.mkdir(parents=True)
    print('Background:', args.scene, flush=True)
    started = time.perf_counter()
    manifest = dict(scene=args.scene, seed=args.seed, flux_size=args.flux_size, flux_offload=args.flux_offload,
                    cpu_threads=args.cpu_threads, shadow_method=args.shadow_method, removal_margin=args.removal_margin,
                    premium=args.premium, ai_shadows=args.ai_shadows, keep_stages=args.keep_stages, persistent=args.persistent, seg_device=args.seg_device, original_seg_model=args.original_seg_model, generated_seg_model=args.generated_seg_model,
                    reuse_run=str(args.reuse_run) if args.reuse_run else None, started_at=datetime.now(timezone.utc).isoformat(), cases=[])
    summary = {'persistent':args.persistent, 'status': 'running', 'cases': [], 'notes': 'GPU stages run sequentially; model loading is shared across images. Visual quality is not automatically accepted.'}
    if args.flux5:
        manifest.update(flux5=True, flux_model=flux5.MODEL_ID, flux_revision=flux5.REVISION,
                        flux_steps=flux5.STEPS)
    elif args.reuse_run and previous.get('flux5'):
        for key in ('flux5', 'flux_model', 'flux_revision', 'flux_steps'):
            manifest[key] = previous[key]
    try:
        for index, path in enumerate(images, 1):
            name = f'{index:03d}-'+re.sub(r'[^\w.-]+','_',path.stem)[:70]
            if args.reuse_run:
                name = reused_cases[index-1]['folder']
            item = folder/name
            item.mkdir()
            row = {'name': reused_cases[index-1]['name'] if args.reuse_run else path.name, 'folder': name, 'status': 'pending'}
            summary['cases'].append(row)
            try:
                with Image.open(path) as source:
                    original = ImageOps.exif_transpose(source).convert('RGB')
                if min(original.size) < 64:
                    raise ValueError('Photo must be at least 64 pixels in each dimension')
                save_image(original, item/'00-original.png')
                reference, coordinates = reference_image(original, args.flux_size)
                save_image(reference, item/'02-flux-reference.png')
                write_json(item/'coordinates.json', coordinates)
                if args.reuse_run:
                    old = args.reuse_run/reused_cases[index-1]['folder']
                    for filename in ('03-scene.png','04-removal-candidate.png','flux-report.json','flux-prompts.json'):
                        shutil.copy2(old/filename,item/filename)
                    if read_json(item/'flux-report.json')['status'] != 'ok':
                        raise ValueError('Saved Flux generation failed')
                manifest['cases'].append({'name': row['name'], 'source': str(path), 'folder': name, 'seed': args.seed+2*(index-1)})
            except Exception:
                row.update(status='failed', error=traceback.format_exc())
        if not manifest['cases']:
            raise RuntimeError('No readable input images')
        write_json(folder/'manifest.json', manifest)
        write_json(folder/'summary.json', summary)
        tick = time.perf_counter()
        ai_predict = None
        if args.ai_shadows:
            print('Loading CarShadowNet v1 on CPU', flush=True)
            from carshadow import load_predictor
            ai_predict = load_predictor(args.cpu_threads)
            summary['ai_load_seconds'] = time.perf_counter()-tick
            tick = time.perf_counter()
        with model_slot(args.flux5):
            if args.persistent:
                request({'command':'prepare','manifest':str(folder/'manifest.json')})
            else:
                run_workers(folder/'manifest.json', flux_python)
        summary['segmentation_flux_worker_wall_seconds'] = time.perf_counter()-tick
        for row in summary['cases']:
            if row['status'] == 'failed':
                continue
            item = folder/row['folder']
            print('Shadow:', args.shadow_method, row['name'], flush=True)
            try:
                t = time.perf_counter()
                original, alpha, scene, generated, clean = prepare_composite(item, args.removal_margin)
                row['composition_seconds'] = time.perf_counter()-t
                render_variants(item, (original, alpha, scene, generated, clean), row,
                                args.shadow_method, args.premium, ai_predict)
                if args.keep_stages:
                    comparison(item)
                row['background'] = (row['folder']+'/05-clean-background.png' if args.keep_stages
                                     else 'backgrounds/'+row['folder']+'.png')
                row.update(status='ok', max_original_opaque_pixel_change=row['protected_pixel_change'])
            except Exception:
                row.update(status='failed', error=traceback.format_exc())
                print(row['error'],file=sys.stderr,flush=True)
            finally:
                write_json(folder/'summary.json',summary)
        summary['status'] = 'complete' if all(row['status']=='ok' for row in summary['cases']) else 'completed_with_failures'
        if args.eight_views and summary['status']=='complete':
            batch_comparison(folder, summary['cases'], args.shadow_method)
    except KeyboardInterrupt:
        summary['status'] = 'interrupted'
    except Exception:
        summary.update(status='failed', error=traceback.format_exc())
        print(summary['error'], file=sys.stderr)
    finally:
        for row in summary['cases']:
            if row['status'] in ('pending', 'prepared'):
                row['status'] = 'unprocessed'
        if not args.keep_stages:
            for row in summary['cases']:
                if row['status'] != 'ok':continue
                try:
                    keep_deliverables(folder/row['folder'])
                    row['final_image']=row['folder']+'/final.png'
                    row['flux_image']=row['folder']+'/flux.png'
                except Exception:
                    row['cleanup_error']=traceback.format_exc()
                    summary['status']='completed_with_failures'
                    print(row['cleanup_error'],file=sys.stderr)
        summary['wall_seconds'] = time.perf_counter()-started
        summary['finished_at'] = datetime.now(timezone.utc).isoformat()
        # Final status must survive a malformed/missing auxiliary timing file.
        write_json(folder/'summary.json', summary)
        try:
            export_timings(folder, summary, manifest)
        except Exception:
            summary['timing_export_error'] = traceback.format_exc()
            print(summary['timing_export_error'], file=sys.stderr)
        write_json(folder/'summary.json', summary)
        print(f"{summary['status']}: {folder} ({summary['wall_seconds']:.1f}s)", flush=True)
    return 0 if summary['status']=='complete' else (130 if summary['status']=='interrupted' else 1)


if __name__ == '__main__':
    sys.exit(main())
