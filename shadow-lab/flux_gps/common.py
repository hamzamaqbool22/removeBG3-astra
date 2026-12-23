"""Shared image coordinates and manifests; no model imports."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

MODEL_ID = 'black-forest-labs/FLUX.2-klein-4B'
MODEL_REV = 'e7b7dc27f91deacad38e78976d1f2b499d76a294'
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache/flux-klein-4b'
DEFAULT_SCENE = ('a realistic clean outdoor dealership parking lot, level textured asphalt, '
                 'subtle parking lines, distant trees and low commercial buildings, daylight')


def flux_prompts(scene):
    # Preserve the original parking-lot instructions for the default scene.
    parking = scene == DEFAULT_SCENE
    surface = 'road' if parking else 'ground surface'
    fill = ('continuous empty pavement and the scene behind it' if parking else
            'a seamless continuation of the surrounding ground material, texture and scene')
    edit = (
        f'Edit this photograph. Replace only the surroundings with: {scene}. '
        'Keep the same vehicle at exactly the same position, size and orientation. '
        'Keep the original camera viewpoint, perspective and framing. '
        f'The {surface} must meet the existing tyre contact points. Match the environment lighting '
        'to the light and reflections already on the vehicle. Photorealistic automotive photograph. '
        'No additional vehicles, people, text or watermarks.')
    removal = (
        'Remove the entire vehicle from this image, including all tyres, mirrors, '
        'windows, vehicle reflections and its entire cast shadow. Fill the removed area with '
        f'{fill}. Preserve the same camera viewpoint, '
        'perspective, horizon, buildings and lighting. An empty scene with no vehicles, '
        'no vehicle-shaped shadows and no replacement objects.')
    return edit, removal


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_image(image, path):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    image.save(temp, format='PNG')
    temp.replace(path)


def reference_image(image, longest):
    """Resize only the Flux reference; never resize the original foreground."""
    w, h = image.size
    scale = min(1., longest / max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    tw, th = max(64, (nw + 31)//32*32), max(64, (nh + 31)//32*32)
    x, y = (tw-nw)//2, (th-nh)//2
    resized = np.asarray(image.resize((nw, nh), Image.Resampling.LANCZOS))
    padded = np.pad(resized, ((y, th-nh-y), (x, tw-nw-x), (0, 0)), mode='edge')
    return Image.fromarray(padded), {'box': [x, y, x+nw, y+nh], 'size': [w, h], 'model_size': [tw, th]}


def restore(image, coordinates):
    if list(image.size) != coordinates['model_size']:
        raise ValueError('Flux output dimensions changed; refusing misaligned composition')
    return image.crop(coordinates['box']).resize(coordinates['size'], Image.Resampling.LANCZOS)


def removal_mask(original_alpha, generated_alpha, margin=.5):
    """Heuristic editable region: both cars plus nearby ground for cast shadows.

    This is NOT a learned shadow detector. Save for visual review; extend margin
    or regenerate if generated shadow/vehicle fragments remain outside it.
    """
    a, b = np.asarray(original_alpha), np.asarray(generated_alpha)
    if a.shape != b.shape:
        raise ValueError('Original/generated masks are not aligned')
    union = (a > 2) | (b > 2)
    ys, xs = np.where(union)
    if not len(xs):
        raise ValueError('No foreground for removal')
    h, w = a.shape
    x0, x1, y0, y1 = xs.min(), xs.max()+1, ys.min(), ys.max()+1
    bw, bh = x1-x0, y1-y0
    region = np.zeros_like(a)
    # The rectangle includes interior windows and gaps as well as body pixels.
    pad = max(8, round(.08*max(bw, bh)))
    region[max(0,y0-pad):min(h,y1+pad), max(0,x0-pad):min(w,x1+pad)] = 255
    region[max(0,y0+int(.60*bh)):min(h,y1+int(margin*bh)),
           max(0,x0-int(margin*bw)):min(w,x1+int(margin*bw))] = 255
    soft = np.asarray(Image.fromarray(region).filter(ImageFilter.GaussianBlur(max(2, .008*max(w,h)))))
    # Never mix generated vehicle pixels back into the original silhouette.
    return Image.fromarray(np.maximum(soft, union.astype(np.uint8)*255))


def composite(original, alpha, background):
    rgb, bg = np.asarray(original), np.asarray(background)
    mask = np.asarray(alpha)
    if rgb.shape != bg.shape or mask.shape != rgb.shape[:2]:
        raise ValueError('Layers are not aligned')
    a = mask.astype(np.float32)[..., None]/255
    out = np.uint8(np.rint(rgb.astype(np.float32)*a + bg.astype(np.float32)*(1-a)))
    out[mask == 255] = rgb[mask == 255]
    return Image.fromarray(out)


def assert_car_unchanged(original, final, alpha):
    before, after, a = np.asarray(original), np.asarray(final), np.asarray(alpha)
    opaque = a == 255
    if not opaque.any():
        raise ValueError('No opaque vehicle pixels to validate')
    delta = int(np.abs(before.astype(int)-after.astype(int))[opaque].max())
    if delta:
        raise ValueError(f'Original vehicle changed by {delta} pixel levels')
    return delta
