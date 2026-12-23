"""CPU shadow processing for paired FLUX edits."""
import cv2
import numpy as np
from PIL import Image


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0,0), sigma)


def render(scene, clean, lock, generated, method):
    x,y,w,h = cv2.boundingRect(lock.astype('uint8'))
    yy,xx = np.ogrid[:lock.shape[0],:lock.shape[1]]
    ground = ((yy >= y+.62*h) & (yy <= y+h+.40*w) &
              (xx >= x-.50*w) & (xx <= x+1.50*w))
    union = lock | (generated > 0)
    gap = cv2.distanceTransform((~union).astype('uint8'), cv2.DIST_L2, 5)
    guard = max(1,round(.0015*w))
    if method == 'direct':
        # B: keep actual FLUX pavement, including its texture and color. Use the
        # empty plate in the generated-car footprint. Feather outwards only.
        blend = np.clip((gap-guard)/max(1.,.002*w),0,1)[:,:,None]
        direct = np.rint(scene*blend+clean*(1-blend)).astype('uint8')
        return direct, None
    if method != 'extract':
        raise ValueError('Unknown shadow method')
    safe = (gap > guard) & ground
    valid = safe.astype('float32')
    sigma = max(1.1, .0028*w)
    weight = blur(valid, sigma)
    def smooth(rgb):
        return blur(rgb.astype('float32')*valid[:,:,None],sigma)/np.maximum(weight[:,:,None],.001)
    light = smooth(clean)
    shade = smooth(scene)
    # A: estimate per-channel pavement attenuation, discounting texture changes.
    dark = 1-shade.mean(2)/np.maximum(light.mean(2),12)
    candidate = safe & (light.mean(2)>20) & (dark>.115)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype('uint8'))
    near = cv2.distanceTransform((~lock).astype('uint8'),cv2.DIST_L2,5) < .065*w
    hits = np.bincount(labels[near],minlength=n)
    keep = (stats[:,cv2.CC_STAT_AREA] >= max(16,.0007*w*w)) & (hits>=max(6,.0002*w*w))
    keep[0] = False
    selected = keep[labels]
    attenuation = np.clip(1-shade/np.maximum(light,12),0,.94)
    attenuation = .65*attenuation+.35*np.clip(dark,0,.94)[:,:,None]
    attenuation = blur(attenuation*selected[:,:,None], max(.75,.0012*w))
    # Fill only narrow gaps at the silhouette using nearby pavement estimates.
    # Never sample RGB from the generated vehicle.
    radius = max(3,round(.014*w))
    if selected.any():
        distance, ids = cv2.distanceTransformWithLabels((~safe).astype('uint8'),
            cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        lookup = np.zeros((int(ids.max())+1,3),np.float32)
        lookup[ids[safe]] = attenuation[safe]
        fill = ground & ~safe & ~lock & (distance<=radius)
        attenuation[fill] = lookup[ids[fill]]*np.clip(
            2*(1-distance[fill]/radius),0,1)[:,None]
    attenuation[~ground | lock] = 0
    extracted = np.rint(clean*(1-attenuation)).astype('uint8')
    return extracted, int(selected.sum())


def save_checked(path, image, original, lock):
    image[lock] = original[lock]
    temp = path.with_suffix('.part.png')
    try:
        Image.fromarray(image).save(temp,compress_level=3)
        decoded = np.array(Image.open(temp).convert("RGB"))
        changed = int(np.any(decoded[lock]!=original[lock],axis=1).sum())
        if changed:
            raise RuntimeError(f'{path}: {changed} protected pixels changed')
        temp.replace(path)
        return changed
    finally:
        temp.unlink(missing_ok=True)
