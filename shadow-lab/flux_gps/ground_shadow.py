"""Optional ground checks for the original-photo shadow in the FLUX compositor."""

import cv2
import numpy as np

from vehicle_pipeline.contact_shadow import complete_contact_shadow
from vehicle_pipeline.shadow_selection import finish_ground_shadow


def _disk(radius):
    diameter = 2 * max(1, round(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def _busy_floor(lum, ground, width):
    """Reject extended repeating light/dark floor transitions, such as tiles."""
    step = max(3, round(width * .025))
    usable = ground & (lum > 20) & (lum < 220)
    pairs = usable[:, step:] & usable[:, :-step]
    contrast = cv2.absdiff(lum[:, step:], lum[:, :-step])
    counts = pairs.sum(axis=1)
    # Relative contrast also catches patterns on dark studio floors.
    brighter = np.maximum(lum[:, step:], lum[:, :-step])
    varied = ((contrast > np.maximum(12, .23*brighter)) & pairs).sum(axis=1)
    repeated = (counts > .6 * width) & (varied > .35 * counts)
    return repeated.sum() > .06 * width


def guard_shadow(rgb, alpha, base, mode):
    """Reconsider unreliable casts, leaving the original full-res cutout alone."""
    scale = min(1., 720 / max(alpha.shape))
    size = tuple(max(1, round(k * scale)) for k in alpha.shape[::-1])
    mask = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > 127
    x, y, w, h = cv2.boundingRect(mask.astype('uint8'))
    if min(w, h) < 40:
        return base, mode

    # Fit a perspective-aware ground band using the lower outer quarters of
    # the car. Bumper edges alone can be much higher than the tire contacts.
    yy, xx = np.ogrid[:size[1], :size[0]]
    bottom = np.max(np.where(mask, yy, -1), axis=0)
    k = w // 4
    ends = [np.percentile(bottom[i:i+k], 85) for i in (x, x+w-k)]
    line = np.interp(np.arange(size[0]), [x+k/2, x+w-k/2], ends)
    floor = np.maximum(y + .70*h, line - .14*h)
    ground = (yy >= floor) & ~mask
    near = (xx >= x-.45*w) & (xx <= x+1.45*w) & (yy < y+1.6*h)
    shade = cv2.resize(base, size, interpolation=cv2.INTER_AREA)
    # A soft lateral shadow can legitimately reach above the fitted line.
    # Require substantial opacity outside the car before suppressing it.
    airborne = (shade > .35) & (yy < floor-.06*h) & ((xx < x) | (xx >= x+w))
    spill = airborne.sum() > .005*w*h
    fallback = mode == 'synthetic-fallback'
    lum = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    smooth = cv2.medianBlur(lum, 5)
    busy = _busy_floor(smooth, ground & near, w)

    def neutral():
        if fallback:
            return base, mode
        contact = complete_contact_shadow(alpha, None)[0]
        return finish_ground_shadow(alpha, contact), 'guarded-contact'

    # A full-width black matte or caption bar can connect to a dark cast.
    # Do not let that border create a new shadow on otherwise empty ground.
    footer = (smooth[-max(1, size[1]//10):] < 8).mean(axis=1)
    if busy or np.mean(footer > .85) > .20:
        return neutral()
    sample = lum[ground & near & (lum < 240)]
    if len(sample) < 300:
        return neutral() if spill else (base, mode)
    low, high = np.percentile(sample, [10, 85])
    if low >= .33*high or high-low <= 45:
        return neutral() if spill else (base, mode)

    # Only use the silhouette of a substantial, high-contrast patch touching
    # the car. Suppress narrow dark seams before closing bright interruptions.
    dark = ((smooth < low+.43*(high-low)) & ground).astype('uint8')
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disk(.009*h))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, _disk(.055*h))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disk(.018*h))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    touching = cv2.dilate(mask.astype('uint8'), _disk(.04*h)).astype(bool) & ground
    hits = np.bincount(labels[touching], minlength=count)
    keep = (stats[:, cv2.CC_STAT_AREA] > .01*w*h) & (hits > .0006*w*h)
    keep[0] = False
    support = keep[labels] & ground
    core = support & near
    if not .035 < core.sum()/(w*h) < .8 or core.any(axis=0).sum() <= .35*w:
        return neutral() if spill else (base, mode)
    glare = core & (lum > max(190, high*1.25))
    if not (spill or fallback or glare.sum() > .003*w*h):
        return base, mode

    # Seal interior holes and carry the field under tire edges before blur.
    # Apply one attenuation level across the cast, preserving target texture.
    filled = support.astype('uint8')
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    filled[mask] = cv2.dilate(filled, _disk(.04*h))[mask]
    # Suppress small notches where a marking crosses the outer shadow edge.
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, _disk(.085*h),
                              borderType=cv2.BORDER_REPLICATE)
    field = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), max(1., .009*h))
    field *= min(1-low/high, .80)
    contact = base if fallback else complete_contact_shadow(alpha, None)[0]
    distance = cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, 5)
    weight = .40 + .60*np.exp(-distance/(.04*h))
    native = alpha.shape[::-1]
    return np.maximum(cv2.resize(field, native), cv2.resize(weight, native)*contact), 'guarded-cast'
