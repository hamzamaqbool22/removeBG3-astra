"""Infer pavement attenuation from an aligned scene and empty plate.

The scene is a lighting measurement only. Reduce it to a smooth scalar
opacity field and one shadow tint shared by the whole photo. Never sample
the rendered car, blend its pixels into the output, or warp the cutout.
"""
import cv2
import numpy as np
from scipy.signal import find_peaks


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))


def _ramp(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3-2*t)


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), max(.65, sigma), borderType=cv2.BORDER_REPLICATE)


def _extend(values, valid, sigma):
    """Normalized convolution. Coarser levels fill larger gaps under the car."""
    weights = valid.astype(np.float32)
    layers = []
    num = values * weights
    for _ in range(5):
        weight = _blur(weights, sigma)
        layers.append((_blur(num, sigma) / np.maximum(weight, .0001), weight))
        if min(weights.shape) < 8:
            break
        num, weights = cv2.pyrDown(num), cv2.pyrDown(weights)
    field = layers.pop()[0]
    for value, weight in reversed(layers):
        prior = cv2.resize(field, weight.shape[::-1])
        field = prior + _ramp(weight/.28)*(value-prior)
    return field


def _ground(mask, rect):
    """Follow perspective using the low points of the original silhouette."""
    x, y, w, h = rect
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    bottom = np.max(np.where(mask, yy, -1), axis=0).astype(np.float32)
    edge = bottom[x:x+w]
    smoothed = _blur(edge[None], .012*w)[0]
    peaks, _ = find_peaks(smoothed, prominence=.022*h, distance=.13*w)
    peaks = peaks[smoothed[peaks] > y+.54*h] + x
    k = w//4
    ends = [np.percentile(edge[i:i+k], 85) for i in (0, w-k)]
    plane = np.interp(xx, [x+k/2, x+w-k/2], ends).astype(np.float32)
    if len(peaks) >= 2 and peaks[-1]-peaks[0] > .26*w:
        plane = np.interp(xx, peaks, smoothed[peaks-x]).astype(np.float32)
    # Fade the search boundary instead of cutting a long cast at the
    # horizon estimate. Real shadows can continue all the way off frame.
    floor = np.maximum(y+.44*h, plane-.50*h)
    weight = _ramp((yy-floor)/(.18*h))*_ramp((y+h+.85*w-yy)/(.14*w))
    weight *= _ramp(np.minimum(xx-x+.85*w, x+1.85*w-xx)/(.14*w))
    roi = weight > 0
    # Do not admit road through gaps between mirrors, glass, roof rails etc.
    envelope = cv2.erode(bottom[None], np.ones((1, 2*round(.045*w)+1), np.uint8))
    roi &= yy >= envelope-.018*h
    return roi, plane, bottom, peaks, weight.astype(np.float32)


def _contact(shape, rect, plane, bottom, peaks):
    """Low-frequency occlusion below the body plus small, dense tire contacts."""
    x, _, w, h = rect
    yy, xx = (a.astype(np.float32) for a in np.ogrid[:shape[0], :shape[1]])
    lateral = _ramp(np.minimum(xx-x, x+w-xx)/(.12*w))
    height = np.maximum(plane, bottom[None])
    gap = np.maximum(yy-height, 0)
    under = .46*lateral*np.exp(-.5*(gap/(.036*h))**2)
    under *= _ramp((yy-plane+.23*h)/(.15*h))
    for i in peaks:
        r = max(2, round(.034*w))
        level = float(np.percentile(bottom[max(0, i-r):i+r+1], 97))
        # A shallow dip in a bumper warrants less contact than a tire.
        wing = max(4, round(.11*w))
        shoulders = bottom[max(0, i-wing):i+wing+1]
        rise = (level-np.percentile(shoulders, 12))/h
        confidence = float(_ramp((rise-.022)/.042))
        yy0 = yy-level
        patch = .93*np.exp(-.5*(((xx-i)/(.046*w))**2+(yy0/(.019*h))**2))
        under = np.maximum(under, confidence*patch)
    return _blur(under*_ramp((yy-bottom[None]+.018*h)/(.018*h)), .003*w)


def _steep_contact(bottom, rect, contact, distance, peaks):
    """A foreshortened far tire can sit well above the other tire contacts.

    Look for a narrow ledge followed by a steep descent towards the camera.
    Extend only beneath that end of the vehicle and into the visible sill.
    """
    x, y, w, h = rect
    yy, xx = (v.astype(np.float32) for v in np.ogrid[:contact.shape[0], :contact.shape[1]])
    # With two low, widely spaced tires, require a distinct flat ledge.
    # A sloping rear overhang can otherwise look like a third wheel.
    low = peaks[bottom[peaks] >= y+.90*h]
    level_pair = len(low) > 1 and low[-1] - low[0] > .45*w
    for sign, start in ((1, x), (-1, x+w-1)):
        edge = bottom[x:x+w][::sign]
        far = float(np.median(edge[round(.018*w):round(.049*w)]))
        ledge = edge[round(.018*w):round(.083*w)]
        if level_pair and np.percentile(np.abs(ledge-far), 80) > .035*h:
            continue
        close = float(np.percentile(edge[round(.1*w):round(.27*w)], 85))
        # Some three-quarter views put the near tire farther inboard.
        positions = (peaks-start)*sign/w
        anchor = .045
        outer = np.flatnonzero((positions >= 0) & (positions < .13))
        inner = peaks[(positions > .19) & (positions < .53)]
        if len(outer) == 1 and len(inner) and close-far < .23*h:
            anchor = float(positions[outer[0]])
            far = float(bottom[peaks[outer[0]]])
            close = float(max(bottom[inner]))
        if not y+.35*h <= far < y+.70*h or close-far < .23*h:
            continue
        u = (xx-start)*sign/w
        # A distant wheel can be a thin sliver. Anchor it to its own
        # ground height, independently of the main contact curve.
        dy = (yy-far)/h
        sole = .83*np.exp(-.5*(((u-anchor)/.040)**2+(dy/.019)**2))
        slope = (close-far)/h
        band = _ramp((dy+.04)/.08)*_ramp((slope+.12-dy)/.10)
        # A fixed-width stripe between the wheels would miss the taper of
        # an angled body. Limit the shade to the visible edge on this side.
        near_sill = np.exp(-.5*(distance/(.036*w))**2)
        shadow = .68*band*near_sill*_ramp((.33-u)/.10)
        if len(outer) and len(inner):
            shadow *= _ramp((u-anchor+.01)/.075)
        np.maximum(contact, np.maximum(sole, shadow), out=contact)


def _under_bumper(gen, opacity, sl, base, b, dx, w, h):
    """Bridge a masked cast where the visible shadow meets a high bumper."""
    ys = slice(max(0, int(base-.06*h)), int(base+.14*h)+1)
    depth = np.arange(len(gen))[ys, None]-b
    shade = opacity[ys, sl]
    inside = gen[ys, sl] & (depth > -.02*h)
    near = cv2.dilate(shade, _disk(max(1, round(.065*w))))
    fade = _ramp((.15*h-depth)/(.065*h))*_ramp((.13*w-np.abs(dx))/(.04*w))
    patch = _blur(np.float32(inside*fade), .003*w)
    target = .93*patch*near*_ramp((near-.43)/.26)
    shade[:] = np.maximum(shade, target)
    # A shallow ledge beside that cast can be a distant tire.
    # Retain a narrow contact where it meets the road, tapering
    # away from the estimated outline rather than drawing a dot.
    sole = np.exp(-.5*((dx/(.042*w))**2+(depth/(.018*h))**2))
    support = _blur(patch, .022*w)
    join = sole*_ramp((support-.01)/.19)*_ramp((near-.36)/.24)
    shade[:] = np.maximum(shade, .84*join)


def _seat_tires(bottom, gen, rect, peaks, contact, opacity, measured):
    """Close narrow ground gaps where the two tread heights disagree."""
    if not len(peaks):
        return
    _, _, w, h = rect
    other = np.max(np.where(gen, np.arange(len(gen))[:, None], -1), axis=0)
    radius = round(.14*w)
    for p in peaks:
        sl = slice(max(0, p-radius), p+radius+1)
        b = bottom[sl]
        base = np.percentile(b, 98)
        dx = np.arange(len(bottom))[sl]-p
        rise = base-np.percentile(b[np.abs(dx) < .10*w], 15)
        ledge = (b > base-.035*h) & (np.abs(dx) < .075*w)
        if not ledge.any():
            continue
        offset = np.percentile(other[sl][ledge]-b[ledge], 80)
        # The generated mask can absorb a cast below a high bumper.
        # Only continue a dense neighboring shadow into such a gap.
        if rise < .055*h and .075*h < offset < .17*h:
            _under_bumper(gen, opacity, sl, base, b, dx, w, h)
        if rise < .055*h or offset < .008*h or offset > .075*h:
            continue
        # Use the silhouette alone to taper a clipped tread. Bound the
        # contact by the original contour and a narrow ground band.
        arc = _blur(np.maximum(other[sl], base-.16*h)[None], .009*w)[0]
        grip = _ramp((b-base+.08*h)/(.055*h))*_ramp((.13*w-np.abs(dx))/(.04*w))
        grip *= _ramp((arc-base+.036*h)/(.032*h))
        # Tighten the contact on the sunlit side. A dark oval extending
        # beyond the tread in bright light can make the car look suspended.
        row = min(len(gen)-1, int(base+.034*h))
        cast = _blur(opacity[row:row+1, sl], .025*w)[0]
        coverage = _ramp((cast-.05)/.4)
        level = np.minimum(arc-.002*h, np.minimum(b+.038*h, base+(.012+.013*coverage)*h))
        ys = slice(max(0, int(base-.10*h)), int(base+.1*h)+1)
        yy = np.arange(len(gen))[ys, None]
        falloff = (.011+.007*coverage)*h
        shadow = .88*grip*np.exp(-.5*(np.maximum(0, yy-level)/falloff)**2)
        shadow *= _ramp((yy-b+.018*h)/(.018*h))
        # On exposed pavement keep any added contact close to existing
        # shade. Permit a short continuation toward a nearby hard cast.
        shade = opacity[ys, sl]
        near = cv2.dilate(measured[ys, sl], _disk(max(1, round(.024*w))))
        anchored = _blur(_ramp((near-.085)/.20), .008*w)
        anchored = np.maximum(anchored, _ramp((shade-.085)/.20))
        shadow *= anchored
        patch = contact[ys, sl]
        patch[:] = np.maximum(patch, _blur(shadow, .0035*w))
        # A clipped outline can leave a bright wedge separating the sole
        # from an adjacent cast. Join only narrow gaps right at the tread.
        support = np.maximum(shade, patch)
        joined = cv2.morphologyEx(support, cv2.MORPH_CLOSE,
                                  np.ones((1, 2*round(.023*w)+1), np.uint8),
                                  borderType=cv2.BORDER_REPLICATE)
        weight = _ramp((.060*h-np.abs(yy-base))/(.034*h))
        weight = weight*_ramp((.13*w-np.abs(dx))/(.05*w))*anchored
        shade += weight*np.maximum(0, _blur(joined, .004*w)-support)


def _sill_light(opacity, contact, light, dark, unsafe, rect, bottom, plane, peaks):
    """Recover coherent strips of sunlit pavement below a high chassis."""
    if len(peaks) < 2 or peaks[-1]-peaks[0] < .45*rect[2]:
        return
    _, y, w, h = rect
    yy, xx = np.ogrid[:light.shape[0], :light.shape[1]]
    band = ((yy > bottom[None]) & (yy < plane-.05*h) & (yy < bottom[None]+.07*h)
            & (xx > peaks[0]) & (xx < peaks[-1]) & (bottom[None] > y+.48*h))
    lit = ~unsafe & band & (dark > 175) & (dark > light*.93)
    # Follow the edge of a strip if the light is coherent across the sill.
    # Ignore isolated glints and stop at measured shade.
    if not lit.any() or (lit & (opacity > .5)).sum() < .6*lit.sum():
        return
    supported = np.sum(lit, axis=0) >= 2
    width = max(5, round(.04*w))
    conf = cv2.blur(np.float32(supported[None]), (width, 1))
    if conf.max() < .65:
        return
    # Interpolate a short missing run between two visible stretches.
    # End each column at the first dark ground sample or the estimated edge.
    floor = np.max(np.where(lit, yy, -1), axis=0)
    weight = np.float32(supported[None])
    end = _blur(floor[None]*weight, .009*w) / np.maximum(.001, _blur(weight, .009*w))
    core = np.flatnonzero((conf[0] > .35) & supported)
    if core.size < 2:
        return
    end = np.interp(xx, core, end[0, core])
    conf = cv2.morphologyEx(conf, cv2.MORPH_CLOSE,
                            np.ones((1, 2*round(.065*w)+1), np.uint8),
                            borderType=cv2.BORDER_REPLICATE)
    sun = _ramp((conf-.14)/.42) * _ramp((end+2-yy)/3)
    known_shade = ~unsafe & (dark < .57*light) & band
    sun[np.maximum.accumulate(known_shade, axis=0)] = 0
    shade = 1-.94*_blur(np.float32(sun*band), .0015*w)
    opacity *= shade
    contact *= shade


def _support(ratio, valid, near, w, h):
    """Require a substantial connected cast close to the original vehicle."""
    seeds = ((ratio > .13) & valid).astype('uint8')
    seeds = cv2.morphologyEx(seeds, cv2.MORPH_OPEN, _disk(max(1, round(.005*w))))
    seeds = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, _disk(max(2, round(.013*w))))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
    area = stats[:, cv2.CC_STAT_AREA]
    touches = np.bincount(labels[near & valid], minlength=count)
    strong = np.bincount(labels[valid & (ratio > .21)], minlength=count)
    keep = (area > .002*w*h) & (touches > .00055*w*h) & (strong > .0009*w*h)
    keep[0] = False
    return keep[labels] & valid


def _apply(clean, field, tint, contact):
    # Multiply the empty plate only. Limit color on black tire contacts.
    out = np.empty_like(clean)
    size = clean.shape[1::-1]
    for k, gain in enumerate(tint):
        # Tint vanishes in deep occlusion. Limit the attenuation to the
        # measured lighting, even when the image has a strong color cast.
        cast = field - (gain-1)*field*(1-field)
        opacity = np.maximum(contact, np.minimum(.98, cast))
        out[..., k] = np.rint(clean[..., k]*(1-cv2.resize(opacity, size)))
    return out


def render_scene_shadow(alpha, scene, generated, clean):
    """Return shaded pavement and evidence, or None for guarded source fallback."""
    if (scene.shape != clean.shape or alpha.shape != generated.shape
            or clean.shape != (*alpha.shape, 3) or alpha.ndim != 2):
        raise ValueError('Misaligned scene layers')
    scale = min(1., 1024 / max(alpha.shape))
    size = tuple(max(1, round(d*scale)) for d in alpha.shape[::-1])

    def small(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    mask = small(alpha) > 127
    gen = small(generated) > 127
    rect = cv2.boundingRect(mask.astype('uint8'))
    _, _, w, h = rect
    overlap = (mask & gen).sum()/max(1, (mask | gen).sum())
    info = {'overlap': round(float(overlap), 4)}
    if min(w, h) < 48 or overlap < .72:
        return None, dict(info, reason='registration')

    roi, plane, bottom, peaks, fade = _ground(mask, rect)
    union = (alpha > 0) | (generated > 0)
    unsafe = small(union.astype('float32')) > 0
    distance = cv2.distanceTransform((~unsafe).astype('uint8'), cv2.DIST_L2, 5)
    plate = small(clean)
    light = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Only fully unmasked samples survive, including when downsampling.
    valid = roi & (distance > max(2., .004*w)) & (light > 25)
    valid = cv2.morphologyEx(valid.astype('uint8'), cv2.MORPH_OPEN,
                             _disk(max(2, round(.006*w)))).astype(bool)
    ref = small(scene)
    dark = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # White paint or lettering that appears only in the reference is
    # missing information. Interpolate across it instead of drawing it.
    valid &= ~((dark > 222) & (dark > light+14))
    strength = np.clip(1-dark/np.maximum(light, 1.), -.25, .98)
    sigma = max(1., .002*w)
    weight = _blur(valid.astype('float32'), sigma)
    ratio = _blur(strength*valid, sigma)/np.maximum(weight, .001)
    if valid.sum() < .01*w*h or np.mean(ratio[valid] < .13) < .04:
        return None, dict(info, reason='no-lit-ground')
    # If even sunlit pavement is much brighter in the reference, correct
    # for the exposure difference before interpreting weak soft shadows.
    offset = min(0., float(np.percentile(ratio[valid], 12))+.06)
    ratio = (ratio-offset)/(1-offset)
    shell = cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, 5)
    near = shell < .09*w
    selected = _support(ratio, valid, near, w, h)
    area = selected.sum()/(w*h)
    info.update(area=round(float(area), 4), contacts=len(peaks))
    if area < .008 or area > 1.25:
        return None, dict(info, reason='cast-area')
    core = selected & (ratio > .19)
    if core.sum() < .003*w*h or not (core & near).any():
        return None, dict(info, reason='weak-cast')
    tint = _light_color(ref, plate, ratio, core)
    info['tint'] = [round(float(v), 3) for v in tint]
    opacity, contact = _cast(ratio, valid, selected, distance, rect, plane, bottom, peaks)
    _avoid_double_shade(opacity, ratio, valid, plate, ref, w)
    opacity *= fade
    opacity[~roi] = 0
    contact[~roi] = 0
    _steep_contact(bottom, rect, contact, shell, peaks)
    _seat_tires(bottom, gen, rect, peaks, contact, opacity, ratio*selected)
    _sill_light(opacity, contact, light, dark, unsafe, rect, bottom, plane, peaks)
    contact[~roi] = 0
    opacity[~roi] = 0

    return _apply(clean, opacity, tint, contact), dict(info, reason='accepted')


def _light_color(ref, plate, ratio, core):
    # One robust chromaticity for the light, never a per-pixel color transfer.
    trans = ref[core].astype(np.float32)/np.maximum(plate[core], 20)
    scalar = np.median(1-ratio[core])
    tint = 1+(np.median(trans, axis=0)-scalar)/max(.15, min(scalar, 1-scalar))
    return 1+.96*(np.clip(tint, .57, 1.66)-1)


def _cast(ratio, valid, selected, distance, rect, plane, bottom, peaks):
    w = rect[2]
    # Separate penumbra from the slower changes in illumination within the
    # cast. Local normalization excludes both vehicle silhouettes.
    reach = max(3, round(.014*w))
    window = np.ones((2*reach+1, 2*reach+1), np.uint8)
    peak = cv2.dilate(ratio*selected, window)
    # Weak but sharply bounded casts should still retain their far edge.
    weak = float(_ramp((.76-np.percentile(ratio[selected], 90))/.16))
    # Measure the interior separately to avoid a wide penumbra on sunny days.
    interior = selected & (ratio > .60*peak)
    shade = _extend(ratio, interior, max(2., .010*w))
    # Hard casts use the local half-intensity contour. A weak shadow gets a
    # gradual transition instead of a binary threshold.
    edge = _ramp((ratio-.32*peak)/(.36*peak+.015))
    lower = cv2.erode(np.where(valid, ratio, 1.), window)
    crisp = _ramp((peak-lower-.11)/.16)*_ramp((.50-peak)/.18)
    # In dim light a crisp outline near the tire can fade rapidly with
    # distance. Leave the existing penumbra on distant, weak evidence.
    local = weak*crisp*_ramp((.24*w-distance)/(.21*w))
    edge *= _ramp((ratio-.125+.04*local)/(.155-.05*local))
    edge = cv2.morphologyEx(edge*selected, cv2.MORPH_CLOSE, _disk(max(1, round(.009*w))))
    edge = cv2.morphologyEx(edge, cv2.MORPH_OPEN, _disk(max(1, round(.003*w))))
    # Thin unlabelled gaps around a wheel are missing measurements, not
    # evidence of sunlight. Discard them from the normalized fill.
    trusted = valid & ~((edge < .1) & (ratio > .25) & (peak > .28))
    # Small pockets of exposed road in the generated underbody must not
    # become bright pinholes inside the shadow of the original car.
    under = np.arange(valid.shape[0])[:, None] < plane
    # Isolated gravel highlights become holes in valid. Close those holes
    # before deciding if a strip of sunlight is wide enough to keep.
    sun = cv2.morphologyEx((valid & (ratio < .28)).astype('uint8'),
                           cv2.MORPH_CLOSE, _disk(max(1, round(.002*w))))
    sun = cv2.morphologyEx(sun, cv2.MORPH_OPEN, _disk(max(2, round(.004*w))))
    trusted &= ~(under & (distance < .022*w) & (peak > .52) & (ratio < .28) & (sun == 0))
    footprint = _extend(edge, trusted, max(.70, .0009*w))
    opacity = np.clip(shade*footprint, 0., .97)
    # Preserve sharp sunlit outlines. Diffuse changes have lower contrast
    # across a short pavement patch and benefit from a gradual transition.
    diffuse = (1-_ramp((peak-lower-.19)/.32))*(1-.50*local)
    opacity += _blur(diffuse, .005*w)*(_blur(opacity, .010*w)-opacity)
    contact = _contact(valid.shape, rect, plane, bottom, peaks)
    # Fill the occluded band at the original tires. Lower opacity on open
    # pavement still permits a gap between a raised bumper and its cast.
    anchor = _ramp((contact-.05)/.40)
    opacity += (.96-opacity)*anchor*.31*footprint
    # A generated mask sometimes includes a large piece of the cast.
    # Continue the cast under the car wherever neither edit sees the road.
    missing = cv2.distanceTransform((~trusted).astype('uint8'), cv2.DIST_L2, 5)
    bridge = _ramp((missing-1)/(.017*w))*_ramp((shade-.25)/.50)
    # The bridge is deliberately broad, so compute it on a smaller grid.
    coarse = cv2.pyrDown(cv2.pyrDown(footprint))
    density = cv2.resize(_blur(coarse, .009*w), valid.shape[::-1])
    opacity = np.maximum(opacity, bridge*_ramp((density-.08)/.42)*shade)
    if weak:
        # Build extra density only in weak shadows close to the vehicle.
        near = np.exp(-distance/(.065*w))
        opacity += .46*weak*near*opacity*(1-opacity)
    contact *= .52+.48*_ramp((contact-.46)/.33)
    # Close only narrow holes where an uncertain generated wheel mask
    # crosses a measured shadow at the original wheel's ground level.
    yy = np.arange(valid.shape[0], dtype=np.float32)[:, None]
    level = _ramp((yy-plane+.14*rect[3])/(.08*rect[3]))
    tire = (yy <= bottom[None]) & (yy >= plane-.12*rect[3])
    support = np.maximum(opacity, tire.astype(np.float32)*.84)
    joined = cv2.morphologyEx(support, cv2.MORPH_CLOSE,
                              np.ones((1, 2*round(.027*w)+1), np.uint8))
    bridge = _blur(joined, .003*w)*level
    opacity = np.maximum(opacity, bridge*_ramp(1-distance/(.018*w)))
    return opacity, contact


def _avoid_double_shade(opacity, ratio, valid, plate, ref, w):
    """Ease out the cast where the empty-plate edit already left it in place."""
    shared = (np.max(cv2.absdiff(plate, ref), axis=2) <= 1) & valid
    untouched = cv2.erode(shared.astype('uint8'), _disk(2))
    if not untouched.any():
        return
    distance = cv2.distanceTransform(1-untouched, cv2.DIST_L2, 5)
    seam = 1-_ramp((distance-.035*w)/(.02*w))
    opacity *= 1-seam*(1-_ramp((ratio-.025)/.30))
    opacity[untouched > 0] = 0
