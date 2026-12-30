"""Create a shared reference surface, then fuse Blender first-hit depth maps."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from learned_photo import clean_density, fields
from reconstruction import axes, surface


def prediction(source, samples, mirror):
    density, light = fields(source, samples, mirror=mirror)
    density -= np.float32(np.log(25))
    clean_density(density)
    return density[::-1].transpose(1, 0, 2), light[::-1].transpose(1, 0, 2)


def align(first, other):
    # Maximize foreground intersection over integer translations. A shift of
    # zero is a candidate, so a good initial alignment cannot get worse.
    from scipy.signal import correlate
    a, b = first > 0, other > 0
    bounds = ndi.find_objects((a | b).astype(np.uint8))[0]
    x, y = a[bounds].astype("f"), b[bounds].astype("f")
    scores = correlate(x, y, mode="same", method="fft")
    shift = np.array(np.unravel_index(scores.argmax(), scores.shape)) - np.array(scores.shape)//2
    if np.any(shift):
        other = ndi.shift(other, shift, order=0, cval=-10)
    intersection = np.count_nonzero(a & (other > 0))
    return other, float(intersection / (a.sum() + b.sum() - intersection))


def prepare(path, source, samples, width, thickness, detail, **_):
    detail = .45 if detail is None else detail
    if not 0 <= detail <= 1 or not 0 < width <= 10000 or (
            thickness is not None and not 0 < thickness <= 10000):
        raise ValueError("Check width, thickness or detail")
    first, light = prediction(source, samples, False)
    other, overlap = align(first, prediction(source, samples, True)[0])
    fallback = overlap < .45
    if not fallback:
        # Anchor the photographed front, allowing more mirror influence at the rear.
        y = np.flatnonzero((first > 0).any(axis=(0, 2)))
        weight = np.linspace(.12, .48, len(y), dtype=np.float32)
        weight = np.interp(np.arange(samples), y, weight).astype(np.float32)
        first += weight[None, :, None] * np.clip(other - first, -3, 3)
    else:
        # The mirrored prior is unreliable for strongly asymmetric or cluttered
        # photos. Keep the photographed prediction and let later diffusion
        # views contribute only when their own consistency checks pass.
        other = None
    del other
    clean_density(first)
    # Concentrate the finer sampling grid on the subject, leaving a free-space band.
    box = ndi.find_objects((first > 0).astype(np.uint8))[0]
    crop = tuple(slice(max(0, s.start-5), s.stop+5) for s in box)
    zoom = min(2., 288 / max(first[crop].shape))
    base = ndi.zoom(first[crop], zoom, order=3)
    light = ndi.zoom(light[crop], zoom, order=3)
    clean_density(base)
    # Approximate a signed distance in grid units close to the surface.
    slope = np.zeros_like(base)
    for axis in range(3):
        slope += np.gradient(base, axis=axis)**2
    base /= np.sqrt(slope + .01)
    contrast = light - ndi.gaussian_filter(light, max(1., samples*zoom/80))
    guide = base + detail * zoom * np.tanh(12 * contrast)
    clean_density(guide)
    vertices, faces, _, _ = marching_cubes(guide, 0, gradient_direction="ascent",
                                            allow_degenerate=False)
    np.savez(path, vertices=vertices, faces=faces, base=base, light=light)
    report = dict(method="TripoSR+Blender", photos=1, hidden_geometry="inferred",
                  detail=detail, prediction_iou=round(overlap, 3))
    if fallback:
        report["warning"] = "Mirrored prediction disagreed. Used the original photo prediction."
    return report


def camera(view):
    u, v = axes(view["azimuth"], view["elevation"])
    return u, v, np.cross(u, v)


def reference(depth, light, center, size, view, output):
    """Render aligned grayscale references without shadows baked into depth."""
    n = len(depth)
    u, v, normal = camera(view)
    mask = np.isfinite(depth)
    row, col = np.nonzero(mask)
    points = ((col[:, None]+.5)/n-.5)*u + (.5-(row[:, None]+.5)/n)*v
    points += (.5-depth[mask, None])*normal
    tone = ndi.map_coordinates(light, (center + size*points).T, order=1)
    # Downweight grazing angles and reject discontinuities at occluding edges.
    dy, dx = np.gradient(depth * n)
    facing = np.nan_to_num(1 / np.sqrt(1 + dx*dx + dy*dy))
    image = np.zeros((n, n, 4), np.uint8)
    image[mask, :3] = (255 * (.2 + .8*tone.clip(0, 1)) * (.42 + .58*facing[mask]))[:, None]
    image[mask, 3] = 255
    Image.fromarray(image).save(output)
    return facing


def integrate(base, light, folder, doc, novel=None, detail=.45):
    """Fuse truncated distances near the surface. Retain the prior in occluded regions."""
    center, size = np.asarray(doc["center"]), doc["size"]
    inside = base > 0
    band = ndi.binary_dilation(inside, iterations=3) ^ ndi.binary_erosion(inside, iterations=3)
    index = np.nonzero(band)
    xyz = ((np.column_stack(index) - center) / size).astype(np.float32)
    total = np.zeros(len(xyz), np.float32)
    weights = np.zeros_like(total)
    for view in doc["views"]:
        path = folder / view["file"]
        depth = np.load(path, allow_pickle=False)
        n = len(depth)
        view["image"] = path.with_suffix(".png").name
        facing = reference(depth, light, center, size, view, folder / view["image"])
        u, v, normal = (a.astype(np.float32) for a in camera(view))
        uv = np.array([.5 - xyz @ v, .5 + xyz @ u]) * n - .5
        hit = ndi.map_coordinates(depth, uv, order=1, cval=np.nan)
        cosine = ndi.map_coordinates(facing, uv, order=1, cval=0)
        delta = (.5 - xyz @ normal - hit) * size
        valid = np.isfinite(hit) & (cosine > .3) & (np.abs(delta) < 4)
        # Reject hits on nearer parts. Grazing rays provide less normal information.
        weight = cosine[valid]**2 * (1 - (delta[valid]/4)**2)
        total[valid] += weight * delta[valid] * cosine[valid]
        weights[valid] += weight
    if not np.any(weights):
        raise ValueError("No valid surface projections")
    if novel:
        from novel_fusion import accumulate
        # Keep the Blender solution intact unless two independent views pass.
        extra = np.zeros_like(total)
        confidence = np.zeros_like(weights)
        if accumulate(folder, doc, novel, xyz, extra, confidence, detail):
            total += extra
            weights += confidence
        else:
            doc["diffusion"]["fallback"] = "Too few consistent views. Used Blender depths only."
    prior = np.clip(base[index], -3, 3)
    base[index] = (total + .12*prior) / (weights + .12)
    return base


def fuse(path, manifest, width, thickness, novel=None, detail=.45):
    manifest = Path(manifest)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as draft:
        field = integrate(draft["base"], draft["light"], manifest.parent, doc, novel, detail)
    doc["source"] = "inferred from one photograph"
    doc["projection"] = "orthographic"
    for view in doc.get("novel", []):
        view["projection"] = "perspective"
    manifest.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    clean_density(field)
    mesh = surface(field, width, thickness)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Invalid fusion. Reduce detail or increase samples")
    np.savez(path, vertices=mesh.vertices, faces=mesh.faces)
    report = dict(views=len(doc["views"]), manifest=str(manifest))
    if novel:
        info = doc["diffusion"]
        report.update(novel_views=len(doc["novel"]), novel_fused=info["fused"])
        if info["fused"]:
            report["method"] = "Zero123++/TripoSR/Blender"
        else:
            report.update(method="TripoSR+Blender", warning=info["fallback"])
    return report
