"""Register diffusion views to Blender cameras and integrate relative depth."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from reconstruction import axes


def region(mask):
    labels, count = ndi.label(mask)
    if not count:
        raise ValueError("No foreground in generated view")
    mask = labels == np.bincount(labels.ravel())[1:].argmax()+1
    coords = np.array(np.nonzero(mask))
    lo, hi = np.percentile(coords, [1, 99], axis=1)
    return mask, (lo+hi)/2, max(hi-lo)


def register(anchor, relative, image, *, mapping=False):
    """Remove image framing differences without stretching individual parts."""
    border = np.concatenate([relative[0], relative[-1], relative[:, 0], relative[:, -1]])
    bg = np.median(border)
    # Zero123++ generates on a neutral backdrop. Monocular depth alone may
    # mistake a background gradient for a surface extending to the frame.
    edges = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    difference = np.max(np.abs(image.astype(float) - np.median(edges, axis=0)), axis=2)
    foreground = ndi.binary_fill_holes(ndi.binary_closing(difference > 22, iterations=2))
    if foreground.mean() < .02 or foreground.mean() > .90:
        foreground = relative > bg + .12*(np.percentile(relative, 98)-bg)
    mask, origin, span = region(foreground)
    target, center, extent = region(np.isfinite(anchor))
    if span < 20 or extent < 20:
        raise ValueError("Subject too small")
    coords = (np.indices(anchor.shape).reshape(2, -1) - center[:, None]) * (span/extent)
    coords = (coords + origin[:, None]).reshape((2,) + anchor.shape)
    warped = ndi.map_coordinates(mask, coords, order=0)
    overlap = target & warped
    iou = overlap.sum() / (target | warped).sum()
    if iou < .40:
        raise ValueError("Silhouettes disagree")
    inverse = ndi.map_coordinates(relative, coords, order=1)
    # Robustly fit affine inverse depth only on shared foreground. This
    # resolves monocular scale and shift in the Blender camera frame.
    shared = ndi.binary_erosion(overlap, iterations=2)
    if shared.sum() < 100:
        raise ValueError("Too little shared surface")
    x, y = inverse[shared].astype(float), 1/anchor[shared].astype(float)
    keep = np.ones(len(x), bool)
    for _ in range(3):
        slope, offset = np.linalg.lstsq(np.c_[x[keep], np.ones(keep.sum())], y[keep], rcond=None)[0]
        err = np.abs(slope*x+offset-y)
        keep = err <= max(3*np.median(err), 1e-5)
    corr = np.corrcoef(x, y)[0, 1]
    if slope <= 0 or not np.isfinite(corr) or corr < .18:
        raise ValueError("Inconsistent depth")
    fitted = 1 / np.maximum(slope*inverse+offset, .1)
    # Smaller depths are closer. Limit fine color displacement to visible areas.
    gray = ndi.map_coordinates(image.mean(axis=2).astype("f") / 255, coords, order=1)
    contrast = gray - ndi.gaussian_filter(gray, 1.7)
    confidence = np.clip(ndi.distance_transform_edt(shared)/4, 0, 1) * iou * corr
    result = fitted, contrast, confidence, float(iou), float(corr)
    return (*result, coords, warped) if mapping else result


def accumulate(folder, doc, novel, xyz, total, weights, detail):
    size = doc["size"]
    with np.load(novel["cache"], allow_pickle=False) as data:
        images, depths = data["images"], data["depth"]
    used = 0
    for view, image, relative in zip(doc["novel"], images, depths, strict=True):
        name = f"novel_{view['azimuth']}_{view['elevation']}"
        view["image"] = name + ".png"
        Image.fromarray(image).save(folder / view["image"])
        anchor = np.load(folder/view["file"], allow_pickle=False)
        try:
            fitted, contrast, conf, iou, corr = register(anchor, relative, image)
        except ValueError as error:
            view["rejected"] = str(error)
            continue
        u, v = axes(view["azimuth"], view["elevation"])
        normal = np.cross(u, v)
        z = view["distance"] - xyz @ normal.astype("f")
        focal = view["focal_px"]
        uv = (len(anchor)-1)/2 + focal * np.array([-xyz @ v.astype("f"), xyz @ u.astype("f")]) / z
        # Depth jumps and grazing rays give unreliable projective distances.
        gy, gx = np.gradient(anchor)
        facing = np.nan_to_num(1/np.sqrt(1 + (gx*gx+gy*gy)*(focal/anchor)**2))
        confidence = conf * facing**2
        # Bound systematic error while retaining local changes across the view.
        residual = (anchor-fitted) * size
        residual = 2.5*np.tanh(residual/2.5) + detail*np.tanh(contrast*12)
        corrected = anchor - residual/size
        corrected[confidence <= 0] = np.nan
        view["depth"] = name + ".npy"
        np.save(folder/view["depth"], corrected.astype("f"))
        weight = ndi.map_coordinates(confidence, uv, order=1)
        hit = ndi.map_coordinates(corrected, uv, order=1, cval=np.nan)
        delta = (z-hit)*size
        valid = np.isfinite(delta) & (weight > .01) & (np.abs(delta) < 4)
        if not valid.any():
            view["rejected"] = "No consistent projections"
            continue
        w = weight[valid] * (1 - (delta[valid]/4)**2)
        total[valid] += w * delta[valid] * ndi.map_coordinates(facing, uv[:, valid], order=1)
        weights[valid] += w
        view.update(iou=round(iou, 3), correlation=round(corr, 3))
        used += 1
    doc["diffusion"] = dict(model="Zero123++ v1.2", depth="Depth Anything V2 Small",
                            seed=novel["seed"], steps=novel["steps"], accepted=used,
                            fused=used if used >= 2 else 0)
    return used >= 2
