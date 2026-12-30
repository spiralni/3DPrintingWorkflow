"""Single-view solid inference and local file bridge for Blender MCP."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from reconstruction import distances, surface


def foreground(source, samples, threshold):
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        im.thumbnail((4*samples, 4*samples), Image.Resampling.LANCZOS)
        pixels = np.asarray(im)
    alpha = pixels[:, :, 3]
    if alpha.min() < threshold:
        mask = alpha >= threshold
    else:
        # Estimate the background from the border, including for light objects.
        rgb = pixels[:, :, :3].astype(np.float32)
        border = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        contrast = np.max(np.abs(rgb - np.median(border, axis=0)), axis=2)
        mask = contrast > max(1, threshold / 4)
    labels, count = ndi.label(mask)
    if not count:
        raise ValueError("No subject found. Use an isolated object or transparent background")
    index = np.bincount(labels.ravel())[1:].argmax() + 1
    crop = labels[ndi.find_objects(labels, max_label=index)[index-1]] == index
    h, w = crop.shape
    scale = samples / max(h, w)
    size = round(w*scale), round(h*scale)
    if min(size) < 4:
        raise ValueError("Subject too thin. Increase samples or use a clearer image")
    resized = Image.fromarray(crop.astype(np.uint8)*255).resize(size, Image.Resampling.LANCZOS)
    return (np.asarray(resized) >= 128)[::-1].T


def rounded_depth(sdf):
    # Union of inscribed balls. A ball at q contributes r(q)^2 - |p-q|^2
    # to squared half-depth at p. Maximize separately over each image axis.
    values = np.maximum(sdf, 0)**2
    for axis in (0, 1):
        lines = np.moveaxis(values, axis, 0)
        x = np.arange(len(lines), dtype=np.float32)
        penalty = (x[:, None] - x)**2
        for row in lines.T:
            row[:] = np.max(row - penalty, axis=1)
    return np.sqrt(np.maximum(values, 0))


def infer(source, width=100, samples=192, threshold=128, shape="auto", thickness=None, detail=None):
    if not 16 <= samples <= 384 or not 1 <= threshold <= 255 or not 0 < width <= 10000:
        raise ValueError("Invalid resolution, threshold or width")
    if thickness is not None and not 0 < thickness <= 10000:
        raise ValueError("Thickness must be in (0, 10000] mm")
    if shape == "learned":
        from learned_photo import reconstruct_photo
        return reconstruct_photo(source, width, samples, thickness, .45 if detail is None else detail)
    if detail is not None:
        raise ValueError("Detail requires the learned shape")
    mask = foreground(source, samples, threshold)
    nx = mask.shape[0]
    single_span = np.all(np.diff(np.pad(mask, ((1, 1), (0, 0))), axis=0).sum(axis=0) == 2)
    if shape == "auto":
        overlap = (mask & mask[::-1]).sum() / mask.sum()
        shape = "revolve" if single_span and overlap >= .96 else "inflate"
    if shape == "revolve":
        if not single_span:
            raise ValueError("Revolve needs one uninterrupted span per row. Use inflate")
        radii = mask.sum(axis=0) / 2
        x = np.arange(nx, dtype=np.float32) - (nx-1)/2
        radial = np.hypot(x[:, None], x[None, :])
        field = radii.astype(np.float32)[None, None, :] - radial[:, :, None]
    elif shape == "inflate":
        sdf = distances(mask)
        half = rounded_depth(sdf)
        ny = 2 * int(np.ceil(half.max())) + 1
        y = np.abs(np.arange(ny, dtype=np.float32) - ny//2)
        field = half[:, None, :] - y[None, :, None]
        np.minimum(field, sdf[:, None, :], out=field)
    else:
        raise ValueError("Use learned, auto, revolve or inflate")
    # Put a flat end exactly half a voxel beyond the first and last rows.
    for end in (0, -1):
        np.minimum(field[:, :, end], .5, out=field[:, :, end])
    mesh = surface(field, width, thickness)
    if mesh.body_count != 1 or not mesh.is_volume:
        raise ValueError("Disconnected or invalid solid. Clean the outline or increase samples")
    return mesh, dict(method=shape, views=1, hidden_geometry="inferred")


def bridge():
    """Exchange arrays on disk with Blender's separate Python runtime."""
    job = json.load(sys.stdin)
    path = Path(job["mesh"])
    if job["stage"] == "generate":
        from diffusion_views import generate, POSES
        options = job["options"]
        report = dict(cache=str(generate(**options)), poses=POSES,
                      steps=options["steps"], seed=options["seed"])
    elif job["stage"] == "prepare":
        from photo_views import prepare
        report = prepare(path, **job["options"])
    elif job["stage"] == "fuse":
        from photo_views import fuse
        report = fuse(path, **job["options"])
    elif job["stage"] == "draft":
        mesh, report = infer(**job["options"])
        np.savez(path, vertices=mesh.vertices, faces=mesh.faces)
    elif job["stage"] == "figurine":
        from illustration import reconstruct
        mesh, report = reconstruct(**job["options"])
        np.savez(path, vertices=mesh.vertices, faces=mesh.faces)
    elif job["stage"] == "finish":
        import trimesh
        from workflow import preflight
        with np.load(path, allow_pickle=False) as data:
            mesh = trimesh.Trimesh(data["vertices"].astype(np.float32), data["faces"])
        report = preflight(mesh, job["printer"], job["details"], Path(job["out"]))
    else:
        raise ValueError("Unknown modeling stage")
    print(json.dumps(report))


if __name__ == "__main__":
    try:
        bridge()
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(str(error))
