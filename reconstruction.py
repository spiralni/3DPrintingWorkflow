"""Carve a signed 3D field from silhouettes and optional first-surface depths."""
import json

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.measure import marching_cubes
import trimesh


def silhouette(path, threshold, crop=False):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGBA")
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] < 255:
            mask = np.asarray(alpha) >= threshold
        else:
            mask = np.asarray(image.convert("L")) < threshold
    if not mask.any() or mask.all():
        raise ValueError(f"{path}: need both foreground and background")
    if crop:
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        mask = mask[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    return mask


def distances(mask):
    # Half a pixel from a boundary on either side. Pad for tightly cropped views.
    padded = np.pad(mask, 1)
    field = distance_transform_edt(padded) - distance_transform_edt(~padded)
    field -= 0.5 * np.sign(field)
    return field[1:-1, 1:-1].astype(np.float32)


def aligned(front, right, top, samples, threshold):
    if not right:
        raise ValueError("Provide a front image with --right or a JSON view manifest")
    f = silhouette(front, threshold, True)
    r = silhouette(right, threshold, True)
    # Match the common height. In the right view image-right points toward +Y.
    size = np.array([f.shape[1], r.shape[1] * f.shape[0] / r.shape[0], f.shape[0]])
    shape = np.rint(size * samples / size.max()).astype(int)
    if min(shape) < 2:
        raise ValueError("Too thin at this resolution, increase --samples")
    nx, ny, nz = shape

    def plane(mask, w, h):
        scaled = Image.fromarray(mask).resize((int(w), int(h)), Image.Resampling.NEAREST)
        return distances(np.asarray(scaled)[::-1].T)

    field = np.minimum(plane(f, nx, nz)[:, None, :], plane(r, ny, nz)[None, :, :])
    if top:
        t = silhouette(top, threshold, True)
        np.minimum(field, plane(t, nx, ny)[:, :, None], out=field)
    return field, dict(method="visual_hull", views=2 + int(bool(top)))


def axes(azimuth, elevation):
    a, e = np.radians([azimuth, elevation])
    u = np.array([np.cos(a), np.sin(a), 0])
    normal = np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)])
    return u, np.cross(normal, u)


def read_view(folder, view, threshold):
    if not isinstance(view, dict) or not isinstance(view.get("file"), str):
        raise ValueError("Each view needs a file")
    path = folder / view["file"]
    depth = None
    if path.suffix.lower() == ".npy":
        depth = np.load(path, allow_pickle=False)
        if not isinstance(depth, np.ndarray) or depth.ndim != 2 or depth.dtype.kind != "f":
            raise ValueError(f"{path}: expected a floating point depth image")
        mask = np.isfinite(depth)
        if not mask.any() or np.any((depth[mask] < 0) | (depth[mask] > 1)):
            raise ValueError(f"{path}: expected normalized depths in [0,1]")
        # A subpixel sample can be inside the silhouette but nearest to a miss.
        # Extend first-hit depths across the edge before sampling it.
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        depth = depth[tuple(nearest)].astype(np.float32)
    else:
        mask = silhouette(path, threshold)
    h, w = mask.shape
    if "projection" in view:
        if depth is not None:
            raise ValueError("Projection matrices require silhouette images")
        matrix = np.asarray(view["projection"], dtype=float)
        if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
            raise ValueError("Expected a finite 3x4 projection matrix")
        if np.linalg.matrix_rank(matrix) < 3:
            raise ValueError("Invalid camera projection")
    else:
        if w != h or "azimuth" not in view:
            raise ValueError("Orthographic views need a square image and azimuth")
        angles = np.array([view["azimuth"], view.get("elevation", 0)], dtype=float)
        if angles.shape != (2,) or not np.isfinite(angles).all():
            raise ValueError("Invalid view angles")
        u, v = axes(*angles)
        matrix = np.array([[*u, 0], [*(-v), 0], [0, 0, 0, 1]])
        matrix[:2] *= w
        matrix[:2, 3] = (w - 1) / 2
    return distances(mask), depth, matrix


def calibrated(source, samples, threshold):
    doc = json.loads(source.read_text(encoding="utf-8-sig"))
    views = doc.get("views") if isinstance(doc, dict) else None
    if not isinstance(views, list) or len(views) < 2:
        raise ValueError("Manifest needs at least two views")
    # World coordinates cover a unit cube. Work in slabs to bound scratch memory.
    axis = (np.arange(samples, dtype=np.float32) + 0.5) / samples - 0.5
    field = np.full((samples,) * 3, np.inf, dtype=np.float32)
    directions = []
    depth_count = 0
    for view in views:
        sdf, depth, matrix = read_view(source.parent, view, threshold)
        if matrix[2, 3] <= 0.5 * np.abs(matrix[2, :3]).sum():
            raise ValueError("All of the unit cube must be in front of the camera")
        # Ray through the world origin, accounting for the principal point.
        rows = matrix[:2, :3] - np.outer(matrix[:2, 3] / matrix[2, 3], matrix[2, :3])
        normal = np.cross(rows[1], rows[0])
        if np.linalg.norm(normal) == 0:
            raise ValueError("Camera cannot see the cube center")
        normal /= np.linalg.norm(normal)
        directions.append(normal)
        depth_count += int(depth is not None)
        for start in range(0, samples, 8):
            block = field[start:start+8]
            x = axis[start:start+8, None, None]
            y, z = axis[None, :, None], axis[None, None, :]

            def project(row):
                return row[0]*x + row[1]*y + row[2]*z + row[3]

            denom = project(matrix[2])
            coords = [project(matrix[i]) / denom for i in (1, 0)]
            distance = map_coordinates(sdf, coords, order=1, cval=-1)
            distance *= samples / max(sdf.shape)
            if depth is not None:
                hit = map_coordinates(depth, coords, order=0, mode="nearest")
                behind = 0.5 - project([*normal, 0]) - hit
                np.minimum(distance, behind * samples, out=distance)
            np.minimum(block, distance, out=block)
    if np.linalg.matrix_rank(directions, tol=1e-5) < 2 and not depth_count:
        raise ValueError("Use silhouettes from different directions")
    if any(np.any(np.take(field, [0, -1], axis=i) > 0) for i in range(3)):
        raise ValueError("Reconstruction reaches cube boundary, add margin or more views")
    return field, dict(method="depth_fusion" if depth_count else "visual_hull",
                       views=len(views), depth_views=depth_count)


def reconstruct(source, right, top, width, samples, threshold):
    if source.suffix.lower() == ".json":
        if right or top:
            raise ValueError("Specify all views inside the manifest")
        field, details = calibrated(source, samples, threshold)
    else:
        field, details = aligned(source, right, top, samples, threshold)
    return surface(field, width), details


def surface(field, width, thickness=None):
    if not np.any(field > 0):
        raise ValueError("No common solid, check alignment and silhouettes")
    vertices, faces, _, _ = marching_cubes(
        np.pad(field, 1, constant_values=-0.5), level=0, gradient_direction="ascent",
        allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.apply_translation(-mesh.bounds[0])
    mesh.apply_scale(width / mesh.extents[0])
    if thickness is not None:
        mesh.apply_scale([1, thickness / mesh.extents[1], 1])
    # Validate the same vertex precision and connectivity that an STL reader sees.
    mesh.vertices = mesh.vertices.astype(np.float32)
    mesh.merge_vertices()
    return mesh
