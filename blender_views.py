"""Run in Blender via execute_blender_code. No scene changes or rendering required."""
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def capture(folder, objects=None, pixels=256):
    """Save six orthographic first-hit depth maps of evaluated meshes."""
    objects = bpy.context.selected_objects if objects is None else objects
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, faces = [], []
    for obj in objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            offset = len(vertices)
            vertices.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
            faces.extend(tuple(offset + i for i in p.vertices) for p in mesh.polygons)
        finally:
            evaluated.to_mesh_clear()
    return capture_geometry(folder, vertices, faces, pixels)


def reference_cameras(data, folder, poses, pixels=320):
    """Capture a fixed STL at the native diffusion poses and level reference angles."""
    with np.load(data, allow_pickle=False) as model:
        manifest = capture_geometry(folder, model["vertices"], model["faces"].tolist(),
                                    pixels=pixels, novel=poses)
    return dict(manifest=manifest)


def capture_geometry(folder, vertices, faces, pixels=256, oblique=False, novel=()):
    if not len(faces) or not 16 <= pixels <= 2048:
        raise ValueError("Need mesh faces and 16-2048 pixels")
    points = np.asarray(vertices, dtype=float)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    span = np.ptp(points, axis=0)
    size = 1.04 * np.linalg.norm(span) if oblique else 1.15 * span.max()
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Invalid mesh bounds")
    tree = BVHTree.FromPolygons(((points - center) / size).tolist(), faces)
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    views = []
    poses = [(0, 0), (90, 0), (180, 0), (270, 0), (0, 90), (0, -90)]
    if oblique:
        poses.extend((az, el) for el in (35, -35) for az in (45, 135, 225, 315))
    for az, el in poses:
        a, e = np.radians([az, el])
        right = Vector((np.cos(a), np.sin(a), 0))
        normal = Vector((np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)))
        up = normal.cross(right)
        depth = np.full((pixels, pixels), np.nan, dtype=np.float32)
        offsets = [(i + 0.5) / pixels - 0.5 for i in range(pixels)]
        columns = [right * x for x in offsets]
        for row, y in enumerate(offsets):
            origin = normal * 0.5 - up * y
            for col, shift in enumerate(columns):
                dist = tree.ray_cast(origin + shift, -normal, 1.0)[3]
                if dist is not None:
                    depth[row, col] = dist
        name = f"depth_{az}_{el}.npy"
        with (folder / name).open("xb") as stream:
            np.save(stream, depth)
        views.append(dict(file=name, azimuth=az, elevation=el))
    doc = {"views": views, "center": center.tolist(), "size": float(size)}
    if novel:
        doc["novel"] = [perspective(tree, folder, *pose) for pose in novel]
    manifest = folder / "views.json"
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(doc, stream, indent=2)
    return str(manifest)


def perspective(tree, folder, az, el, n=320, fov=30., distance=1.85):
    """Axial depth at a diffusion camera, in normalized model coordinates."""
    a, e = np.radians([az, el])
    u = Vector((np.cos(a), np.sin(a), 0))
    normal = Vector((np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)))
    v = normal.cross(u)
    origin = distance * normal
    focal = n / (2*np.tan(np.radians(fov)/2))
    axis = [(i+.5-n/2)/focal for i in range(n)]
    columns = [u*x for x in axis]
    depth = np.full((n, n), np.nan, np.float32)
    for row, y in enumerate(axis):
        direction = -normal - v*y
        for col, offset in enumerate(columns):
            hit = tree.ray_cast(origin, direction+offset)[0]
            if hit is not None:
                depth[row, col] = distance - hit.dot(normal)
    name = f"anchor_{az}_{el}.npy"
    np.save(folder/name, depth)
    return dict(file=name, azimuth=az, elevation=el, focal_px=float(focal), distance=distance)
