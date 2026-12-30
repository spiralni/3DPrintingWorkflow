"""One local Blender MCP call per reference. Example in README.md."""
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

import bpy
import bmesh
import numpy as np


def build(source, printer, width=100, *, shape="auto", thickness=None, samples=192,
          threshold=128, out=None, python="python", keep=True, detail=None, references=None,
          seed=42, steps=28, parts=None):
    """Use shape='diffusion' for six novel color views plus calibrated depth fusion."""
    source = Path(source).resolve()
    out = Path(out).resolve() if out else source.with_suffix(".stl")
    if printer not in ("saturn", "kobra") or out.suffix.lower() != ".stl":
        raise ValueError("Specify saturn or kobra and a .stl output")
    if out.exists():
        raise FileExistsError(out)
    if references is not None and shape not in ("multiview", "diffusion"):
        raise ValueError("references requires shape='multiview' or 'diffusion'")
    if parts and shape != "figurine":
        raise ValueError("A parts guide requires shape='figurine'")
    worker = Path(__file__).resolve().with_name("single_image.py")

    def run(stage, **data):
        result = subprocess.run(
            [str(python), "-E", str(worker)], input=json.dumps(dict(stage=stage, mesh=str(path), **data)),
            capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            message = result.stderr.strip() or "Modeling failed"
            raise RuntimeError(message.splitlines()[-1])
        return json.loads(result.stdout)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mesh.npz"
        options = dict(source=str(source), width=width, samples=samples, threshold=threshold,
                       shape=shape, thickness=thickness, detail=detail)
        if shape == "figurine":
            options["parts"] = str(Path(parts).resolve()) if parts else None
            details = run("figurine", options=options)
        elif shape in ("multiview", "diffusion"):
            dest = Path(references).resolve() if references else out.with_name(out.stem + "_views")
            if references is None and dest.exists():
                # Preserve references from an interrupted build while retrying the same STL.
                original = dest
                version = 2
                while dest.exists():
                    dest = original.with_name(f"{original.name}_{version}")
                    version += 1
            if dest.exists():
                raise FileExistsError(dest)
            novel = {}
            if shape == "diffusion":
                novel = run("generate", options=dict(source=str(source), seed=seed, steps=steps))
            details = run("prepare", options=options)
            capture = runpy.run_path(str(worker.with_name("blender_views.py")))["capture_geometry"]
            with np.load(path, allow_pickle=False) as draft:
                manifest = capture(dest, draft["vertices"], draft["faces"].tolist(),
                                   pixels=min(640, 2*samples), oblique=True, novel=novel.get("poses", ()))
            details.update(run("fuse", options=dict(manifest=manifest, width=width, thickness=thickness,
                                                     novel=novel, detail=details["detail"])))
        else:
            details = run("draft", options=options)
        data = bpy.data.meshes.new(source.stem)
        obj = None
        try:
            with np.load(path, allow_pickle=False) as draft:
                vertices, faces = draft["vertices"], draft["faces"]
            data.from_pydata(vertices.tolist(), [], faces.tolist())
            data.update()
            bm = bmesh.new()
            try:
                bm.from_mesh(data)
                if any(not v.is_manifold for v in bm.verts):
                    raise ValueError("Non-manifold draft. Check the subject outline")
                # Alternating steps soften sampling ridges while limiting shrinkage.
                for factor in (.45, -.46, .45, -.46):
                    bmesh.ops.smooth_vert(bm, verts=bm.verts[:], factor=factor,
                                          use_axis_x=True, use_axis_y=True, use_axis_z=True)
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                bm.to_mesh(data)
            finally:
                bm.free()
            coords = np.empty_like(vertices, dtype=np.float32)
            data.vertices.foreach_get("co", coords.ravel())
            coords -= coords.min(axis=0)
            coords *= np.ptp(vertices, axis=0) / np.ptp(coords, axis=0)
            data.vertices.foreach_set("co", coords.ravel())
            data.update()
            triangles = np.empty((len(data.polygons), 3), dtype=np.int32)
            data.loops.foreach_get("vertex_index", triangles.ravel())
            np.savez(path, vertices=coords, faces=triangles)
            report = run("finish", printer=printer, out=str(out), details=details)
            if keep and "output" in report:
                data.polygons.foreach_set("use_smooth", np.ones(len(triangles), dtype=bool))
                obj = bpy.data.objects.new(source.stem, data)
                # STL uses millimeters. Display at physical size in the current scene.
                obj.scale = (0.001 / bpy.context.scene.unit_settings.scale_length,) * 3
                obj["inferred_shape"] = details["method"]
                bpy.context.collection.objects.link(obj)
                report["object"] = obj.name
            return report
        finally:
            if obj is None:
                bpy.data.meshes.remove(data)
