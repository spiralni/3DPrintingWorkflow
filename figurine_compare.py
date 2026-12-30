"""Compare full STL projections with an illustration, using the same front camera."""
import argparse
import asyncio
from base64 import b64encode
from html import escape
import json
import mimetypes
from pathlib import Path
import tempfile

import numpy as np


def render(data, folder, angles, poses=()):
    """Run in a fresh background Blender process, without changing the user's scene."""
    import bpy
    from mathutils import Vector

    if not bpy.app.background:
        raise RuntimeError("Comparison rendering requires a separate background Blender")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 544
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (.18, .21, .25)
    with np.load(data, allow_pickle=False) as model:
        vertices, faces = model["vertices"], model["faces"]
    vertices = (vertices - (vertices.max(0) + vertices.min(0)) / 2) / np.ptp(vertices[:, 0])
    mesh = bpy.data.meshes.new("STL")
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    # Retain creases on boolean lettering rather than rounding its walls in the preview.
    if hasattr(mesh, "set_sharp_from_angle"):
        mesh.set_sharp_from_angle(angle=float(np.radians(55)))
    obj = bpy.data.objects.new("STL", mesh)
    scene.collection.objects.link(obj)
    clay = bpy.data.materials.new("Clay")
    clay.use_nodes = True
    shader = clay.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (.25, .46, .59, 1.)
    shader.inputs["Roughness"].default_value = .67
    mesh.materials.append(clay)
    for point, power, size in [((-2, -3, 4), 370, 3), ((3, -2, 1), 120, 3), ((1, 2, 3), 400, 2)]:
        lamp = bpy.data.lights.new("Softbox", "AREA")
        lamp.energy, lamp.size = power, size
        light = bpy.data.objects.new("Softbox", lamp)
        scene.collection.objects.link(light)
        light.location = point
        light.rotation_euler = (-Vector(point)).to_track_quat("-Z", "Y").to_euler()
    camera = bpy.data.cameras.new("Orthographic")
    camera.type = "ORTHO"
    camera.ortho_scale = max(1.44, np.ptp(vertices[:, 2]) * 1.1,
                             np.linalg.norm(np.ptp(vertices[:, :2])) * 1.24)
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (0, -4, 0)
    scene.camera.rotation_euler = (np.pi / 2, 0, 0)
    # Save each result explicitly. The animation output path interprets # and braces.
    for angle in angles:
        obj.rotation_euler.z = np.radians(angle)
        bpy.ops.render.render()
        bpy.data.images["Render Result"].save_render(str(Path(folder) / f"view-{angle}.png"))
    if poses:
        # Match blender_views.perspective, including its center and 1.15 bounding scale.
        from mathutils import Matrix
        camera.type = "PERSP"
        camera.angle = float(np.radians(30))
        scene.render.resolution_x = scene.render.resolution_y = 320
        scene.camera.location.y = -1.85*1.15*float(np.ptp(vertices,axis=0).max())
        for az,el in poses:
            obj.matrix_world = (Matrix.Rotation(float(np.radians(el)),4,'X') @
                                Matrix.Rotation(float(-np.radians(az)),4,'Z'))
            bpy.ops.render.render()
            bpy.data.images["Render Result"].save_render(str(Path(folder)/f"guide-{az}-{el}.png"))
    return {"views": len(angles)+len(poses)}


def normalize(mask, width=384):
    from PIL import Image
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise ValueError("Empty silhouette")
    tight = mask[rows.min():rows.max()+1, cols.min():cols.max()+1]
    height = max(1, round(tight.shape[0] * width / tight.shape[1]))
    return np.asarray(Image.fromarray(tight).resize((width, height), Image.Resampling.NEAREST))


def overlap(first, second):
    a, b = map(normalize, (first, second))
    if len(b) > len(a):
        a, b = b, a
    gap = len(a) - len(b)
    b = np.pad(b, ((gap//2, gap-gap//2), (0, 0)))
    return round(float(np.count_nonzero(a & b) / np.count_nonzero(a | b)), 4)


def gallery(source, results, out):
    """Write a portable local comparison. Embed the unmodified reference and Blender renders."""
    def picture(path, label, angle=None):
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = b64encode(path.read_bytes()).decode("ascii")
        attrs = "" if angle is None else f'data-angle="{angle}"' + (" hidden" if angle else "")
        return f'<img {attrs} alt="{escape(label)}" src="data:{mime};base64,{data}">'

    cards = [f'<article><h2>Original illustration</h2><figure>{picture(source, "Drawing")}</figure>'
             f'<b>{escape(source.name)}</b><p>Fixed reference</p></article>']
    names = {0: "Front", 40: "Three-quarter", 90: "Side", 180: "Back"}
    buttons = ""
    for label, folder in results.items():
        info = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
        if Path(info["source"]).resolve() != source.resolve():
            raise ValueError("Each render must use the same reference")
        angles = info["views"]
        sizes = " × ".join(f"{n:.2f}" for n in info["size_mm"])
        views = "".join(picture(folder/f"view-{a}.png", label+" "+names[a], a) for a in angles)
        cards.append(f'<article><h2>{escape(label)}</h2><figure>{views}</figure>'
                     f'<b>{100*info["front_iou"]:.2f}% front overlap</b><p>{sizes} mm</p></article>')
        if len(angles) > 1:
            buttons = "".join(f'<button aria-pressed="{str(a==0).lower()}" value="{a}">{names[a]}</button>'
                              for a in angles)
    with out.open("x", encoding="utf-8") as html:
        html.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Illustration to figurine</title>
<style>
*{box-sizing:border-box}body{background:#edf2f4;color:#142e3c;font:16px/1.5 system-ui;margin:4vw auto;
width:93%;max-width:1500px}header{display:flex;justify-content:space-between;align-items:center;
flex-wrap:wrap;gap:12px}h1{margin:0;font-size:clamp(26px,3vw,42px);letter-spacing:-.04em}
button{font:inherit;font-size:14px;border:0;border-radius:6px;background:white;color:#234454;
padding:8px 13px;cursor:pointer;margin:2px}button[aria-pressed=true]{background:#15495e;color:white}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:14px;
margin:24px 0}article{background:white;padding:18px;border-radius:14px;border:1px solid #d8e1e6}
h2{font-size:17px;margin:0}figure{margin:12px 0;aspect-ratio:544/640}img{object-fit:contain;
width:100%;height:100%}b{font-size:15px;color:#0d6862}p{margin:3px 0;font-size:14px;color:#47606d}
footer{max-width:880px}footer p{font-size:15px;margin-bottom:8px}
</style><header><h1>Illustration to figurine</h1><nav>"""+buttons+"</nav></header><main>"+
                   "".join(cards)+"""</main><footer>
<p>Front overlap measures silhouette intersection divided by union. Each outline is centered
and scaled to the same width, preserving its proportions. Dimensions are X × Y × Z.</p>
<p>Only the front outline is scored. Compare the face, brim, hands and shoes visually.
Depth and rear details are inferred. The blue material is for viewing only.</p></footer>
<script>for(const b of document.querySelectorAll('button'))b.onclick=()=>{
for(const v of document.querySelectorAll('[data-angle]'))v.hidden=v.dataset.angle!==b.value
for(const t of document.querySelectorAll('button'))t.setAttribute('aria-pressed',String(t===b))
}</script></html>""")


async def compare(source, stl, folder, front_only=False, label="Reconstruction", before=None):
    from PIL import Image
    import trimesh
    from pipeline import blender
    from illustration import read_art

    _, mask = read_art(source)
    mesh = trimesh.load_mesh(stl)
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    angles = [0] if front_only else [0, 40, 90, 180]
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "mesh.npz"
        np.savez(data, vertices=mesh.vertices, faces=mesh.faces)
        await blender("background", "figurine_compare.py", "render",
                      data=str(data), folder=str(folder), angles=angles)
    with Image.open(folder / "view-0.png") as front:
        score = overlap(mask, np.asarray(front.getchannel("A")) >= 128)
    result = dict(front_iou=score, size_mm=mesh.extents.round(2).tolist(),
                  source=str(source.resolve()), stl=str(stl.resolve()), views=angles)
    (folder / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = dict(front_iou=score, comparison=str(folder / "comparison.html"))
    results = {}
    if before is not None:
        from qwen_guide import edge_match
        prior = folder/"before"
        title = "Before facial refinement" if label=="Phase 12" else "Before sculpt"
        baseline = await compare(source,before,prior,front_only,label=title)
        results[title] = prior
        summary["before_front_iou"] = baseline["front_iou"]
        scores = [edge_match(source,p/"view-0.png",facial=label=="Phase 12") for p in (prior,folder)]
        if label=="Phase 12":
            summary["face_edges"] = {k:[s[k] for s in scores] for k in scores[0] if k!="internal_edges"}
            scores = [s["internal_edges"] for s in scores]
        summary["internal_edges"] = scores
    results[label] = folder
    gallery(source, results, folder / "comparison.html")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("stl", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--front-only", action="store_true")
    print(json.dumps(asyncio.run(compare(**vars(parser.parse_args())))))
