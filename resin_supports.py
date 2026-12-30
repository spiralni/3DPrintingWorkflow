"""Local resin layer inspection, contact planning and solid verification in mm."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh

from workflow import BEDS

sys.path.insert(0, str(Path(__file__).resolve().parent / ".resin-runtime"))
import manifold3d as mf


def load(path):
    mesh = trimesh.load_mesh(path, process=False)
    mesh.merge_vertices(digits_vertex=8)
    if not mesh.is_volume or np.any(mesh.area_faces <= 0):
        raise ValueError("Expected a watertight, positively wound STL without degenerate faces")
    solid = mf.Manifold(mf.Mesh64(mesh.vertices, mesh.faces.astype(np.uint64)))
    if solid.status() != mf.Error.NoError or solid.is_empty():
        raise ValueError(f"Invalid solid: {solid.status()}")
    return mesh, solid


def islands(solid, layer):
    """At the layer midpoint each new connected region must overlap earlier resin."""
    if not .005 <= layer <= .25:
        raise ValueError("Use a layer height between .005 and .25 mm")
    # A fragment the printer cannot resolve is debris, not a part that needs a
    # post, and a patch it cannot lay down cannot hold anything up. Both limits
    # follow the printer's resolution, so they do not follow the layer height.
    minimum = .2
    support = .005
    *_, high = solid.bounding_box()

    def center(part):
        rings = part.to_polygons()
        polygon = shapely.Polygon(rings[0], rings[1:])
        return shapely.maximum_inscribed_circle(polygon, tolerance=.005).coords[0]

    previous = []          # the region below and the fragment it belongs to
    found = []
    for i in range(math.ceil(high / layer)):
        z = (i*layer + min(high, (i+1)*layer)) / 2
        current = solid.slice(z).decompose()
        fresh = []
        for part in current:
            x0, y0, x1, y1 = part.bounds()
            best = None
            for bounds, last, fragment in previous:
                if x0 < bounds[2] and y0 < bounds[3] and x1 > bounds[0] and y1 > bounds[1]:
                    area = (part ^ last).area()
                    if best is None or area > best[0]:
                        best = (area, fragment)
            # A region that shares too little with the layer below starts a new
            # fragment. It only needs a post once it is big enough to print.
            if best is None or best[0] < support:
                fragment = dict(size=part.area(), layer=None, z_mm=None, part=None,
                                plate=not i)
            else:
                fragment = best[1]
                fragment["size"] = max(fragment["size"], part.area())
            if not fragment["plate"] and fragment["layer"] is None and fragment["size"] >= minimum:
                fragment.update(layer=i+1, z_mm=z, part=part)
                found.append(dict(layer=i+1, z_mm=z, xy_mm=list(center(part)),
                                  area_mm2=part.area()))
            fresh.append((part.bounds(), part, fragment))
        previous = fresh
    return found


def scan(source, layer, report):
    _, solid = load(source)
    if solid.bounding_box()[2] < -1e-5:
        raise ValueError("Geometry below the build plate")
    issues = islands(solid, layer)
    if report:
        with report.open("x", encoding="utf-8") as output:
            json.dump(issues, output, indent=2)
    return dict(layer_mm=layer, islands=len(issues), first_layer=issues[0]["layer"] if issues else None)


def plan(source, folder, layer=.05, spacing=2.5, diameter=.8, overhang=45.):
    mesh, solid = load(source)
    if not (.005 <= layer <= .25 and 1 <= spacing <= 10 and .6 <= diameter <= 2 and 0 < overhang < 90):
        raise ValueError("Invalid resin settings")
    if mesh.bounds[0, 2] < 3:
        raise ValueError("Provide an oriented part with at least 3 mm lift")
    issues = islands(solid, layer)
    targets = []

    def add(hit, required):
        x, y, z = hit.position
        if not required and any(math.dist((x,y,z), t["point"]) < spacing*.65 for t in targets):
            return
        targets.append(dict(point=[x,y,z], island=required))

    for item in issues:
        xy = item["xy_mm"]
        hits = solid.ray_cast([*xy, 0], [*xy, item["z_mm"]])
        if not hits:
            raise ValueError(f"No underside at layer {item['layer']}")
        add(hits[-1], item["layer"])
    # Sample all downward surfaces, including overhangs above other geometry.
    low, high = mesh.bounds
    for x in np.arange(low[0]+spacing/2, high[0], spacing):
        for y in np.arange(low[1]+spacing/2, high[1], spacing):
            for hit in solid.ray_cast((x,y,0), (x,y,high[2]+1)):
                if hit.normal[2] < -math.cos(math.radians(overhang)):
                    add(hit, None)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder/"part.npz", vertices=mesh.vertices, faces=mesh.faces)
    job = dict(source=str(source.resolve()), layer=layer, diameter=diameter, spacing=spacing,
               overhang=overhang, islands=issues, targets=targets)
    (folder/"plan.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    return dict(islands=len(issues), contacts_requested=len(targets), job=str(folder.resolve()))


def post(profile, sides=16):
    """Loft circular sections with horizontal rings, including slanted arms."""
    rings = np.array(profile, dtype=float)
    if np.any(np.diff(rings[:, 2]) <= 0) or np.any(rings[:, 3] <= 0):
        raise ValueError("Invalid post dimensions")
    angle = np.arange(sides) * (2*np.pi/sides)
    unit = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(sides)))
    vertices = rings[:, None, :3] + rings[:, None, 3:] * unit
    ids = np.arange(len(rings)*sides).reshape((-1, sides))
    a = ids[:-1].ravel()
    b = np.roll(ids[:-1], -1, axis=1).ravel()
    cap = np.column_stack((np.zeros(sides-2, dtype=int), ids[0,1:-1], ids[0,2:]))
    faces = np.vstack((np.c_[a,b,b+sides], np.c_[a,b+sides,a+sides],
                       cap[:, ::-1], cap+ids[-1,0]))
    return mf.Manifold(mf.Mesh64(vertices.reshape((-1,3)), faces.astype(np.uint64)))


def triangulate(solid):
    if solid.status() != mf.Error.NoError or solid.is_empty():
        raise ValueError(f"Boolean operation failed: {solid.status()}")
    data = solid.to_mesh64()
    return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)


def finish(folder, printer):
    target = folder/"supported.stl"
    candidate = folder/"candidate.stl"
    if target.exists() or candidate.exists():
        raise FileExistsError("Use a fresh job folder")
    plan = json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    routes = json.loads((folder/"routes.json").read_text(encoding="utf-8"))
    with np.load(folder/"part.npz") as data:
        part = mf.Manifold(mf.Mesh64(data["vertices"], data["faces"].astype(np.uint64)))
    posts = mf.Manifold.batch_boolean([post(p) for p in routes["profiles"]], mf.OpType.Add)
    posts = posts.simplify(.002)
    raw = triangulate(posts)
    np.savez(folder/"posts.npz", vertices=raw.vertices, faces=raw.faces)
    joined = (part + posts).simplify(.002)
    mesh = triangulate(joined)
    # Two posts that only touch leave a zero-thickness membrane in the union.
    # It has no volume and would only confuse the slicer, so drop it.
    pieces = [piece for piece in mesh.split(only_watertight=False) if piece.volume > .001]
    if len(pieces) != 1:
        raise ValueError(f"Check bodies ({len(pieces)}), bed fit and plate contact")
    mesh = pieces[0]
    # The boolean and the decimation can sink the posts a fraction of a micron
    # below the plate; the model has to stand on it, so snap it back down.
    if abs(mesh.bounds[0][2]) > .01:
        raise ValueError("The supported model must stand on the build plate")
    mesh.apply_translation([0, 0, -mesh.bounds[0][2]])
    with candidate.open("xb") as file:
        file.write(mesh.export(file_type="stl"))
    check, solid = load(candidate)
    if check.body_count != 1 or not np.all(check.extents <= BEDS[printer]) or abs(check.bounds[0,2]) > .01:
        raise ValueError(f"Check bodies ({check.body_count}), bed fit and plate contact")
    remaining = islands(solid, plan["layer"])
    summary = dict(**routes["summary"], printer=printer, layer_mm=plan["layer"],
                   spacing=plan["spacing"], diameter=plan["diameter"], overhang=plan["overhang"],
                   layers=math.ceil(check.bounds[1,2]/plan["layer"]), before=len(plan["islands"]),
                   after=len(remaining), size_mm=check.extents.round(3).tolist(),
                   triangles=len(check.faces), volume_ml=round(check.volume/1000, 3))
    (folder/"inspection.json").write_text(json.dumps(dict(**summary, remaining=remaining),
                                                    indent=2), encoding="utf-8")
    if remaining:
        raise ValueError(f"{len(remaining)} unsupported islands. See inspection.json")
    candidate.rename(target)
    return dict(**summary, output=str(target.resolve()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("scan")
    check.add_argument("source", type=Path)
    check.add_argument("--layer", type=float, default=.05)
    check.add_argument("--report", type=Path)
    start = actions.add_parser("plan")
    start.add_argument("source", type=Path)
    start.add_argument("folder", type=Path)
    start.add_argument("--layer", type=float, default=.05)
    start.add_argument("--spacing", type=float, default=2.5)
    start.add_argument("--diameter", type=float, default=.8)
    start.add_argument("--overhang", type=float, default=45.)
    end = actions.add_parser("finish")
    end.add_argument("folder", type=Path)
    end.add_argument("--printer", choices=BEDS, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    print(json.dumps({"scan": scan, "plan": plan, "finish": finish}[action](**args)))
