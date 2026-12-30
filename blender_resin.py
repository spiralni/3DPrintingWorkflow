"""Run via Blender MCP. Build support profiles using the oriented part in millimeters."""
import json
import math
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


def generate(folder):
    folder = Path(folder)
    plan = json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    with np.load(folder/"part.npz") as data:
        tree = BVHTree.FromPolygons(data["vertices"].tolist(), data["faces"].tolist(), all_triangles=True)
    rays = [(0., 0.)] + [(math.cos(i*math.pi/4), math.sin(i*math.pi/4)) for i in range(8)]

    def clear(a, b, margin=.12):
        for dx, dy in rays:
            p, q = (Vector((x+dx*(r+margin), y+dy*(r+margin), z)) for x,y,z,r in (a,b))
            if tree.ray_cast(p, q-p, (q-p).length)[0] is not None:
                return False
        return True

    def route(target):
        x, y, z = target["point"]
        r = max(plan["diameter"]/2, min(.8, z/85))
        neck = [x, y, z-.65, .23]
        tip = [x, y, z+.18, .16]
        # First try a straight post, then move the foot and lean the upper arm.
        for shift in (0, 2, 4, 6, 8, 10, 13, 16, 20):
            bend_z = z - 1.7 - 1.45*shift
            if bend_z < 1.25:
                break
            for i in range(16 if shift else 1):
                a = x + shift * math.cos(math.pi*i/8)
                b = y + shift * math.sin(math.pi*i/8)
                foot = [a,b,1.1,r]
                bend = [a,b,bend_z,r]
                if not clear(bend, neck) or not clear(foot, bend):
                    continue
                if shift and any(math.hypot(a-u,b-v) < 1.7*r for u,v,_,_ in posts):
                    continue
                posts.append((a,b,bend_z,r))
                return [[a,b,0,1.95], [a,b,.55,1.68], foot, bend, neck, tip], "plate"
        # A trapped overhang may need a removable tip on both ends.
        bottom = tree.ray_cast(Vector((x,y,z-.1)), Vector((0,0,-1)), z)[0]
        if bottom is not None and z-bottom.z > 2.6:
            p, q = [x,y,bottom.z+1.,r], [x,y,z-1.,r]
            if clear(p, q):
                return [[x,y,bottom.z-.16,.16], p, q, tip], "part"
        return None, "blocked"

    posts, profiles, records = [], [], []
    for target in plan["targets"]:
        profile, kind = route(target)
        records.append(dict(**target, anchor=kind))
        if profile is not None:
            profiles.append(profile)
        elif target["island"]:
            raise ValueError(f"Cannot reach required island at layer {target['island']}")
    # Diagonals start on an existing post and grow at less than 45 degrees from Z.
    pairs = set()
    for i, (x,y,h,r) in enumerate(posts):
        if h < 18:
            continue
        neighbors = sorted((math.hypot(x-u,y-v),j) for j,(u,v,k,_) in enumerate(posts)
                           if i != j and k >= .65*h)
        for d,j in neighbors[:2]:
            pair = tuple(sorted((i,j)))
            if not 1.5 < d < 10 or pair in pairs:
                continue
            pairs.add(pair)
            u,v,k,_ = posts[j]
            for level in np.arange(4, min(h,k)-1.35*d-1, 11):
                p, q = [x,y,level,.32], [u,v,level+1.35*d,.32]
                if clear(p,q):
                    profiles.append([p,q])
    report = dict(plate_posts=len(posts), part_posts=sum(t["anchor"]=="part" for t in records),
                  blocked=sum(t["anchor"]=="blocked" for t in records),
                  braces=len(profiles)-sum(t["anchor"]!="blocked" for t in records))
    (folder/"routes.json").write_text(json.dumps(dict(summary=report, contacts=records,
                                               profiles=profiles)), encoding="utf-8")
    return report


def preview(folder):
    """Separate scene with the part and editable support bodies in their print positions."""
    folder = Path(folder)
    scene = bpy.data.scenes.new("Resin • " + folder.name)
    scene.unit_settings.scale_length = .001
    for label, name, color in [("Part","part.npz",(.58,.68,.78,1)),
                               ("Supports","posts.npz",(.94,.35,.07,1))]:
        with np.load(folder/name) as arrays:
            data = bpy.data.meshes.new(label)
            data.from_pydata(arrays["vertices"].tolist(), [], arrays["faces"].tolist())
        data.update()
        obj = bpy.data.objects.new(label, data)
        obj.color = color
        mat = bpy.data.materials.new(label)
        mat.diffuse_color = color
        data.materials.append(mat)
        scene.collection.objects.link(obj)
    return scene.name
