"""Phase 6. Project the four accepted side/rear depth fields onto an upright STL."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import trimesh

import workflow
from figurine_views import camera, bilinear


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def front_lock(mesh, xyz, depth):
    # Lock whole front-facing triangles, their shared rim, and the projected outline.
    locked = np.zeros(len(xyz),bool)
    locked[mesh.faces[mesh.face_normals[:,1]<=.02]] = True
    n = len(depth)
    uv = (n-1)/2+n*np.array([-xyz[:,2],xyz[:,0]])
    distance = ndi.distance_transform_edt(np.isfinite(depth))
    return locked | (bilinear(distance,uv)<5)


def observation(xyz, normals, view, anchor, depth, confidence, size, limit):
    """Return signed surface offsets and reliability for one native perspective camera."""
    if (anchor.shape!=(320,320) or depth.shape!=anchor.shape or confidence.shape!=anchor.shape
            or not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>1))):
        raise ValueError("Invalid registered depth grid")
    u,v,normal = camera(view)
    z = view["distance"]-xyz@normal
    uv = (len(anchor)-1)/2+view["focal_px"]*np.array([-xyz@v,xyz@u])/z
    hit = bilinear(anchor,uv)
    facing = normals@normal
    visible = np.isfinite(hit) & (np.abs(hit-z)<.006) & (facing>.18)
    valid = np.isfinite(anchor) & np.isfinite(depth)
    w = np.where(valid,confidence,0.)
    # Denoise the depth difference instead of blurring existing sculpted features.
    offset = np.where(valid,(anchor-depth)*size,0.)
    signal = ndi.gaussian_filter(w*offset,1.3)/ndi.gaussian_filter(w,1.3).clip(.0001)
    proposed = limit*np.tanh(bilinear(signal,uv)/(3*limit))
    weight = bilinear(w,uv)*np.clip(facing,0,1)**2
    return proposed,np.where(visible,weight,0.)


def prepare(stl, manifest, data):
    folder = manifest.parent
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if not doc.get("complete") or {v["azimuth"] for v in doc["level"] if v["accepted"]}!={90,180,270}:
        raise ValueError("Fusion requires both sides and the rear to pass Phase 5 checks")
    expected = doc.get("stl_sha256") or digest(Path(doc["stl"]))
    if digest(stl)!=expected:
        raise ValueError("Phase 5 references belong to a different STL. Regenerate with --fuse-views auto")
    def local(name):
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Reference file outside the view folder")
        return path
    rig = json.loads(local(doc["rig"]).read_text(encoding="utf-8"))
    cameras = {(v["azimuth"],v["elevation"]):v for v in rig["novel"]}
    mesh = trimesh.load_mesh(stl)
    size = float(rig["size"])
    if not (np.allclose(mesh.bounds.mean(0),rig["center"],atol=1e-4)
            and np.isclose(size,1.15*max(mesh.extents))):
        raise ValueError("STL and Phase 5 camera frame disagree")
    xyz = (mesh.vertices-rig["center"])/size
    front = next(v for v in rig["views"] if (v["azimuth"],v["elevation"])==(0,0))
    locked = front_lock(mesh,xyz,np.load(local(Path(doc["rig"]).parent/front["file"]),allow_pickle=False))
    limit = min(.75,float(mesh.extents[0])*.012)
    observations = {}
    for item in doc["native"]:
        az = item["azimuth"]
        if not item["accepted"] or az not in (90,150,210,270):
            continue
        pose = cameras[az,item["elevation"]]
        anchor = np.load(local(item["camera"]),allow_pickle=False)
        with np.load(local(item["registered"]),allow_pickle=False) as maps:
            value,weight = observation(xyz,mesh.vertex_normals,pose,anchor,
                                       maps["depth"],maps["confidence"],size,limit)
        weight[locked] = 0
        if np.any(weight>.025):
            observations[az] = value,weight
    if set(observations)!={90,150,210,270}:
        raise ValueError("Missing usable registered side or rear depths")
    values,weights = zip(*observations.values())
    # Fade across a physical distance instead of abruptly pinning one row of vertices.
    distance = cKDTree(mesh.vertices[locked]).query(mesh.vertices,k=1)[0]
    t = np.clip(distance/(4*limit),0,1)
    np.savez(data,vertices=mesh.vertices.astype("f"),faces=mesh.faces.astype("i"),taper=t*t*(3-2*t),
             locked=locked,values=np.asarray(values,dtype="f"),weights=np.asarray(weights,dtype="f"),limit=limit)
    return mesh,locked,limit,list(observations)


async def fuse(stl, manifest, out, printer, backend, log, *, optimize_geometry=False):
    from pipeline import blender,check_mesh,copy_new
    log("fusion: projecting registered rear and side depths")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        data = Path(temp)/"inputs.npz"
        output = Path(temp)/"vertices.npy"
        mesh,locked,limit,used = prepare(stl,manifest,data)
        if optimize_geometry:
            from geometry_optimization import optimize,select
            log("geometry: fitting registered depth and surface normals on CPU")
            stats,views = optimize(mesh,manifest,data,locked,limit,used)
        info = await blender(backend,"blender_fusion.py","fuse",data=str(data),output=str(output))
        result = np.load(output,allow_pickle=False)
        if optimize_geometry:
            result = select(mesh,result,used,views,stats)
            info["geometry"] = stats
        shifts = np.linalg.norm(result-mesh.vertices,axis=1)
        if (not np.isfinite(shifts).all() or np.any(shifts[locked]!=0)
                or shifts.max()>limit+1.e-4 or shifts.max()<1.e-5):
            raise ValueError("Invalid fusion displacement or changed front")
        mesh.vertices = result
        temp_stl = Path(temp)/"fused.stl"
        workflow.save_stls((temp_stl,mesh))
        checked = workflow.inspect_stl(temp_stl,printer)
        check_mesh(checked)
        if checked["triangles"]!=len(mesh.faces):
            raise ValueError("Fusion changed mesh topology")
        copy_new(temp_stl,out)
    info.update(backend=backend,source=str(stl),manifest=str(manifest),angles=used,
                locked=int(locked.sum()),front_change_mm=float(shifts[locked].max()),moved=int((shifts>.001).sum()),
                max_change_mm=round(float(shifts.max()),5))
    return checked,info
