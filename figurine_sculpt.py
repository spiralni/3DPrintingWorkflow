"""Phase 11. Register front brush strokes and pose landmarks for Blender."""
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import trimesh

from illustration import read_art
import workflow


def strokes(rgb, mask, face):
    """Carve local colour transitions and round small, enclosed features."""
    smooth = ndi.gaussian_filter(rgb, (1.2,1.2,0))
    contrast = np.maximum.reduce([np.linalg.norm(d,axis=2) for d in np.gradient(smooth,axis=(0,1))])
    seam = ndi.gaussian_filter(np.clip((contrast-.035)/.16,0,1),1.4)
    # A closed contour can bound a button, an eye or other raised trim.
    regions,_ = ndi.label(mask & (seam<.18))
    sizes = np.bincount(regions.ravel())
    small = (sizes>mask.sum()*.00025) & (sizes<mask.sum()*.013)
    small[0] = False
    rounded = np.minimum(1.,ndi.distance_transform_edt(small[regions])/7)
    light = smooth.mean(axis=2)
    accent = np.clip((.32-light)*6,0,1) + .8*np.clip((light-.78)*6,0,1)
    height = .95*rounded - 1.35*seam + face*accent*1.65
    return ndi.gaussian_filter(height,1.55)


def joints(pose, xy, scale, vertices):
    """Shape the limb cross-section at each joint, on both sides of the mesh."""
    field = np.zeros(len(xy))
    used = []
    for segment in pose.get("segments",[]):
        name = segment["end"]
        kind = name.split("_")[-1]
        if kind not in ("elbow","wrist","knee","ankle"):
            continue
        a,b = [np.asarray(pose["joints"][key][:2]) for key in (segment["start"],name)]
        radius = float(segment["radii"][1])
        length = np.linalg.norm(b-a)
        if not np.isfinite(length+radius) or length<=0 or radius<=0:
            raise ValueError("Invalid limb in pose guide")
        axis = (b-a)/length
        relative = (xy-b)/radius
        along = relative @ axis
        across = relative @ np.array([-axis[1],axis[0]])
        local = (abs(along)<.5) & (abs(across)<.9)
        if local.sum()<8:
            continue
        # Infer actual depth from the shell. Guide depth is in drawing space.
        front,back = np.percentile(vertices[local,1],[3,97])
        depth = (vertices[:,1]-(front+back)/2)/(radius*scale)
        radial = np.hypot(across,depth)
        envelope = np.exp(-((radial-1)/.62)**2)
        if kind in ("wrist","ankle"):
            # Narrow the transition into the hand or foot.
            brush = -.88*np.exp(-(along/.30)**2)
        else:
            # Round the kneecap or elbow tip, recess the opposite flexion fold.
            tip = np.tanh(depth*2)*(1 if kind=="elbow" else -1)
            brush = .92*np.maximum(tip,0)*np.exp(-(along/.59)**2)
            brush += .48*np.minimum(tip,0)*np.exp(-(along/.22)**2)
        field += envelope*brush
        used.append(name)
    return field,used


def prepare(mesh, source, guide, data):
    rgb,mask = read_art(source)
    if guide and list(guide["canvas"])!=list(mask.shape[::-1]):
        raise ValueError("Pose canvas differs from reference image")
    pose = guide.get("pose",{})
    y,x = np.nonzero(mask)
    bounds = np.array([x.min(),y.min()])
    span = np.array([np.ptp(x),np.ptp(y)])
    lo,hi = mesh.bounds
    v = mesh.vertices
    uv = np.column_stack((v[:,0]-lo[0],hi[2]-v[:,2]))/mesh.extents[[0,2]]
    xy = bounds + uv*span
    scale = mesh.extents[0]/span[0]
    if abs(mesh.extents[2]/(span[1]*scale)-1)>.18:
        raise ValueError("Use an upright STL and matching front drawing")
    # Check projection agreement at low resolution before drawing any strokes.
    def sample(width):
        size = np.maximum(1,np.rint(span*width/span.max())).astype(int)
        grid = np.indices(tuple(size[::-1]+1),dtype="f")/size[::-1,None,None]
        return grid*span[::-1,None,None]+bounds[::-1,None,None],(uv*size).T[::-1]
    grid,coords = sample(112)
    target = ndi.map_coordinates(mask,grid,order=0)
    projection = np.zeros_like(target)
    projection[tuple(coords.round().astype(int))] = True
    projection = ndi.binary_closing(projection,iterations=2,border_value=0)
    overlap = (projection & target).sum()/(projection | target).sum()
    if overlap<.75:
        raise ValueError("Poor front alignment. Check the reference, orientation and mesh resolution")
    grid,coords = sample(640)
    inside = ndi.map_coordinates(mask,grid,order=0)
    colors = np.stack([ndi.map_coordinates(c,grid,order=1) for c in rgb.transpose(2,0,1)],axis=2)/255.
    face = 0.
    if pose:
        head,neck = [np.array(pose["joints"][k][:2]) for k in ("head","neck")]
        r = max(1,np.linalg.norm(neck-head))
        face = np.clip((1-np.hypot((grid[0]-head[1])/r,(grid[1]-head[0])/(1.23*r)))*5,0,1)
    detail = ndi.map_coordinates(strokes(colors,inside,face),coords,order=1)
    anatomy,used = joints(pose,xy,scale,v)
    sharp = mesh.face_adjacency_angles >= np.deg2rad(35)
    locked = np.zeros(len(v),bool)
    # Pin all corners of BOTH incident faces, preserving the dihedral exactly.
    locked[mesh.faces[mesh.face_adjacency[sharp]]] = True
    locked |= ((v==lo)|(v==hi)).any(1)
    unit = mesh.extents[0]/100
    distance = cKDTree(v[locked]).query(v)[0]
    border = ndi.map_coordinates(ndi.distance_transform_edt(inside),coords,order=1)
    t = np.minimum(np.clip((border-2)/8,0,1),np.clip(distance/(1.8*unit),0,1))
    np.savez(data,vertices=v.astype("f"),faces=mesh.faces.astype("i"),locked=locked,
             taper=t*t*(3-2*t),detail=detail,anatomy=anatomy,unit=unit)
    return locked,dict(creases=int(sharp.sum()),joints=len(used),joint_names=used,
                       projection_iou=round(float(overlap),4),locked=int(locked.sum()))


async def sculpt(stl,source,parts,out,printer,backend):
    from pipeline import blender,check_mesh,copy_new
    guide = json.loads(Path(parts).read_text(encoding="utf-8")) if parts else {}
    mesh = trimesh.load_mesh(stl)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        data,output = Path(folder)/"inputs.npz",Path(folder)/"vertices.npy"
        locked,info = prepare(mesh,source,guide,data)
        info.update(await blender(backend,"blender_sculpt.py","sculpt",data=str(data),output=str(output)))
        result = np.load(output,allow_pickle=False)
        shifts = np.linalg.norm(result-mesh.vertices,axis=1)
        if (not np.isfinite(shifts).all() or np.any(shifts[locked]!=0) or
                shifts.max()>.025*mesh.extents[0]+1.e-4 or shifts.max()<1.e-5):
            raise ValueError("Invalid sculpt displacement or changed crease")
        mesh.vertices = result
        candidate = Path(folder)/"candidate.stl"
        workflow.save_stls((candidate,mesh))
        checked = workflow.inspect_stl(candidate,printer)
        check_mesh(checked)
        if checked["triangles"]!=len(mesh.faces):
            raise ValueError("Sculpt changed topology")
        copy_new(candidate,out)
    info.update(backend=backend,source=str(stl),guide=str(parts) if parts else None,
                moved=int((shifts>.001).sum()),max_change_mm=round(float(shifts.max()),5))
    return checked,info
