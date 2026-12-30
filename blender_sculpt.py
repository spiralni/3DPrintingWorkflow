"""Blender sculpt brushes on an unlinked mesh. No changes to the open scene."""
from pathlib import Path
import runpy
import numpy as np


def polish(vertices, normals, edges, taper):
    """Relax surface noise along normals, damping across changes in curvature."""
    a,b = edges.T
    w = np.maximum(0,(normals[a]*normals[b]).sum(1))**12
    n = len(vertices)
    degree = np.maximum(np.bincount(a,w,n)+np.bincount(b,w,n),1.e-8)
    points = vertices.astype(float)
    for _ in range(5):
        gap = points[b]-points[a]
        laplace = np.column_stack([(np.bincount(a,w*d,n)-np.bincount(b,w*d,n))/degree
                                   for d in gap.T])
        points += normals*(.48*taper*(laplace*normals).sum(1))[:,None]
    return points-vertices


def visibility(edges,facing):
    """Feather the mask toward occlusions, without blurring the brush itself."""
    a,b = edges.T
    n = len(facing)
    degree = (np.bincount(a,minlength=n)+np.bincount(b,minlength=n)).clip(1)
    mask = facing.copy()
    for _ in range(4):
        mean = (np.bincount(a,mask[b],n)+np.bincount(b,mask[a],n))/degree
        mask = np.minimum(facing,.3*mask+.7*mean)
    return mask


def sculpt(data,output):
    import bpy
    from mathutils.bvhtree import BVHTree
    safe_move = runpy.run_path(str(Path(__file__).with_name("blender_fusion.py")))["safe_move"]
    with np.load(data,allow_pickle=False) as inputs:
        v,faces = inputs["vertices"],inputs["faces"]
        taper,locked,unit = inputs["taper"],inputs["locked"],float(inputs["unit"])
        detail,anatomy = inputs["detail"],inputs["anatomy"]
    mesh = bpy.data.meshes.new("Temporary figurine sculpt")
    try:
        mesh.from_pydata(v.tolist(),[],faces.tolist())
        mesh.update()
        normals = np.empty_like(v)
        mesh.vertices.foreach_get("normal",normals.ravel())
        edges = np.empty((len(mesh.edges),2),dtype="i")
        mesh.edges.foreach_get("vertices",edges.ravel())
        delta = polish(v,normals,edges,taper)
        delta += normals*(unit*anatomy*taper)[:,None]
        # Only the first surface seen by the original camera gets colour strokes.
        tree = BVHTree.FromPolygons(v.tolist(),faces.tolist(),all_triangles=True)
        start = float(v[:,1].min()-unit)
        facing = np.clip((-normals[:,1]-.12)/.55,0,1)
        for i in np.flatnonzero(facing):
            x,y,z = v[i]
            hit = tree.ray_cast((x,start,z),(0,1,0))[0]
            if hit is None or abs(hit.y-y)>.02*unit:
                facing[i] = 0
        delta[:,1] -= unit*taper*detail*visibility(edges,facing)
        # Keep the original build envelope and limit brush travel to 2.5% width.
        delta *= np.minimum(1.,2.5*unit/np.maximum(np.linalg.norm(delta,axis=1),1.e-9))[:,None]
        delta = np.clip(delta,v.min(0)-v,v.max(0)-v)
        delta[locked] = 0
        result = safe_move(v,faces,delta,locked,edges)
        mesh.vertices.foreach_set("co",result.ravel())
        mesh.update()
        mesh.vertices.foreach_get("co",result.ravel())
        np.save(output,result,allow_pickle=False)
        return dict(blender=bpy.app.version_string)
    finally:
        bpy.data.meshes.remove(mesh)
