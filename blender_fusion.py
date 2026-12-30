"""Blend registered observations on an unlinked Blender mesh in millimeters."""
import numpy as np


def displace(vertices, faces, normals, edges, values, weights, locked, limit, taper):
    """Robustly combine visible views and diffuse only the correction over mesh edges."""
    total = weights.sum(axis=0)
    estimate = (weights*values).sum(0)/np.maximum(total,1.e-8)
    # Suppress conflicts between cameras and weak grazing-angle observations.
    spread = (weights*(values-estimate)**2).sum(0)/np.maximum(total,1.e-8)
    confidence = np.minimum(1.,total/.32)/(1+4*spread/limit**2)
    offset = np.where(locked,0.,estimate*confidence)
    a,b = edges.T
    degree = (np.bincount(a,minlength=len(vertices))+np.bincount(b,minlength=len(vertices))).clip(1)
    def neighbors(data):
        return (np.bincount(a,data[b],len(vertices))+np.bincount(b,data[a],len(vertices)))/degree
    # Smooth the *vector* rather than following noisy normals at each vertex.
    # This keeps both sides of fine creases moving together.
    delta = normals*offset[:,None]
    for axis in range(3):
        component = delta[:,axis].copy()
        for _ in range(36):
            component = .25*component+.75*neighbors(component)
        delta[:,axis] = component*taper
    delta[locked] = 0
    return safe_move(vertices,faces,delta,locked)


def safe_move(vertices,faces,delta,locked,edges=None):
    # Back off locally on thin triangles. Never remesh, rescale or smooth the base.
    selected = faces[(~locked)[faces].any(1)]
    def cross(points):
        p,q,r = points[selected.T]
        return np.cross(q-p,r-p)
    original = cross(vertices.astype(float))
    if edges is not None:
        a,b = edges.T
    for _ in range(24 if edges is not None else 10):
        moved = (vertices+delta).astype("f")
        changed = cross(moved.astype(float))
        dot = (changed*original).sum(1)
        area2 = (original*original).sum(1)
        bad = dot < .30*area2
        if edges is not None:
            # Sculpting should not introduce steep new facets on smooth skin.
            bad |= dot < np.cos(np.deg2rad(65))*np.sqrt(area2*(changed*changed).sum(1))
        if not bad.any():
            if np.any(moved[locked]!=vertices[locked]):
                raise ValueError("Locked vertices moved")
            return moved
        if edges is None:
            delta[np.unique(selected[bad])] *= .5
        else:
            # Feather the backoff so it does not create a cliff one face away.
            weight = np.zeros(len(vertices))
            weight[selected[bad]] = .55
            for _ in range(4):
                spread = .72*weight
                np.maximum.at(weight,a,spread[b])
                np.maximum.at(weight,b,spread[a])
            delta *= 1-weight[:,None]
    raise ValueError("Displacement would fold triangles")


def fuse(data, output):
    import bpy
    with np.load(data,allow_pickle=False) as archive:
        vertices,faces = archive["vertices"],archive["faces"]
        values,weights = archive["values"],archive["weights"]
        locked,limit,taper = archive["locked"],float(archive["limit"]),archive["taper"]
    mesh = bpy.data.meshes.new("Temporary reference fusion")
    try:
        mesh.from_pydata(vertices.tolist(),[],faces.tolist())
        mesh.update()
        normals = np.empty_like(vertices)
        mesh.vertices.foreach_get("normal",normals.ravel())
        edges = np.empty((len(mesh.edges),2),dtype=np.int32)
        mesh.edges.foreach_get("vertices",edges.ravel())
        result = displace(vertices,faces,normals,edges,values,weights,locked,limit,taper)
        mesh.vertices.foreach_set("co",result.ravel())
        mesh.update()
        mesh.vertices.foreach_get("co",result.ravel())
        np.save(output,result,allow_pickle=False)
        return dict(blender=bpy.app.version_string,vertices=len(vertices))
    finally:
        bpy.data.meshes.remove(mesh)
