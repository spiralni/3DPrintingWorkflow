"""Fit rounded facial features to a Blender BVH without changing the active scene."""
import numpy as np


def build(data,output):
    import bpy
    import bmesh
    from mathutils.bvhtree import BVHTree
    with np.load(data,allow_pickle=False) as inputs:
        v,faces = inputs["vertices"],inputs["faces"]
        span,mid = float(inputs["span"]),float(inputs["mid"])
        tree = BVHTree.FromPolygons(v.tolist(),faces.tolist(),all_triangles=True)
        start,end = float(v[:,1].min()-span),float(v[:,1].max()+span)
        hair = "coords2" in inputs
        forms = {}
        for k in range(2+int(hair)):
            x,z,t,profile = inputs[f"coords{k}"].T
            triangles = inputs[f"faces{k}"]
            # Measure each axis once for the front and back of the template.
            uv,index = np.unique(np.column_stack([x,z]),axis=0,return_inverse=True)
            def hits(y,sign):
                values = []
                for u,w in uv:
                    point = tree.ray_cast((u,y,w),(0,sign,0))[0]
                    if point is None:
                        raise ValueError("Facial feature extends beyond the front silhouette")
                    values.append(point.y)
                return np.array(values)[index.ravel()]
            front,back = hits(start,1),hits(end,-1)
            # Fit the face curvature from the outer cheek, excluding the nose.
            radius = abs(x-mid)/span
            curve = span*(.47 if k==2 else .34)*radius**2
            outer = radius>np.quantile(radius,.5)
            anchor = np.median((front-curve)[outer])
            surface = anchor+curve-span*(profile+(.15 if k==2 else .062))
            backing = np.minimum(np.maximum(front+.11*span,surface+.14*span),back-.08*span)
            if np.any(backing<=surface) or np.any(backing<=front):
                raise ValueError("Insufficient face thickness for attachment")
            coords = np.column_stack((x,surface*(1-t)+backing*t,z))
            mesh = bpy.data.meshes.new("Temporary face detail")
            bm = bmesh.new()
            try:
                mesh.from_pydata(coords.tolist(),[],triangles.tolist())
                bm.from_mesh(mesh)
                bmesh.ops.recalc_face_normals(bm,faces=bm.faces[:])
                if bm.calc_volume(signed=True)<0:
                    bmesh.ops.reverse_faces(bm,faces=bm.faces[:])
                bm.to_mesh(mesh)
                mesh.update()
                points = np.empty(coords.shape,dtype="f")
                loops = np.empty(triangles.shape,dtype="i")
                mesh.vertices.foreach_get("co",points.ravel())
                mesh.loops.foreach_get("vertex_index",loops.ravel())
                forms[f"vertices{k}"] = points.astype(float)
                forms[f"faces{k}"] = loops.astype(np.uint64)
            finally:
                bm.free()
                bpy.data.meshes.remove(mesh)
    np.savez(output,**forms)
    return dict(blender=bpy.app.version_string,eyes=2,moustache=hair,eye_spacing_mm=round(span,3))
