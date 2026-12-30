"""Local tests of signed camera offsets, visibility, locked vertices and bad inputs."""
import json
from pathlib import Path
import tempfile

import numpy as np
import trimesh

from blender_fusion import displace
from figurine_fusion import front_lock, observation, prepare


def main():
    pose = dict(azimuth=180,elevation=0,distance=1.85,focal_px=597.)
    points = np.array([[0,.35,0],[0,-.35,0],[0,.35,0]])
    normals = np.array([[0,1,0],[0,1,0],[0,-1,0]])
    depth = np.full((320,320),1.5)
    for sign in (-1,1):
        offset,w = observation(points,normals,pose,depth,depth-sign*.01,
                               np.ones_like(depth),90,.72)
        assert 0<sign*offset[0]<.72 and w[0]>.99 and not w[1:].any()
    mesh = trimesh.creation.icosphere(subdivisions=3,radius=20)
    vertices = mesh.vertices.astype("f")
    locked = front_lock(mesh,vertices/50,depth)
    assert locked[mesh.faces[mesh.face_normals[:,1]<=0]].all()
    values = np.full((4,len(vertices)),.45)
    taper = np.clip(vertices[:,1]/4,0,1)
    def apply(weights):
        return displace(vertices,mesh.faces,mesh.vertex_normals,mesh.edges_unique,
                        values,weights,locked,.72,taper)
    assert np.array_equal(vertices,apply(np.zeros_like(values)))
    changed = apply(np.ones_like(values))
    assert np.array_equal(changed[locked],vertices[locked])
    assert .1<np.linalg.norm(changed-vertices,axis=1).max()<=.45
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp)/"references.json"
        doc = dict(complete=False,level=[dict(azimuth=a,accepted=True) for a in (90,180,270)],
                   stl_sha256="mismatch")
        for complete,expected in [(False,"both sides"),(True,"different STL")]:
            doc["complete"] = complete
            manifest.write_text(json.dumps(doc))
            try:
                prepare(manifest,manifest,Path(tmp)/"out.npz")
            except ValueError as exc:
                assert expected in str(exc)
            else:
                raise AssertionError("Invalid references accepted")
    print('{"fusion_smoke":"PASS"}')


if __name__=="__main__":
    main()
