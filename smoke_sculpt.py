"""Local geometry checks for the sculpt masks, pose fields and fold guard."""
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from blender_fusion import safe_move
from blender_sculpt import polish, visibility
from figurine_sculpt import prepare, joints


def smoke():
    mesh = trimesh.creation.box(extents=[100,25,100])
    for _ in range(6):
        mesh = mesh.subdivide()
    with tempfile.TemporaryDirectory() as tmp:
        drawing,data = Path(tmp)/"front.png",Path(tmp)/"brushes.npz"
        art = Image.new("RGBA",(140,140))
        pen = ImageDraw.Draw(art)
        pen.rectangle((10,10,130,130),fill="blue")
        pen.ellipse((64,64,76,76),fill="yellow")
        art.save(drawing)
        locked,info = prepare(mesh,drawing,{},data)
        sharp = mesh.face_adjacency_angles>=np.deg2rad(35)
        assert info["creases"]==12*64 and locked[mesh.faces[mesh.face_adjacency[sharp]]].all()
        with np.load(data) as fields:
            assert fields["detail"].min()<0<fields["detail"].max()
            assert not fields["anatomy"].any()
        try:
            prepare(mesh,drawing,{"canvas":[1,2]},data)
        except ValueError as exc:
            assert "canvas" in str(exc)
        else:
            raise AssertionError("Mismatched pose accepted")
    xy = np.tile([0,10],(20,1))
    v = np.zeros((20,3))
    v[:,1] = np.linspace(-5,5,20)
    def brush(kind):
        pose = dict(joints={"root":[0,0],kind:[0,10]},
                    segments=[dict(start="root",end=kind,radii=[5,5])])
        field,names = joints(pose,xy,1,v)
        assert names==[kind]
        return field
    assert brush("a_knee")[0]>0>brush("a_knee")[-1]
    assert brush("b_elbow")[0]<0<brush("b_elbow")[-1]
    assert np.all(brush("a_wrist")<0) and np.all(brush("b_ankle")<0)
    v = np.array([[0,0,0],[1,0,0],[0,1,0]],dtype="f")
    edges = np.array([[0,1],[1,2],[2,0]])
    assert visibility(edges,np.array([0.,1.,1.]))[0]==0
    assert not polish(v,np.tile([0.,0.,1.],(3,1)),edges,np.ones(3)).any()
    delta = np.zeros_like(v)
    delta[2,1] = -2
    moved = safe_move(v,np.array([[0,1,2]]),delta,np.array([True,True,False]),edges)
    assert np.array_equal(moved[:2],v[:2]) and .30<=moved[2,1]<1
    print('{"sculpt_smoke":"PASS"}')


if __name__=="__main__":
    smoke()
