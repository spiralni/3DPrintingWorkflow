"""Offline Phase 8 checks for the raised-foot case, IK, pose replay and solid union."""
import json
from pathlib import Path
import tempfile

import numpy as np

from illustration import reconstruct
from pose_geometry import anchors, hinge, prepare, primitives


def smoke():
    root = Path(__file__).parent/"models"
    doc = json.loads((root/"mariotest.parts.json").read_text())
    saved = json.dumps(doc)
    guide = prepare(doc)
    pose = guide["pose"]
    assert json.dumps(doc)==saved
    assert len(list(primitives(pose)))==28
    # Old near/far guides have no hand/foot labels. The kicked foot is
    # higher in the drawing than the other near limb.
    items = [dict(name=n,solids=[[x,y,z,18,16,14]]) for n,x,y,z in (
        ("0-head",160,140,10),("1-body",160,245,-6),
        ("3-near",244,241,18),("5-near",83,238,15),
        ("4-far",213,296,-14),("7-far",80,84,-16))]
    _,_,_,limbs = anchors(items)
    assert limbs["hand",True][0]==244 and limbs["foot",True][0]==83
    # Projected outline samples may have zero depth despite explicit labels.
    items[4]["solids"][0][2] = 0.
    items[5]["solids"][0][2] = -0.
    assert anchors(items)[3]["foot",True][0]==83
    webp = root/"Mario-Bros.webp"
    if webp.exists():
        generated = dict(parts=[dict(name="core",solids=[[793,420,0,400,400,310]])]+items)
        upright = prepare(generated,webp)["pose"]
        assert upright["stance"]=="frontal"
        for part in ("hand","foot"):
            l,r = (upright["joints"][side+"_"+part] for side in ("far","near"))
            assert l[0]<r[0] and l[2]==r[2]
    for side in ("near","far"):
        for chain in (("shoulder","elbow","wrist"),("hip","knee","ankle")):
            a,b,c = [np.asarray(pose["joints"][side+"_"+k]) for k in chain]
            assert np.isclose(np.linalg.norm(b-a),np.linalg.norm(c-b))
            assert np.linalg.norm(np.cross(b-a,c-b))>0
    assert np.isfinite(hinge(np.zeros(3),np.ones(3),2,np.ones(3))).all()
    for bad in (guide,dict(parts=items[:-1])):
        try:
            prepare(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported input accepted")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"pose.json"
        path.write_text(json.dumps(guide,allow_nan=False))
        mesh,_ = reconstruct(root/"mariotest.png",60,128,parts=path)
        assert mesh.is_volume and mesh.body_count==1 and np.isclose(mesh.extents[0],60)
    print('{"pose_smoke":"PASS"}')


if __name__=="__main__":
    smoke()
