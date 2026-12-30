"""Check the face detector and templates without Blender or model downloads."""
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from facial_details import catchlight, detect, templates
from illustration import read_art


def smoke():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"portrait.png"
        art = Image.new("RGBA",(220,320))
        pen = ImageDraw.Draw(art)
        pen.rectangle((10,10,210,310),fill="tan")
        for u in (85,135):
            pen.ellipse((u-14,70,u+14,112),fill="white")
            pen.ellipse((u-10,76,u+10,106),fill="blue")
            pen.ellipse((u-7,81,u+7,101),fill="black")
            pen.ellipse((u-2,84,u+2,88),fill="white")
        art.save(path)
        rgb,mask = read_art(path)
        eyes,hair = detect(rgb,mask)
        assert len(eyes)==2 and hair is None
        assert catchlight(rgb,eyes[0][2],85,86)>0
        pen.ellipse((62,116,158,150),fill="black")
        art.save(path)
        mesh = trimesh.creation.box(extents=[100,60,150])
        data = templates(path,mesh)
        assert data["span"]==25 and "coords2" in data
        for k in range(3):
            x,z,t,profile = data[f"coords{k}"].T
            form = trimesh.Trimesh(np.column_stack((x,t-profile,z)),data[f"faces{k}"],process=False)
            assert form.is_watertight and form.euler_number==2 and np.isfinite(profile).all()
        pen.rectangle((120,65,155,115),fill="tan")
        art.save(path)
        try:
            detect(*read_art(path))
        except ValueError as exc:
            assert "eye pair" in str(exc)
        else:
            raise AssertionError("Unpaired eye accepted")
    print('{"face_smoke":"PASS"}')


if __name__=="__main__":
    smoke()
