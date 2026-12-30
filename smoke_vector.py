"""Offline checks for contour topology, guide replay and a real STL boolean."""
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import json

import numpy as np
from PIL import Image
import trimesh

from vector_details import carve, svg, vectorize


def check():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        art, blank, output = root/"art.png", root/"blank.stl", root/"cut.stl"
        strokes = np.zeros((64,64), dtype=bool)
        strokes[12:42,12:33] = True
        strokes[18:36,18:27] = False
        strokes[18:36,42:48] = True
        image = np.full((64,64,3), 255, dtype=np.uint8)
        image[2:-2,2:-2] = 180
        image[strokes] = 0
        Image.fromarray(image).save(art)
        guide = dict(canvas=[64,64], restored=[dict(name="other")])
        vector = vectorize(art, guide, strokes)
        assert vector["restored"] == guide["restored"]
        old = dict(restored=[dict(name="lettering", runs=vector["vector_clearance"])])
        paths = json.loads(json.dumps(vector))["vector_paths"]
        assert len(paths) == 3 and vectorize(art, old)["vector_paths"] == paths
        svg(paths, root/"test.svg")
        assert ElementTree.parse(root/"test.svg").getroot()[0].attrib["d"].count("Z") == 3
        trimesh.creation.box([60,10,60]).export(blank)
        result = carve(art, paths, blank, output, 1)
        assert result["max_sample_error_mm"] < .001
        mesh = trimesh.load_mesh(output)
        assert abs(36000-mesh.volume-strokes.sum()) < 4
        assert mesh.is_volume and mesh.body_count == 1
        try:
            carve(art, paths, blank, root/"too-deep.stl", 10)
        except ValueError as exc:
            assert "Insufficient solid" in str(exc)
        else:
            raise AssertionError("Through cut was accepted")
    print('{"vector_smoke":"PASS"}')


if __name__ == "__main__":
    check()
