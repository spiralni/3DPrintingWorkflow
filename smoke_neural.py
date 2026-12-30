"""Phase 9 registration and cache checks without weights, network or Blender."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image

from blender_fusion import displace
import neural_figurine as neural
from reconstruction import surface
import workflow


def smoke():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        x,y,z = np.ogrid[-1:1:64j,-1:1:64j,-1:1:64j]
        field = (.74-np.sqrt(x*x+y*y+z*z)).astype("f")
        image = root/"test.png"
        Image.fromarray(np.where((field>0).any(1),0,255).astype("uint8")).save(image)
        direct = root/"direct.stl"
        neural.direct(field,60,None,"saturn",direct)
        assert workflow.inspect_stl(direct,"saturn")["shells"]==1
        mesh = surface(field,60)
        # Add a broad synthetic bump to the back.
        p = mesh.vertices.copy()
        p[:,1] += 1.6*np.exp(-np.sum((p-[42,56,33])**2,axis=1)/190)
        mesh.vertices = p.astype("f")
        path = root/"match.npz"
        locked,limit,error,stats = neural.register(mesh,field,image,path)
        with np.load(path) as data:
            result = displace(data["vertices"],data["faces"],mesh.vertex_normals,
                              mesh.edges_unique,data["values"],data["weights"],locked,
                              limit,data["taper"])
        assert stats["matched"]>0 and error(result)<error(mesh.vertices)
        assert np.array_equal(mesh.vertices[locked],result[locked])
        assert np.linalg.norm(result-mesh.vertices,axis=1).max()<=limit+.0001
        (root/"model.ckpt").touch()
        with patch.object(neural,"RUNTIME",root), patch.object(neural,"predict",
                return_value=(field+np.float32(np.log(25)),None)) as predict:
            cache,first = neural.infer(image,64)
            repeat,second = neural.infer(image,64)
            assert cache==repeat and not first["cached"] and second["cached"]
            predict.assert_called_once()
        try:
            neural.register(mesh,field[:,:,:20],image,path)
        except ValueError as exc:
            assert "disagrees" in str(exc)
        else:
            raise AssertionError("Mismatched field was accepted")
    print('{"neural_smoke":"PASS"}')


if __name__=="__main__":
    smoke()
