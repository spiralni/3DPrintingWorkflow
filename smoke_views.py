"""Offline tests for pose registration, conflicting colors and occlusion rejection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

import figurine_views as views
from diffusion_views import camera_grid, guided_steps, cache_path


def main():
    n = 96
    y,x = np.indices((n,n)) - (n-1)/2
    rad = np.hypot(x,y)/n
    mask = rad < .34
    anchor = np.where(mask,1.8-np.sqrt(np.maximum(0,.34**2-rad**2)),np.nan)
    image = np.full((n,n,3),127,np.uint8)
    image[mask] = [35,73,186]
    relative = np.nan_to_num(1/anchor)
    rgb,_,conf,_,stats = views.align(anchor,relative,image)
    assert stats["iou"]>.98 and stats["depth_correlation"]>.98
    pose = dict(azimuth=180,elevation=0,distance=1.8,focal_px=140)
    sample = [(pose,anchor,rgb,conf)]
    # At the optical axis the front hit is visible; its reflection behind the object is not.
    _,w = views.visible_samples(np.array([[0,.34,0],[0,-.34,0]]),*sample[0])
    assert w[0]>.9 and w[1]==0
    ortho = anchor-1.3
    consistent = sample+sample
    conflict = sample+[(pose,anchor,255-rgb,conf)]
    pixels,ok = views.level_reference(ortho,180,consistent)
    _,bad = views.level_reference(ortho,180,conflict)
    assert ok["agreement"]==1 and bad["agreement"]==0
    assert not pixels[~mask,3].any()
    pattern = np.dstack([x%13,y%17,x%11]).astype("f")*12
    assert views.detail_correlation(pattern,pattern+25,conf)>.98
    assert views.detail_correlation(pattern,255-pattern,conf)<0
    assert guided_steps(28)==6
    with TemporaryDirectory() as tmp,patch.object(views,"RUNTIME",Path(tmp)):
        files = []
        for i in (1,2):
            meta = PngImagePlugin.PngInfo()
            meta.add_text("Time",str(i))
            path = Path(tmp)/f"front{i}.png"
            Image.fromarray(image).save(path,pnginfo=meta)
            files.append(views.stable_input(path))
        assert files[0]==files[1]
        for az,el in views.POSES:
            Image.new("RGBA",(320,320),(az%255,0,0,255)).save(Path(tmp)/f"guide-{az}-{el}.png")
        grid = camera_grid(tmp)
        assert grid.shape==(6,320,320,3)
        key = cache_path(files[0],42,28,grid)
        assert key != cache_path(files[0],42,28)
        grid[0,1,2,0] ^= 1
        assert key != cache_path(files[0],42,28,grid)
    print(json.dumps(dict(views_smoke="PASS")))


if __name__=="__main__":
    main()
