"""Offline vector, segmentation, part geometry and candidate-selection checks."""
import json
from pathlib import Path
import numpy as np

from illustration import part_profile, read_art
from local_vision import (check_runtime, decision, features, interior_profiles,
                          profiled, segment, spline_paths)


def main():
    check_runtime()
    source = Path("models/mariotest.png")
    rgb,subject = read_art(source)
    y,x = np.nonzero(subject)
    h,w = subject.shape
    guide = dict(canvas=[w,h],parts=[dict(name="center",solids=[
        [float(x.mean()),float(y.mean()),0,.28*w,.27*h,50]])])
    masks = segment(source,guide)
    assert masks["center"].shape == (h,w) and not (masks["center"] & ~subject).any()
    part = profiled(guide,masks,masks)["parts"][0]
    d = part_profile(part,[w,h],np.arange(w)[None,:],np.arange(h)[:,None],1)
    assert d.max()>0 and d.min()<0 and "profile_runs" not in guide["parts"][0]
    tokens,_ = features(rgb,subject)
    assert tokens.shape == (577,384) and np.allclose(np.linalg.norm(tokens,axis=1),1)
    strokes = np.zeros((80,100),bool)
    strokes[10:68,10:55] = True
    strokes[25:55,25:39] = False
    strokes[10:28,72:85] = True
    paths,xml = spline_paths(strokes)
    assert len(paths)==3 and "<svg" in xml
    inside = np.zeros_like(subject)
    inside[h//2,w//2] = True
    parts = dict(edge=subject,inner=inside)
    assert interior_profiles(subject,parts,parts)==["inner"]
    base = dict(score=.7,front_iou=.98,edges=.85,parts={"a":.6},ssim=.4)
    assert decision(base,base,base)=="plateau"
    assert decision(base,base,dict(base,score=.71))=="accepted"
    assert decision(base,base,dict(base,score=.71,ssim=.38))=="region_regression"
    assert decision(base,base,dict(base,score=.71,front_iou=.97))=="outline_or_edges"
    print(json.dumps(dict(vision_smoke="PASS")))


if __name__=="__main__":
    main()
