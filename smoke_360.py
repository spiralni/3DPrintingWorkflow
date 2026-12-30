"""Exercise Phase 7 selection without loading models or starting Blender."""
import numpy as np
from refine_360 import ANGLES, SECTORS, Surface, decision


def smoke():
    def sectors(error):
        return {name:dict(dino=.8, depth_mae_mm=error) for name in SECTORS}
    base = dict(angles=dict.fromkeys(ANGLES, .8), dino=.8,
                depth_mae_mm=1.7, score=.72, sectors=sectors(1.7))
    better = dict(base, depth_mae_mm=1.6, score=.73, sectors=sectors(1.6))
    assert decision(base, base, better) == "accepted"
    assert decision(base, better, dict(better, depth_mae_mm=1.59, score=.7304)) == "plateau"
    assert decision(base, better, dict(better, score=.74, depth_mae_mm=1.61)) == "quality_guard"
    assert decision(base, base, dict(better, dino=.7999)) == "quality_guard"
    for name in SECTORS:
        for regression in (dict(dino=.799),dict(depth_mae_mm=1.71)):
            trial = dict(better, sectors=sectors(1.6))
            trial["sectors"][name].update(regression)
            assert decision(base, base, trial) == "sector_regression"
    angles = {**base["angles"], 150: .78}
    assert decision(base, base, dict(better, angles=angles)) == "view_regression"
    surface = Surface.__new__(Surface)
    surface.origin = np.zeros((3,3))
    surface.weights = np.array([[1.,1.,0.]])
    surface.angles = [90]
    surface.uv = {90:np.array([[84.,84.,84.],[84.,252.,84.]])}
    coords = np.indices((336,336))
    patch = np.full((24,24),.2)
    trial = patch.copy()
    trial[:,:12] -= .1
    trial[:,12:] += .1
    gain = surface.feedback({90:(patch,coords)},{90:(trial,coords)},{90:0})
    assert np.allclose(gain,[.02,-.02,0])
    gain = surface.feedback({90:(patch,coords)},{90:(trial,coords)},{90:.01})
    assert np.allclose(gain,[-.02,-.06,0])
    print('{"refine_360_smoke":"PASS"}')


if __name__ == "__main__":
    smoke()
