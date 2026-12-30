"""Regression checks for disconnected starts, internal holes and tapered contacts."""
from resin_supports import islands, mf, post


ring = (mf.CrossSection.square((8, 8)) -
        mf.CrossSection.square((4, 4)).translate((2, 2))).extrude(5)
floating = mf.Manifold.cube((1, 1, 1)).translate((3.5, 3.5, 3))
solid = ring + floating
issues = islands(solid, .05)
assert len(issues) == 1 and issues[0]["layer"] == 61
assert abs(issues[0]["area_mm2"] - 1) < 1e-6
column = post([[4,4,0,.8], [4,4,1,.4], [4,4,3.16,.16]])
assert not islands(solid + column, .05)
assert len(islands(solid + column.translate((1.2,0,0)), .05)) == 1
print('{"resin_smoke":"PASS"}')
