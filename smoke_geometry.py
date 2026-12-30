"""Phase 10: perspective normals, occlusion boundaries and independent fit terms."""
from types import SimpleNamespace
import numpy as np
from geometry_optimization import normal_map,solve,unit
from figurine_views import camera


def smoke():
    view = dict(azimuth=150,elevation=20,distance=1.85,focal_px=190.)
    u,v,n = camera(view)
    y,x = np.indices((81,81))-40
    normal = unit(n+.22*u-.14*v)
    ray = (x[...,None]*u-y[...,None]*v)/190.-n
    z = -1.85/(ray@normal)
    z[:,:10] = np.nan
    confidence = np.ones_like(z)
    confidence[:,70:] = 0.
    normals = normal_map(z,confidence,view)
    assert np.allclose(normals[40,40],normal,atol=.0002)
    assert not normals[:,:12].any() and not normals[:,70:].any()
    vertices = np.arange(-8,9)[:,None]*u*.25
    mesh = SimpleNamespace(vertices=vertices,vertex_normals=np.tile(n,(17,1)),
                           edges_unique=np.array([(k,k+1) for k in range(16)]))
    lock = np.zeros(17,bool)
    lock[0] = True
    def trial(target,depth):
        values,_ = solve(mesh,[(np.tile(target,(17,1)),np.ones(17),n,np.full(17,depth))],lock,.75)
        assert values[0]==0 and abs(values).max()<=.75
        return values
    assert np.allclose(trial(n,0),0,atol=1.e-12)
    assert trial(n,1)[8]>.1 and trial(n,-1)[8]<-.1
    # With the left endpoint locked, the free end should bend in the
    # direction prescribed by the normal even with zero depth residual.
    assert trial(normal,0)[-1]<-.05 and trial(unit(n-.22*u),0)[-1]>.05
    print('{"geometry_smoke":"PASS"}')


if __name__=="__main__":
    smoke()
