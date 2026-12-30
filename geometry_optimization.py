"""Phase 10. Fit depth and local tangent planes using the Phase 5 camera rig."""
import json
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix

from figurine_views import camera,bilinear


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-9)


def normal_map(depth,confidence,view):
    """Unproject axial depths, then differentiate in world units, excluding occlusions."""
    valid = np.isfinite(depth)&(confidence>.02)
    w = np.where(valid,confidence,0.)
    z = ndi.gaussian_filter(np.where(valid,depth,0.)*w,1.3)/ndi.gaussian_filter(w,1.3).clip(1.e-6)
    f = float(view["focal_px"])
    u,v,n = camera(view)
    y,x = np.indices(z.shape,dtype="f")
    x -= (z.shape[1]-1)/2
    y -= (z.shape[0]-1)/2
    ray = x[...,None]*u/f-y[...,None]*v/f-n
    points = z[...,None]*ray
    dy,dx = np.gradient(points,axis=(0,1))
    normal = unit(np.cross(dx,-dy))
    jump = ndi.maximum_filter(z,3)-ndi.minimum_filter(z,3)
    good = ndi.binary_erosion(valid,iterations=3)&(jump<.035)&((normal*ray).sum(2)<-.15)
    return np.where(good[...,None],normal,0.).astype("f")


def solve(mesh,observations,locked,limit):
    """Bounded Jacobi iterations on scalar displacement along the original normals."""
    p,n = mesh.vertices,mesh.vertex_normals
    i,j = mesh.edges_unique.T
    active = ~(locked[i]&locked[j])
    i,j = i[active],j[active]
    edge = p[j]-p[i]
    length = np.linalg.norm(edge,axis=1).clip(.01*limit)
    # Small smoothness term on adjacent offsets, not on the original mesh.
    stiffness = np.full(len(i),.16)
    tilt = np.zeros(len(i))
    diagonal = np.full(len(p),.035)
    rhs = np.zeros(len(p))
    for obs in observations:
        target,w,axis,depth = obs
        facing = n@axis
        # Saturate large residuals from inconsistent or ambiguous generated views.
        diagonal += w*facing**2
        rhs += w*facing*limit*np.tanh(depth/(2*limit))
        # A corrected edge must be tangent to the observed surface:
        # target . (edge + normal_j * d_j - normal_i * d_i) = 0.
        t = unit(target[i]+target[j])
        alignment = ((n[i]+n[j])*t).sum(1)*.5
        weight = np.minimum(w[i],w[j])*np.clip((alignment-.45)/.45,0,1)
        slope = -(t*edge).sum(1)/alignment.clip(.45)
        scale = 3.*weight*(limit/length).clip(.25,3)
        stiffness += scale
        tilt += scale*np.clip(slope,-.5*length,.5*length)
    adj = csr_matrix((stiffness,(i,j)),shape=(len(p),len(p)))
    adj = adj+adj.T
    diagonal += np.asarray(adj.sum(axis=1)).ravel()
    rhs += np.bincount(j,tilt,len(p))-np.bincount(i,tilt,len(p))
    offset = np.zeros(len(p))
    for step in range(80):
        proposed = ((rhs+adj@offset)/diagonal).clip(-limit,limit)
        proposed[locked] = 0
        delta = .8*(proposed-offset)
        offset += delta
        if np.max(abs(delta))<limit*1.e-4:
            break
    return offset,step+1


def observations(mesh,manifest,angles,weights):
    folder = manifest.parent
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    rig = json.loads((folder/doc["rig"]).read_text(encoding="utf-8"))
    size = float(rig["size"])
    xyz = (mesh.vertices-rig["center"])/size
    result = []
    for az,w in zip(angles,weights,strict=True):
        item = next(a for a in doc["native"] if a["azimuth"]==az and a["accepted"])
        view = next(a for a in rig["novel"] if (a["azimuth"],a["elevation"])==(az,item["elevation"]))
        u,v,n = camera(view)
        uv = 159.5+view["focal_px"]*np.array([-xyz@v,xyz@u])/(view["distance"]-xyz@n)
        anchor = np.load(folder/item["camera"],allow_pickle=False)
        with np.load(folder/item["registered"],allow_pickle=False) as maps:
            depth,conf = maps["depth"],maps["confidence"]
        valid = np.isfinite(depth)&np.isfinite(anchor)
        conf = np.where(valid,conf,0.)
        signal = ndi.gaussian_filter(np.where(valid,anchor-depth,0.)*conf,1.3)
        signal /= ndi.gaussian_filter(conf,1.3).clip(.0001)
        normals = bilinear(normal_map(depth,conf,view),uv)
        reliable = np.linalg.norm(normals,axis=1)>.8
        weight = np.where(reliable,w,0.)
        if np.count_nonzero(weight>.01)<10:
            raise ValueError(f"Insufficient visible normal samples at {az} degrees")
        result.append((unit(normals),weight,n,bilinear(signal,uv)*size))
    return result


def measure(mesh,origin,angles,views):
    """Use the same registered vertices and confidence in every comparison."""
    per_view = {}
    delta = mesh.vertices-origin
    for az,(target,w,axis,depth) in zip(angles,views,strict=True):
        cosine = (target*mesh.vertex_normals).sum(1).clip(-1,1)
        angle = np.average(np.degrees(np.arccos(cosine)),weights=w)
        error = np.average(abs(depth-delta@axis),weights=w)
        per_view[az] = dict(depth_mm=round(float(error),6),normal_deg=round(float(angle),6))
    return dict(views=per_view,**{k:round(float(np.mean([v[k] for v in per_view.values()])),6)
                                  for k in ("depth_mm","normal_deg")})


def optimize(mesh,manifest,data,locked,limit,angles):
    # Phase 6 already verified the manifest, source hash, visibility and confidence.
    with np.load(data,allow_pickle=False) as inputs:
        params = dict(inputs)
    views = observations(mesh,manifest,angles,params["weights"])
    values,iterations = solve(mesh,views,locked,limit)
    # Keep the extrema fixed so comparison renders use identical camera frames.
    lo,hi = mesh.bounds
    margin = np.minimum(mesh.vertices-lo,hi-mesh.vertices).min(1)
    params["taper"] *= np.clip(margin/(2*limit),0,1)
    params.update(values=values[None,:],weights=np.ones((1,len(values)),dtype="f"))
    np.savez(data,**params)
    stats = dict(iterations=iterations,device="CPU",before=measure(mesh,mesh.vertices,angles,views))
    return stats,views


def select(mesh,result,angles,views,stats):
    """Backtrack if either fit regresses. Never publish a worse candidate."""
    import trimesh
    before = stats["before"]
    for scale in (1.,.5,.25,.125):
        points = (mesh.vertices+scale*(result-mesh.vertices)).astype("f")
        trial = trimesh.Trimesh(points,mesh.faces,process=False)
        after = measure(trial,mesh.vertices,angles,views)
        if after["depth_mm"]<before["depth_mm"] and after["normal_deg"]<before["normal_deg"]:
            stats.update(after=after,scale=scale)
            return points
    raise ValueError("No joint improvement in depth and normal fit. Keep the base STL")
