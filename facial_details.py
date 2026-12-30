"""Phase 12. Extract paired eyes and optional facial hair from a frontal illustration."""
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from illustration import read_art
import workflow


def regions(mask):
    labels,_ = ndi.label(mask)
    boxes = {}
    for i,(rows,cols) in enumerate(ndi.find_objects(labels),1):
        w,h = cols.stop-cols.start,rows.stop-rows.start
        if min(w,h)>=3:
            boxes[i] = np.array([(cols.start+cols.stop-1)/2,(rows.start+rows.stop-1)/2,w,h])
    return labels,boxes


def detect(rgb,mask):
    """Require two distinct, similarly sized sclerae containing dark pupils."""
    dark = mask & (rgb.max(2)<80)
    white = (rgb.min(2)>155) & (np.ptp(rgb,axis=2)<60)
    cool = rgb[:,:,2].astype(float)-rgb[:,:,0]>40
    ink,components = regions(dark)
    whites,eyes = regions(mask & (dark|white|cool))
    irises,rings = regions(mask & (dark|cool))
    y,x = np.nonzero(mask)
    width,height = np.ptp(x),np.ptp(y)
    candidates = []
    for key,pupil in components.items():
        u,v,w,h = pupil
        if not (.012*width<w<.18*width and .4<h/w<3 and v<y.min()+.58*height):
            continue
        # The pupil centre may be a bright catchlight. Sample an actual ink pixel.
        j,i = np.rint([v,u]).astype(int)
        if ink[j,i]!=key:
            y0,x0 = max(0,j-int(h)),max(0,i-int(w))
            yy,xx = np.nonzero(ink[y0:j+int(h)+1,x0:i+int(w)+1]==key)
            if not len(xx):
                continue
            j,i = y0+yy[0],x0+xx[0]
        eye,iris = eyes[whites[j,i]],rings[irises[j,i]]
        if np.all(eye[2:]>pupil[2:]*1.2) and np.all(eye[2:]<pupil[2:]*4):
            candidates.append((eye,iris,pupil))
    pairs = []
    for left in candidates:
        a = left[0]
        for right in candidates:
            b = right[0]
            d = b[0]-a[0]
            if (1.05*a[2]<d<4*a[2] and abs(a[1]-b[1])<.25*a[3]
                    and np.all(abs(a[2:]/b[2:]-1)<.28)):
                pairs.append((left,right))
    if len(pairs)!=1:
        raise ValueError("Need one clear frontal eye pair with light surrounds and dark pupils")
    left,right = pairs[0]
    middle = (left[0][:2]+right[0][:2])/2
    span = right[0][0]-left[0][0]
    hair = [k for k,(u,v,w,h) in components.items() if abs(u-middle[0])<.25*span and
            .4*span<v-middle[1]<1.5*span and 1.26*span<w<2.8*span and .22<h/w<.65]
    return (left,right),ink==hair[0] if len(hair)==1 else None


def catchlight(rgb,pupil,u,v):
    """Raise a glint only if the reference has a bright spot inside this pupil."""
    cx,cy,w,h = pupil
    x0,y0 = max(0,int(cx-w/2)),max(0,int(cy-h/2))
    patch = rgb[y0:int(cy+h/2)+1,x0:int(cx+w/2)+1]
    y,x = np.nonzero(patch.min(2)>190)
    x,y = x+x0,y+y0
    keep = np.hypot((x-cx)/w,(y-cy)/h)<.42
    if keep.sum()<max(3,.01*w*h):
        return 0.
    r = np.clip(np.sqrt(keep.sum()/np.pi),w*.1,w*.21)
    d = np.hypot(u-x[keep].mean(),v-y[keep].mean())/r
    return .054*np.exp(-d*d)


def patch(field,x,y,step):
    """Closed two-sided template. Blender sets the curvature and attachment depth."""
    slab = np.pad(np.repeat(np.clip(field/step,-1,1)[None],2,axis=0),
                  ((1,1),(0,0),(0,0)),constant_values=-1)
    points,faces,_,_ = marching_cubes(slab,0,allow_degenerate=False)
    t,j,i = points.T
    return x+i*step,y+j*step,np.clip(t-1,0,1),faces


def templates(source,mesh):
    rgb,mask = read_art(source)
    eyes,hair = detect(rgb,mask)
    y,x = np.nonzero(mask)
    scale = mesh.extents[[0,2]]/[np.ptp(x),np.ptp(y)]
    if abs(scale[1]/scale[0]-1)>.12:
        raise ValueError("Use the matching upright STL and uncropped front reference")
    left,right = [e[0] for e in eyes]
    span = right[0]-left[0]
    step = span/112
    data = dict(vertices=mesh.vertices.astype("f"),faces=mesh.faces.astype("i"),
                span=span*scale[0],mid=mesh.bounds[0,0]+((left[0]+right[0])/2-x.min())*scale[0])
    def add(index,u,v,t,faces,profile):
        coords = np.column_stack((mesh.bounds[0,0]+(u-x.min())*scale[0],
                                  mesh.bounds[1,2]-(v-y.min())*scale[1],t,profile))
        data[f"coords{index}"],data[f"faces{index}"] = coords,faces
    for k,(eye,iris,pupil) in enumerate(eyes):
        cx,cy,w,h = eye
        def radius(u,v,box):
            return 2*np.hypot((u-box[0])/box[2],(v-box[1])/box[3])
        start = eye[:2]-.56*eye[2:]
        j,i = np.mgrid[start[1]:cy+.56*h:step,start[0]:cx+.56*w:step]
        u,v,t,f = patch((1-radius(i,j,eye))*w/2,*start,step)
        r = radius(u,v,eye)
        ri,rp = radius(u,v,iris),radius(u,v,pupil)
        # Round the whites, incise the iris rim and recess the pupil.
        shape = .18*np.sqrt(np.maximum(0,1-r*r))
        detail = -.043*np.exp(-((ri-1)/.13)**2)-.059*np.clip((1.06-rp)/.25,0,1)
        detail += catchlight(rgb,pupil,u,v)
        if np.all(iris[2:]>1.1*pupil[2:]):
            detail += .021*np.exp(-((ri-.80)/.14)**2)
        add(k,u,v,t,f,shape+detail*np.clip((1-r)*8,0,1))
    if hair is not None:
        rows,cols = np.nonzero(hair)
        u0,v0 = cols.min()-9*step,rows.min()-9*step
        j,i = np.mgrid[v0:rows.max()+9*step:step,u0:cols.max()+9*step:step]
        region = ndi.map_coordinates(hair,[j,i],order=0)
        region = ndi.binary_fill_holes(ndi.gaussian_filter(region.astype(float),1.8)>.39)
        field = ndi.gaussian_filter(ndi.distance_transform_edt(region)-ndi.distance_transform_edt(~region),1.4)
        u,v,t,f = patch(field*step,u0,v0,step)
        d = ndi.map_coordinates(field,[(v-v0)/step,(u-u0)/step],order=1)
        # Carry the centre lobes forward beneath a projecting cartoon nose.
        centre = np.exp(-((u-(left[0]+right[0])/2)/(.43*span))**2)
        roundness = np.sqrt(1-np.exp(-np.maximum(0,d)/9))
        add(2,u,v+.046*span*centre,t,f,(.20+.17*centre)*roundness+.16*centre)
    return data


async def refine(stl,source,out,printer,backend):
    from pipeline import blender,check_mesh,copy_new
    from resin_supports import load,mf,triangulate
    mesh,base = load(stl)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        data,output = Path(tmp)/"face.npz",Path(tmp)/"forms.npz"
        np.savez(data,**templates(source,mesh))
        stats = await blender(backend,"blender_face.py","build",data=str(data),output=str(output))
        result = base
        with np.load(output,allow_pickle=False) as forms:
            for k in range(2+int(stats["moustache"])):
                piece = mf.Manifold(mf.Mesh64(forms[f"vertices{k}"],forms[f"faces{k}"]))
                previous = result.volume()
                result = result+piece
                if result.status()!=mf.Error.NoError or result.volume()<=previous:
                    raise ValueError("Facial feature did not join the front surface")
        # Joining a rounded form across an old recessed stroke may seal a pocket.
        # Fill only enclosed voids. A detached positive form must fail validation.
        shells = triangulate(result).split(only_watertight=False,repair=False)
        outside = [s for s in shells if s.volume>0]
        if len(outside)!=1:
            raise ValueError("Detached facial forms. Check alignment with the drawing")
        stats["filled_pockets"] = len(shells)-1
        candidate = Path(tmp)/"face.stl"
        workflow.save_stls((candidate,outside[0]))
        final,solid = load(candidate)
        checked = workflow.inspect_stl(candidate,printer)
        check_mesh(checked)
        if solid.genus()!=base.genus() or not np.allclose(final.bounds,mesh.bounds,atol=.0001,rtol=0):
            raise ValueError(f"Face changed the shell topology ({base.genus()} to {solid.genus()}) or print envelope")
        copy_new(candidate,out)
    stats.update(source=str(stl),backend=backend,added_mm3=round(solid.volume()-base.volume(),3))
    return checked,stats
