"""Volumetric part reconstruction for outlined illustrations. Front camera looks along +Y."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

from reconstruction import distances, surface


def read_art(source):
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGBA")
        rgba = np.asarray(image)
    rgb = rgba[:, :, :3]
    if rgba[:, :, 3].min() < 128:
        mask = rgba[:, :, 3] >= 128
    else:
        border = np.vstack((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        bg = np.median(border, axis=0)
        mask = ndi.binary_fill_holes(np.max(abs(rgb - bg), axis=2) > 42)
    labels, count = ndi.label(mask)
    if not count or mask.all():
        raise ValueError("Use an isolated drawing with transparency or a plain border")
    sizes = np.bincount(labels.ravel())[1:]
    if sizes.max() < .95 * sizes.sum():
        raise ValueError("Disconnected subjects. Crop to a single connected figure")
    return rgb, labels == 1 + sizes.argmax()


def automatic(mask, colors, outline, detail):
    """Sweep inscribed balls along the medial axes, then round enclosed ink regions."""
    from skimage.morphology import skeletonize
    radii = ndi.gaussian_filter(outline, .75)
    half = np.zeros(mask.shape, dtype="f")
    for y, x in np.argwhere(skeletonize(mask)):
        r = max(1., radii[y, x])
        k = int(np.ceil(r))
        a, b = max(0, y-k), max(0, x-k)
        patch = half[a:y+k+1, b:x+k+1]
        v, u = np.ogrid[a-y:a-y+patch.shape[0], b-x:b-x+patch.shape[1]]
        np.maximum(patch, r*r-u*u-v*v, out=patch)
    # Keep the original contour at narrow joins and smooth the overlapping balls.
    half = np.sqrt(np.maximum(half, np.maximum(outline, 0)*3))
    half = ndi.gaussian_filter(half, max(.9, max(mask.shape)/95))
    half *= np.sqrt(np.clip(outline / 2, 0, 1))
    ink = mask & (colors.max(2) < 85)
    labels, _ = ndi.label(mask & ~ink)
    scale = max(mask.shape)/320
    dome = np.zeros_like(half)
    regions = 0
    for index, box in enumerate(ndi.find_objects(labels), 1):
        part = labels[box] == index
        if part.sum() < max(6, 32*scale**2):
            continue
        regions += 1
        inset = np.maximum(distances(ndi.binary_fill_holes(part)), 0)
        radius = float(inset.max())
        lift = min(11*scale, .65*radius)
        raised = lift * np.sqrt(np.clip(inset*(2*radius-inset), 0, None))/radius
        dome[box] += raised * part
    # Recess ink away from the exterior. Internal lines affect only the visible surface.
    islands, count = ndi.label(ink)
    main = np.argmax(np.bincount(islands.ravel())[1:])+1 if count else 0
    isolated = ink & (islands != main)
    stroke = ndi.gaussian_filter(ink.astype("f")+.55*isolated, max(.65, .95*scale))
    front = half + ndi.gaussian_filter(dome, max(.65, scale*1.5))
    front -= 6*scale*detail*stroke*np.clip((outline-4*scale)/(5*scale), 0, 1)
    front = np.maximum(front, half*.7)
    limit = int(np.ceil(max(front.max(), half.max()))) + 4
    depth = np.arange(-limit, limit+1, dtype="f")
    field = np.minimum(front[:, :, None] - depth, depth + half[:, :, None])
    np.minimum(field, outline[:, :, None], out=field)
    return field, dict(regions=regions, guided=False)


def join(a, b, radius):
    """Smooth union of two positive-inside fields, in place."""
    if radius > 0:
        overlap = np.maximum(radius - np.abs(a-b), 0)
        np.maximum(a, b, out=a)
        a += overlap*overlap / (4*radius)
    else:
        np.maximum(a, b, out=a)


def ellipse(x, y, cx, cy, rx, ry, angle=0):
    if min(rx, ry) <= 0:
        raise ValueError("Part radii must be positive")
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    u, v = x-cx, y-cy
    return ((c*u+s*v)/rx)**2 + ((c*v-s*u)/ry)**2


def mark_distance(mark, x, y):
    if "ellipse" in mark:
        return ellipse(x, y, *mark["ellipse"])
    path = np.asarray(mark["path"], float)
    radius = float(mark["radius"])
    if radius <= 0 or len(path) < 2:
        raise ValueError("A stroke needs two points and a positive radius")
    distance = np.full((y.size, x.size), np.inf, dtype="f")
    for (a, b), (c, d) in zip(path, path[1:]):
        u, v = c-a, d-b
        t = np.clip(((x-a)*u + (y-b)*v) / max(u*u+v*v, 1e-6), 0, 1)
        np.minimum(distance, (x-a-t*u)**2 + (y-b-t*v)**2, out=distance)
    return distance / radius**2


def emboss(field, depth, marks, x, y, step, detail, ink=None):
    # A monotonic warp along each camera ray moves only the visible surface.
    hit = len(depth)-1 - (field[:, :, ::-1] > 0).argmax(2)
    front = depth[hit]
    offset = np.zeros_like(front)
    if ink is not None:
        offset -= ink
    for mark in marks:
        r2 = mark_distance(mark, x, y)
        offset += mark["height"] * np.sqrt(np.maximum(1-r2, 0))
    offset = ndi.gaussian_filter(offset, .65)*detail/.65
    rows, cols = np.nonzero(abs(offset) > .005)
    if len(rows):
        shift = offset[rows, cols, None]
        delta = depth - front[rows, cols, None] - shift
        w = np.exp(-.5*(delta/(abs(shift)+step*2))**2)
        field[rows, cols] = ndi.map_coordinates(
            field, np.broadcast_arrays(rows[:, None], cols[:, None],
                                      np.arange(len(depth)) - shift*w/step),
            order=1, mode="nearest")


def part_profile(part, canvas, x, y, step):
    """Smooth signed distance to a visible part boundary in original pixel units."""
    mask = np.zeros(canvas[::-1],bool)
    for row,start,stop in part["profile_runs"]:
        mask[row,start:stop] = True
    if not mask.any():
        raise ValueError("Empty part profile")
    d = ndi.map_coordinates(distances(mask), np.broadcast_arrays(y,x), order=1, cval=-max(canvas))
    return ndi.gaussian_filter(d, max(.85,max(canvas)/300/step))


def attach_rear(field, depth, solids, x, y, step, span):
    """Union independent rear volumes behind the midplane, within the original silhouette."""
    shapes = np.asarray([p["shape"] for p in solids],float)
    if (shapes.ndim != 2 or shapes.shape[1]!=7 or not np.isfinite(shapes).all()
            or np.any(shapes[:,2:6]<=0) or np.max(shapes[:,2]+shapes[:,5])>span):
        raise ValueError("Invalid rear volume")
    # Add whole slices only, preserving the original front sampling grid.
    pad = max(0,int(np.ceil((np.max(shapes[:,2]+shapes[:,5])+span*.06+depth[0])/step)))
    if len(depth)+pad > 768:
        raise ValueError("Excessive rear depth")
    if pad:
        field = np.pad(field,((0,0),(0,0),(pad,0)),constant_values=-1e5)
        depth = np.r_[depth[0]-step*np.arange(pad,0,-1,dtype="f"), depth]
    end = np.searchsorted(depth,-step)
    if not end:
        raise ValueError("Guide needs a core behind the midplane")
    margin = distances(field[:,:,end-1]>0)*step
    margin = ndi.gaussian_filter(margin,max(.75,span*.011/step))
    blend = span*.009
    for cx,cy,cz,rx,ry,rz,angle in shapes:
        width = max(rx,ry)+3*blend
        i = slice(*np.searchsorted(x.ravel(),(cx-width,cx+width)))
        j = slice(*np.searchsorted(y.ravel(),(cy-width,cy+width)))
        k = slice(np.searchsorted(depth,-cz-rz-3*blend),end)
        section = ellipse(x[:,i],y[j],cx,cy,rx,ry,angle)
        # Round the poles into the silhouette. A planar clip here leaves facets
        # on the cap and cuffs wherever a volume reaches the edge of the core.
        taper = np.maximum(0,1-margin[j,i]/(.42*(cz+rz)))
        section += 1.35*taper**2
        volume = (1-np.sqrt(section[:,:,None]+((depth[k]+cz)/rz)**2))*min(rx,ry,rz)
        join(field[j,i,k],volume,blend)
    return field,depth


def guided(doc, x, y, outline, step, detail, ink=None):
    """Blend independently placed, overlapping volumes, then fit the visible outline."""
    parts = doc["parts"]
    solids = [s for part in parts for s in part["solids"]]
    if not solids or not all(6 <= len(s) <= 7 and min(s[3:6]) > 0 and
                             np.isfinite(s).all() for s in solids):
        raise ValueError("Each solid needs x, row, depth, three positive radii and optional roll")
    low = min(s[2]-s[5] for s in solids)
    high = max(s[2]+s[5] for s in solids)
    if "pose" in doc:
        from pose_geometry import primitives
        for lo,hi,_ in primitives(doc["pose"]):
            if not np.isfinite([lo,hi]).all():
                raise ValueError("Nonfinite pose coordinates")
            low,high = min(low,lo[2]),max(high,hi[2])
    pad = max(doc["canvas"]) * .075 + step*3
    if (high-low+2*pad)/step > 768:
        raise ValueError("Excessive guide depth. Check the canvas units")
    depth = np.arange(low-pad, high+pad, step, dtype="f")
    field = np.full((*outline.shape, len(depth)), -1e5, dtype="f")
    for part in parts:
        # Evaluate bounded volumes only inside the part's local box.
        shapes = part["solids"]
        profile = None
        if part.get("profile_runs"):
            profile = part_profile(part,doc["canvas"],x,y,step)
            rows,cols = np.nonzero(profile > 0)
            if not len(rows) or len(shapes) != 1:
                raise ValueError("A segmented part needs one solid and a visible mask")
        bounds = []
        for axis, grid in enumerate((x.ravel(), y.ravel(), depth)):
            r = [s[5] if axis == 2 else max(s[3:5]) for s in shapes]
            lo = min(s[axis]-a for s, a in zip(shapes, r)) - pad
            hi = max(s[axis]+a for s, a in zip(shapes, r)) + pad
            if profile is not None and axis < 2:
                indices = cols if axis == 0 else rows
                lo = min(lo,grid[indices.min()]-pad)
                hi = max(hi,grid[indices.max()]+pad)
            bounds.append(slice(*np.searchsorted(grid, (lo, hi))))
        i, j, k = bounds
        patch = field[j, i, k]
        if not patch.size:
            raise ValueError(f"Part outside image: {part['name']}")
        local = np.full_like(patch, -1e5)
        for cx, cy, cz, rx, ry, rz, *angle in shapes:
            base = ellipse(x[:, i], y[j], cx, cy, rx, ry, *angle)
            if profile is not None:
                # Sweep shrinking mask sections to both poles about this part's own
                # depth center. Retain some ellipsoid support behind occluding parts.
                d = profile[j,i]
                radius = max(step, float(d.max()))
                section = np.maximum(0,1-d/radius)**2
                mix = float(part.get("profile_mix",.65))
                if not 0 <= mix <= 1:
                    raise ValueError("Part profile mix must be between 0 and 1")
                base = (1-mix)*base + mix*section
            value = (1 - np.sqrt(base[:, :, None] + ((depth[k]-cz)/rz)**2))*min(rx, ry, rz)
            join(local, value, part.get("blend", 3))
        join(patch, local, part.get("join", 1.5))

    if "pose" in doc:
        from pose_geometry import apply
        apply(field,x,y,depth,doc["pose"])
    # The guide's volumes must form one solid before the warp reshapes it.
    labels, count = ndi.label(ndi.gaussian_filter(field, .65) > 0)
    if count > 1:
        counts = np.bincount(labels.ravel())[1:]
        if counts.sum()-counts.max() > counts.sum()*.001:
            raise ValueError("Disconnected parts. Overlap adjacent volumes or increase resolution")

    # Conform the projected contour while keeping depth gaps and distinct surfaces.
    from skimage.registration import optical_flow_tvl1
    target = np.clip(outline / 6, -1, 1)
    projected = np.clip(distances(field.max(2) > 0) / 6, -1, 1)
    flow = optical_flow_tvl1(target, projected, attachment=12, num_warp=8)
    v, u = ndi.gaussian_filter(flow, (0, max(2, 6/step), max(2, 6/step)))
    row, col = np.indices(outline.shape, dtype="f")
    if "pose" in doc:
        # Correct residual contour errors in the image plane only. Every depth
        # interval on a ray moves together, so gaps survive behind the outline.
        distance = ndi.gaussian_filter(distances(field.max(2)>0),1.)
        dy,dx = np.gradient(distance)
        for _ in range(3):
            uv = (row+v,col+u)
            diff = outline-ndi.map_coordinates(distance,uv,order=1,mode="nearest")
            weight = np.exp(-.5*(outline/5)**2)*diff.clip(-3,3)
            v += ndi.gaussian_filter(weight*ndi.map_coordinates(dy,uv,order=1),1.6)
            u += ndi.gaussian_filter(weight*ndi.map_coordinates(dx,uv,order=1),1.6)
    for k in range(0, len(depth), 16):
        coords = np.broadcast_arrays((row+v)[:, :, None], (col+u)[:, :, None],
                                     np.arange(k, min(k+16, len(depth)), dtype="f"))
        field[:, :, k:k+16] = ndi.map_coordinates(field, coords, order=1, mode="nearest")
    if detail and (doc.get("marks") or ink is not None):
        emboss(field, depth, doc.get("marks", []), x, y, step, detail, ink)
    if doc.get("rear_solids"):
        field,depth = attach_rear(field,depth,doc["rear_solids"],x,y,step,max(doc["canvas"]))
    if detail and doc.get("back_marks"):
        emboss(field[:, :, ::-1], -depth[::-1], doc["back_marks"], x, y, step, detail)
    return field, dict(guided=True, parts=[p["name"] for p in parts],
                       marks=len(doc.get("marks", [])), back_marks=len(doc.get("back_marks", [])))


def reconstruct(source, width, samples, thickness=None, detail=None, parts=None, **_):
    detail = .65 if detail is None else detail
    if not (48 <= samples <= 384 and 0 < width <= 10000 and 0 <= detail <= 1
            and (thickness is None or 0 < thickness <= 10000)):
        raise ValueError("Check samples, width, thickness or detail")
    rgb, mask = read_art(source)
    ys, xs = np.nonzero(mask)
    step = max(np.ptp(xs)+1, np.ptp(ys)+1)/samples
    margin = max(4, samples//24) if parts else 4
    x = np.arange(-margin, np.ptp(xs)/step+margin+1, dtype="f")[None, :]*step + xs.min()
    y = np.arange(-margin, np.ptp(ys)/step+margin+1, dtype="f")[:, None]*step + ys.min()
    coords = np.broadcast_arrays(y, x)
    outline = ndi.map_coordinates(distances(mask), coords, order=1, cval=-step*4) / step
    outline = ndi.gaussian_filter(outline, .75)
    if parts:
        doc = json.loads(Path(parts).read_text(encoding="utf-8"))
        if doc["canvas"] != list(mask.shape[::-1]):
            raise ValueError("Part guide canvas does not match the source image")
        ink = None
        if doc.get("ink_depth"):
            black = ((rgb.max(2) < 85) & mask).astype("f")
            stroke = ndi.map_coordinates(black, coords, order=1)
            ink = ndi.gaussian_filter(stroke, .9)*doc["ink_depth"]*np.clip((outline-3)/5, 0, 1)
            if "visual_gain" in doc:
                gain = np.asarray(doc["visual_gain"],dtype="f")
                if gain.shape != (44,44) or not np.isfinite(gain).all():
                    raise ValueError("Invalid visual correction grid")
                unit = step*samples/40
                grid = np.broadcast_arrays((y-(ys.min()+ys.max())/2)/unit+21.5,
                                           (x-(xs.min()+xs.max())/2)/unit+21.5)
                correction = ndi.map_coordinates(gain, grid, order=1).clip(-.45,1.45)
                # Preserve local shading around features already restored in earlier passes.
                if doc.get("restored"):
                    protected = np.zeros(mask.shape, dtype=bool)
                    for feature in doc["restored"]:
                        for row,start,stop in feature["runs"]:
                            protected[row,start:stop] = True
                    distance = ndi.map_coordinates(ndi.distance_transform_edt(~protected), coords, order=1)
                    correction *= np.clip((distance/unit-1.5)/1.2,0,1)
                ink *= 1+correction
        if "regional_offsets" in doc:
            # Signed local offsets in source pixels on the normalized comparison grid.
            unit = step*samples/320
            if ink is None:
                ink = np.zeros_like(outline)
            for patch in doc["regional_offsets"]:
                values = np.asarray(patch["values"],dtype="f")
                if values.ndim != 2 or max(values.shape)>176 or not np.isfinite(values).all():
                    raise ValueError("Invalid regional correction")
                grid = np.broadcast_arrays((y-(ys.min()+ys.max())/2)/(unit*2)+87.5-patch["row"],
                                           (x-(xs.min()+xs.max())/2)/(unit*2)+87.5-patch["col"])
                ink += ndi.map_coordinates(values, grid, order=1).clip(-5,5)*unit
        if ink is not None and doc.get("vector_clearance"):
            # Remove the earlier image-based shading correction under the vector inlay.
            clear = np.zeros(mask.shape, dtype=bool)
            for row,start,stop in doc["vector_clearance"]:
                clear[row,start:stop] = True
            distance = ndi.map_coordinates(ndi.distance_transform_edt(~clear),coords,order=1)
            ink *= np.clip((distance/(step*samples/320)-1.5)/3,0,1)
        for feature in doc.get("restored", []):
            region = np.zeros(mask.shape, dtype=bool)
            for row, start, stop in feature["runs"]:
                region[row,start:stop] = True
            region &= mask
            dx,dy = feature.get("offset", (0,0))
            inset = ndi.map_coordinates(distances(region), (coords[0]-dy,coords[1]-dx),
                                        order=1, cval=-10)/step
            if ink is None:
                ink = np.zeros_like(outline)
            # Rounded raised strokes replace any earlier engraved ink in this region.
            radius = max(.9, feature["rounding"]/step)
            weight = np.clip((inset+.3*radius)/(1.3*radius), 0, 1)
            height = feature["height"]
            if feature.get("profile") == "incised":
                # A dark symbol on a pale badge reads best with a recessed interior.
                cut = np.clip((inset + .2)/(radius + .2), 0, 1)
                rim = np.exp(-.5*((inset+1.05)/.88)**2)
                groove = np.exp(-.5*((inset+2.75)/.85)**2)
                ink = ink*(1-cut)*(1-rim) + height*(cut-.88*rim+.32*groove)
                continue
            # A recessed border gives the raised stroke a readable edge even in pale resin.
            strength = float(feature.get("refinement", 0))
            border = np.exp(-.5*((inset+1.25-.45*strength)/1.05)**2)
            ink = ink*(1-weight)*(1-border) + height*((.85+.25*strength)*border-np.sqrt(weight))
        field, info = guided(doc, x, y, outline, step, detail, ink)
    else:
        colors = np.stack([ndi.map_coordinates(c, coords, order=1) for c in rgb.transpose(2,0,1)], 2)
        field, info = automatic(outline > 0, colors, outline, detail)
    field = ndi.gaussian_filter(field, .65)
    inside = field > 0
    labels, count = ndi.label(inside)
    if not count:
        raise ValueError("No solid found. Check the drawing or guide")
    if count > 1:
        counts = np.bincount(labels.ravel())[1:]
        # The warp can shed a little debris; a guide that stays broken still fails.
        if counts.sum()-counts.max() > counts.sum()*(.02 if info.get("guided") else .001):
            raise ValueError("Disconnected parts. Overlap adjacent volumes or increase resolution")
        inside = labels == 1 + counts.argmax()
        field[~inside] = np.minimum(field[~inside], -.01)
    field[ndi.binary_fill_holes(inside) & ~inside] = .5
    if parts and "pose" in doc:
        # Keep crossings off exact grid corners. Nearly coincident vertices
        # otherwise collapse to one float32 STL point at a joint or crease.
        eps = step*.001
        np.maximum(field,eps,out=field,where=field>0)
        np.minimum(field,-eps,out=field,where=field<=0)
    mesh = surface(field.transpose(1, 2, 0)[:, ::-1, ::-1], width, thickness)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Invalid figurine. Check resolution and part overlaps")
    return mesh, dict(method="Illustration+Blender", hidden_geometry="inferred",
                      detail=detail, samples=samples, **info)
