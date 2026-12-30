"""Trace closed artwork contours and apply them to the final curved STL in millimeters."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours, approximate_polygon

from illustration import read_art


def trace(mask, rgb=None, tolerance=.28):
    """Subpixel paths in source image coordinates. Keep holes and separate strokes."""
    if not mask.any():
        raise ValueError("No strokes to trace")
    level = mask.astype(float)-.5
    if rgb is not None:
        # Estimate antialiasing at the boundary along the local foreground/background color axis.
        inner = ndi.binary_erosion(mask)
        outer = ~ndi.binary_dilation(mask)
        if inner.any() and outer.any():
            band = ~(inner | outer)
            def nearby(region):
                index = ndi.distance_transform_edt(~region, return_distances=False, return_indices=True)
                return rgb[tuple(index[:,band])].astype(float)
            fg, bg = nearby(inner), nearby(outer)
            delta = fg-bg
            alpha = ((rgb[band]-bg)*delta).sum(1)/np.maximum((delta*delta).sum(1), 1)
            # Keep the segmentation topology even at low contrast.
            level[band] = np.sign(level[band])*np.clip((alpha-.5)*np.sign(level[band]),.12,.5)
    paths = []
    for contour in find_contours(np.pad(level,1,constant_values=-.5), 0, positive_orientation="high"):
        points = approximate_polygon(contour[:,::-1]-1, tolerance)
        if len(points) >= 4:
            paths.append(points[:-1])
    if not paths:
        raise ValueError("Empty vector trace")
    return paths


def vectorize(source, guide, lettering=None):
    """Replace only badge lettering. Older Qwen guides store strokes as row spans."""
    if guide.get("vector_paths"):
        return guide
    rgb, subject = read_art(source)
    features = guide.get("restored", [])
    if lettering is None:
        lettering = np.zeros_like(subject)
        for item in features:
            if item["name"] == "lettering":
                for row, start, stop in item["runs"]:
                    lettering[row, start:stop] = True
    lettering = lettering & subject
    if not lettering.any():
        raise ValueError("No lettering strokes in this guide. Use --qwen to detect a badge")
    runs = []
    for row in np.flatnonzero(lettering.any(1)):
        ends = np.flatnonzero(np.diff(np.pad(lettering[row], 1)))
        runs.extend([int(row), int(a), int(b)] for a,b in ends.reshape(-1,2))
    return dict(guide, restored=[f for f in features if f["name"] != "lettering"],
                vector_clearance=runs, vector_paths=[p.round(5).tolist() for p in trace(lettering,rgb)])


def svg(paths, destination):
    lo = np.min(np.vstack(paths),axis=0)-1
    size = np.ptp(np.vstack(paths),axis=0)+2
    view = " ".join(f"{n:.5f}" for n in (*lo,*size))
    lines = ["M"+" L".join(f"{x:.5f},{y:.5f}" for x,y in p)+" Z" for p in paths]
    with destination.open("x",encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">'
                f'<path fill="#bb2017" fill-rule="evenodd" d="{" ".join(lines)}"/></svg>')


def wall_error(mesh, rings):
    """Measure projected distance from sampled paths to vertical STL walls."""
    import shapely
    faces = mesh.triangles[np.abs(mesh.face_normals[:,1]) < .001][:,:,[0,2]]
    if not len(faces):
        raise ValueError("Missing vector sidewalls")
    # Each wall triangle projects to a segment. Index its three edges together.
    walls = shapely.STRtree(shapely.linestrings(faces[:,[0,1,2,0]]))
    samples = []
    for ring in rings:
        for a,b in zip(ring, np.roll(ring,-1,axis=0)):
            count = max(1, int(np.ceil(np.linalg.norm(a-b)/.05)))
            samples.append(np.linspace(a,b,count,endpoint=False))
    points = shapely.points(np.vstack(samples))
    return float(shapely.distance(points, walls.geometries[walls.nearest(points)]).max())


def carve(source, paths, blank, output, depth, rim=0):
    from resin_supports import mf, load, triangulate
    from workflow import save_stls
    mesh, solid = load(blank)
    _,mask = read_art(source)
    y,x = np.nonzero(mask)
    pitch = mesh.extents[[0,2]]/[np.ptp(x)+1,np.ptp(y)+1]
    origin = np.array([x.min()-.5,y.max()+.5])
    rings = [(np.asarray(p)-origin)*pitch*[1,-1]+mesh.bounds[0,[0,2]] for p in paths]
    if not rings or any(p.ndim != 2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all()
                        for p in rings):
        raise ValueError("Invalid vector paths")
    # The Y flip makes traced outer rings positive and holes negative.
    area = mf.CrossSection(rings)
    if area.is_empty() or not np.isfinite(depth) or depth <= 0:
        raise ValueError("Invalid emblem area or depth")
    # Restrict the cut to the front. A translated copy stops the cutter at
    # constant Y depth so the floor follows the curvature of the original cap.
    low,high = mesh.bounds[:,1]
    front = []
    back = []
    for a,b in np.vstack(rings):
        hits = solid.ray_cast([a,low-1,b],[a,high+1,b])
        if len(hits)<2:
            raise ValueError("Badge extends beyond the model")
        front.append(hits[0].position[1])
        back.append(hits[1].position[1])
    limit = max(front)+depth+.01
    if limit >= min(back):
        raise ValueError("Insufficient solid behind the emblem")
    def prism(section):
        return mf.Manifold.extrude(section,limit-low+1).rotate([90,0,0]).translate([0,limit,0])
    cutter = prism(area) - solid.translate([0,depth,0])
    stock = solid
    if rim:
        lip = prism(area.offset(rim,quality=16)) ^ solid.translate([0,-rim,0])
        stock = solid + lip
    result = (stock - cutter).simplify(.0001)
    if result.genus()!=solid.genus() or result.volume()>=solid.volume():
        raise ValueError("Emblem did not produce a clean recess")
    save_stls((output,triangulate(result)))
    checked, final = load(output)
    if checked.body_count!=1 or final.genus()!=solid.genus():
        raise ValueError("Vector cut changed shell topology")
    error = wall_error(checked, rings)
    if error > .005:
        raise ValueError(f"Incomplete vector cut, sampled wall error {error:.4f} mm")
    return dict(paths=len(paths), vertices=sum(map(len, paths)), depth_mm=round(depth,4),
                rim_mm=round(rim,4), max_sample_error_mm=round(error,7),
                area_mm2=round(area.area(),4), triangles=len(checked.faces))
