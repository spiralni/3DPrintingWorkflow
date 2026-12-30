"""Phase 5. Generate and validate local Zero123++ references without editing the STL."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from diffusion_views import POSES, RUNTIME, cache_path, camera_grid, guided_steps
from novel_fusion import register
from reconstruction import axes


TARGETS = {90:"right",180:"rear",270:"left"}


def stable_input(front):
    """Ignore timestamps embedded by Blender. Cache one PNG for identical RGBA inputs."""
    with Image.open(front) as im:
        rgba = im.convert("RGBA")
        key = hashlib.sha256(str(rgba.size).encode()+rgba.tobytes()).hexdigest()
    cache = RUNTIME/"cache"
    cache.mkdir(exist_ok=True,parents=True)
    path = cache/f"figurine-{key}.png"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as tmp:
            with front.open("rb") as src:
                shutil.copyfileobj(src,tmp)
        Path(tmp.name).replace(path)
    return path


def sample_local(front,seed,steps):
    # Keep the diffusion runtime's own pipeline.py and PyTorch out of Blender.
    source = stable_input(front)
    cache = cache_path(source,seed,steps,camera_grid(front.parent))
    cached = cache.is_file()
    if not cached:
        result = subprocess.run([sys.executable,str(Path(__file__).with_name("diffusion_views.py")),
            str(source),"--seed",str(seed),"--steps",str(steps),"--guide-folder",str(front.parent)],capture_output=True,
            text=True,errors="replace")
        if result.returncode or not cache.exists():
            error = result.stderr.splitlines()
            raise RuntimeError(error[-1] if error else "Local Zero123++ inference failed")
    with np.load(cache,allow_pickle=False) as archive:
        images,depths = archive["images"],archive["depth"]
    if (images.shape!=(6,320,320,3) or images.dtype!=np.uint8 or depths.shape!=(6,320,320)
            or not np.isfinite(depths).all()):
        raise ValueError("Invalid cached Zero123++ batch")
    return images,depths,cached


def camera(view):
    u,v = axes(view["azimuth"],view["elevation"])
    return u,v,np.cross(u,v)


def bilinear(array,coords):
    if array.ndim==2:
        return ndi.map_coordinates(array,coords,order=1)
    return np.stack([ndi.map_coordinates(c,coords,order=1) for c in array.transpose(2,0,1)],-1)


def align(anchor,depth,image):
    fitted,_,confidence,iou,corr,coords,mask = register(anchor,depth,image,mapping=True)
    aligned = bilinear(image,coords)
    # Ignore occluding contours and downweight texture on mismatched surfaces.
    valid = (confidence>0) & np.isfinite(anchor)
    error = np.abs(anchor-fitted)
    confidence[valid] *= np.exp(-.5*(error[valid]/.07)**2)
    stats = dict(iou=round(iou,4),depth_correlation=round(corr,4),
                 median_error=round(float(np.median(error[valid])),5))
    return aligned,mask,confidence.astype("f"),fitted,stats


def detail_correlation(aligned,guide,weights):
    """Compare local shading; a mirrored face can still pass silhouette and depth."""
    shared = weights>.01
    inside = ndi.binary_erosion(shared,iterations=5)
    if inside.sum()<100:
        return 0.
    denom = ndi.gaussian_filter(shared.astype("f"),6).clip(.0001)
    def contrast(rgb):
        gray = rgb[:,:,:3].mean(2)/255
        low = ndi.gaussian_filter(gray*shared,6)/denom
        signals = np.clip((gray-low)[inside],-.25,.25)
        return signals-signals.mean()
    a,b = contrast(aligned),contrast(guide)
    return round(float((a*b).sum()/max(1e-9,np.linalg.norm(a)*np.linalg.norm(b))),4)


def visible_samples(xyz,view,anchor,aligned,confidence):
    """Texture coordinates on the *existing* surface, with a camera Z-buffer test."""
    u,v,normal = camera(view)
    z = view["distance"]-xyz@normal
    uv = (len(anchor)-1)/2 + view["focal_px"]*np.array([-xyz@v,xyz@u])/z
    hit = bilinear(anchor,uv)
    weights = bilinear(confidence,uv)
    weights[~np.isfinite(hit) | (abs(hit-z)>.012)] = 0
    return bilinear(aligned,uv),weights


def shading_error(a,b,shape,y,x):
    """Compare the same surface under different lamps, keeping chroma and fine edges."""
    diff = a-b
    sparse = np.zeros(shape,dtype="f")
    count = np.zeros_like(sparse)
    sparse[y,x] = diff.mean(1)
    count[y,x] = 1
    # Only discount a smooth, bounded brightness shift. A color change still counts.
    sigma = shape[0]*.04
    bias = ndi.gaussian_filter(sparse,sigma)/ndi.gaussian_filter(count,sigma).clip(.001)
    return abs(diff-bias[y,x,None].clip(-55,55)).mean(1)


def level_reference(depth,angle,sources):
    """Reproject accepted RGB onto an orthographic view. Never invent missing pixels."""
    n = len(depth)
    y,x = np.nonzero(np.isfinite(depth))
    u,v,normal = camera(dict(azimuth=angle,elevation=0))
    xyz = ((x[:,None]+.5)/n-.5)*u + (.5-(y[:,None]+.5)/n)*v
    xyz += (.5-depth[y,x,None])*normal
    accum = np.zeros((len(y),3))
    total = np.zeros(len(y))
    contributors, checks = [], []
    conflicts = np.zeros(len(y),bool)
    for view,anchor,aligned,confidence in sources:
        facing = normal@camera(view)[2]
        if facing < .2:
            continue
        rgb,w = visible_samples(xyz,view,anchor,aligned,confidence)
        w *= facing**2
        if not np.any(w>.01):
            continue
        contributors.append(view["azimuth"])
        # Fade the contribution of each camera near occluding edges so a
        # single input disappearing does not draw a sharp stripe on the result.
        footprint = np.zeros(depth.shape,bool)
        footprint[y,x] = w>.01
        edge_weight = np.minimum(1,ndi.distance_transform_edt(footprint)[y,x]/6)
        shared = (total>.01) & (w>.01)
        if shared.sum() >= 100:
            previous = accum[shared]/total[shared,None]
            delta = shading_error(previous,rgb[shared],depth.shape,y[shared],x[shared])
            checks.append(float(np.mean(delta<40)))
            # Omit conflicting colors instead of ghosting them across the model.
            conflict = np.flatnonzero(shared)[delta>=40]
            conflicts[conflict] = True
        blend = w*edge_weight
        accum += blend[:,None]*rgb
        total += blend
    ok = (total>.01) & ~conflicts
    pixels = np.zeros((n,n,4),np.uint8)
    pixels[y[ok],x[ok],:3] = np.rint(accum[ok]/total[ok,None]).clip(0,255)
    pixels[y[ok],x[ok],3] = 255
    return pixels,dict(coverage=round(float(ok.mean()),4),contributors=contributors,
                       agreement=round(min(checks),4) if checks else None)


def preview(baseline,projection,depth):
    """Feather predicted samples over the matching clay render for display only."""
    with Image.open(baseline) as image:
        clay = np.asarray(image.convert("RGBA"))
    def frame(mask):
        y,x = np.where(mask)
        return np.array([y.min()+y.max(),x.min()+x.max()])/2, max(np.ptp(y),np.ptp(x))
    center,span = frame(clay[:,:,3]>=128)
    # The depth and render frames have different padding. Align their *full*
    # silhouettes; the predicted color coverage may omit entire limbs.
    target,size = frame(np.isfinite(depth))
    coords = (np.indices(clay.shape[:2],dtype="f")-center[:,None,None])*(size/span)+target[:,None,None]
    support = projection[:,:,3]>0
    distance = ndi.distance_transform_edt(support).astype("f")
    alpha = bilinear(np.clip((distance-1)/9,0,1),coords)[:,:,None]
    color = bilinear(projection[:,:,:3],coords).astype("f")
    # The virtual studio rotates relative to the subject. Match low-frequency
    # illumination to the target camera without writing into unsupported pixels.
    diff = color-clay[:,:,:3]
    illumination = (ndi.gaussian_filter((diff*alpha).mean(2),24) /
                    ndi.gaussian_filter(alpha[:,:,0],24).clip(.01))
    detail = ndi.gaussian_filter(diff-illumination[:,:,None],(1.7,1.7,0))
    merged = clay.copy()
    merged[:,:,:3] = np.rint(clay[:,:,:3]+alpha*.65*detail.clip(-64,64)).clip(0,255)
    return merged


def evaluate(folder,images,depths):
    """Keep all native proposals for review. Only passing poses contribute pixels."""
    cameras = folder/"cameras"
    rig = json.loads((cameras/"views.json").read_text())
    sources, native, levels = [], [], []
    for view,image,depth in zip(rig["novel"],images,depths,strict=True):
        az,el = view["azimuth"],view["elevation"]
        name = f"zero-{az}-{el}"
        item = dict(azimuth=az,elevation=el,image=name+".png",guide=f"guide-{az}-{el}.png",accepted=False)
        native.append(item)
        Image.fromarray(image).save(folder/item["image"])
        anchor = np.load(cameras/view["file"],allow_pickle=False)
        try:
            aligned,mask,w,fitted,stats = align(anchor,depth,image)
        except ValueError as exc:
            item["reason"] = str(exc)
            continue
        item.update(stats)
        with Image.open(folder/item["guide"]) as reference:
            item["detail_correlation"] = detail_correlation(aligned,np.asarray(reference),w)
        if stats["iou"] < .55 or stats["depth_correlation"] < .25 or stats["median_error"]>.075:
            item["reason"] = "Weak match to the STL camera"
            continue
        if item["detail_correlation"] < .15:
            item["reason"] = "Interior details disagree"
            continue
        item.update(accepted=True,registered=name+".npz",camera="cameras/"+view["file"])
        np.savez_compressed(folder/item["registered"],rgb=aligned,mask=mask,confidence=w,
                            depth=np.where(w>0,fitted,np.nan).astype("f"))
        sources.append((view,anchor,aligned,w))
    for angle,label in TARGETS.items():
        depth = np.load(cameras/f"depth_{angle}_0.npy",allow_pickle=False)
        rgba,stats = level_reference(depth,angle,sources)
        present = set(stats["contributors"])
        if angle == 180:
            support = {150,210} <= present and stats["agreement"] is not None
        else:
            support = angle in present
        accepted = (support and stats["coverage"]>=.5 and
                    (stats["agreement"] is None or stats["agreement"]>=.65))
        # The comparison renderer rotates the object, whereas the rig orbits the camera.
        item = dict(name=label,azimuth=angle,elevation=0,baseline=f"view-{360-angle}.png",
                    accepted=accepted,**stats)
        if stats["coverage"]>0:
            item["image"] = label+"-projection.png"
            Image.fromarray(rgba).save(folder/item["image"])
        if accepted:
            item["preview"] = label+"-preview.png"
            Image.fromarray(preview(folder/item["baseline"],rgba,depth)).save(folder/item["preview"])
        levels.append(item)
    return native,levels


def comparison(doc,page):
    """Self-contained gallery with the model's raw proposals and the aligned previews."""
    from base64 import b64encode
    from html import escape

    def picture(name,alt):
        if not name:
            return '<div class="missing">No reliable pixels</div>'
        data = b64encode((page.parent/name).read_bytes()).decode("ascii")
        return f'<img alt="{escape(alt)}" src="data:image/png;base64,{data}">'

    cards = []
    for view in doc["level"]:
        name = view["name"].title()
        status = "Accepted" if view["accepted"] else "Incomplete"
        angles = " + ".join(f"{a}°" for a in view["contributors"]) or "None"
        pair = [picture(view["baseline"],name+" STL"),
                picture(view.get("preview",view.get("image")),name+" reference")]
        caption = "Zero123++ over STL" if view["accepted"] else "Incomplete projection"
        cards.append(f"""<article><h2>{name} · {view['azimuth']}°</h2>
        <div class="pair"><figure>{pair[0]}<figcaption>STL render</figcaption></figure>
        <figure>{pair[1]}<figcaption>{caption}</figcaption></figure></div>
        <p><b>{status}</b> · {100*view['coverage']:.1f}% visible surface coverage · From {angles}</p>
        <details><summary>See diffusion coverage alone</summary>{picture(view.get('image'),name+" coverage")}</details></article>""")
    proposals = []
    for v in doc["native"]:
        label = f"{v['azimuth']}° / {v['elevation']:+}°"
        status = escape(v.get("reason","Accepted"))
        scores = (f"IoU {v['iou']:.3f} · Depth correlation {v['depth_correlation']:.3f}"
                  if "iou" in v else "No reliable registration")
        proposals.append(f"""<article><div class="pair">
        <figure>{picture(v['guide'],label+" guide")}<figcaption>STL guide</figcaption></figure>
        <figure>{picture(v['image'],label)}<figcaption>Zero123++</figcaption></figure></div>
        <b>{label} · {status}</b><p>{scores}</p></article>""")
    page.write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Zero123++ · Reference review</title>
    <style>*{box-sizing:border-box}body{margin:auto;background:#ecf1f4;color:#132f40;
    width:94%;max-width:1140px;font:16px/1.45 system-ui;padding:28px 0}
    header,article,figure{margin:0;background:white;border-radius:16px;padding:16px}
    header{display:flex;gap:22px;align-items:center}header img{width:16%;max-width:144px}
    h1,h2,p{margin:5px 0}h1{font-size:clamp(22px,3vw,34px)}h2{font-size:20px}
    p{font-size:14px;color:#435c6a}b{color:#096b62}article{text-align:center;margin:18px 0}
    .pair,.raw{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
    .raw{grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr))}
    figure{text-align:center;padding:10px}figure img,.missing{width:100%;aspect-ratio:1;
    display:block;object-fit:contain;background:#e6ecef;border-radius:10px}
    figcaption{font-weight:600;margin-top:8px}figcaption p{font-weight:400}
    @media(max-width:580px){figure,article{padding:5px}.pair{gap:5px}figcaption{font-size:13px}}
    </style><header>"""+picture(doc["input"],"Front input")+
    f"""<div><b>PHASE 5 · SEED {doc['seed']} · {doc['denoising_steps']} OF {doc['steps']} STEPS</b>
    <h1>Rear and side references</h1><p>{escape(Path(doc['stl']).name)} · Original mesh unchanged</p>
    <p><a href="#native">Compare six native views</a></p>
    <p>Zero123++ used the front render and six camera renders of this mesh. Accepted views are projected onto the STL at
    level camera angles. Previews blend predictions onto the original clay surface.
    Open the coverage images to see which pixels have support. Coverage cannot verify hidden details.</p></div></header>"""+
    "".join(cards)+"""<h2 id="native">Native diffusion views</h2>
    <p>Azimuth / elevation. These image-to-image predictions use the inferred Phase 4 geometry.
    The comparison measures agreement with the mesh. A real rear photo would be needed to check accuracy.</p>
    <div class="raw">"""+"".join(proposals)+"</div></html>",encoding="utf-8")


async def generate_views(stl,folder,seed,steps,log):
    import trimesh
    from pipeline import blender
    folder.mkdir()
    mesh = trimesh.load_mesh(stl)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)/"mesh.npz"
        np.savez(data,vertices=mesh.vertices,faces=mesh.faces)
        await blender("background","figurine_compare.py","render",data=str(data),
                      folder=str(folder),angles=[0,90,180,270],poses=POSES)
        await blender("background","blender_views.py","reference_cameras",data=str(data),
                      folder=str(folder/"cameras"),poses=POSES)
    log(f"views: guided Zero123++, seed {seed}, {guided_steps(steps)} of {steps} steps")
    images,depths,cached = sample_local(folder/"view-0.png",seed,steps)
    native,levels = evaluate(folder,images,depths)
    count = sum(v["accepted"] for v in native)
    good = [v["name"] for v in levels if v["accepted"]]
    manifest = folder/"references.json"
    page = folder/"comparison.html"
    with stl.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream,"sha256").hexdigest()
    doc = dict(stl=str(stl),stl_sha256=fingerprint,model="Zero123++ v1.2",depth_model="Depth Anything V2 Small",
               seed=seed,steps=steps,denoising_steps=guided_steps(steps),cached=cached,
               input="view-0.png",rig="cameras/views.json",conditioning="Blender camera grid",
               native=native,level=levels,complete=len(good)==3)
    manifest.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding="utf-8")
    comparison(doc,page)
    log(f"views: {count}/6 native poses accepted, {len(good)}/3 level references")
    result = dict(accepted=count,views=good,manifest=str(manifest),comparison=str(page))
    if not doc["complete"]:
        result["warning"] = "Incomplete reference coverage. Review rejected views or try another seed."
    return result
