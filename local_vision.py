"""Optional, offline inference for illustrated figurines. Keep neural nets outside Blender."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from illustration import read_art
from setup_vision import RUNTIME, SAM, DINO

sys.path[:0] = [str(RUNTIME/"packages"), str(RUNTIME)]
CACHE = RUNTIME/"cache"


def check_runtime():
    if not all((RUNTIME/name).exists() for name in ("weights/mobile_sam.pt","mobile_sam",
               "dino/model.safetensors","packages/vtracer","packages/svg")):
        raise ValueError("Install the optional models with python setup_vision.py")


def cached(key, compute):
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE/(hashlib.sha256(key).hexdigest()+".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return dict(data)
    result = compute()
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
        np.savez_compressed(f, **result)
    Path(f.name).replace(path)
    return result


def cpu():
    import torch
    torch.set_num_threads(min(6, torch.get_num_threads()))
    return torch


def segment(source, guide):
    rgb, subject = read_art(source)
    if list(subject.shape[::-1]) != guide["canvas"]:
        raise ValueError("Part guide canvas does not match the source")
    prompts = {p["name"]:p["solids"][0] for p in guide["parts"]
               if p["name"] != "core" and len(p["solids"]) == 1}
    if not prompts:
        raise ValueError("Vision needs named single-solid parts in the guide")

    def infer():
        torch = cpu()
        from mobile_sam import SamPredictor, sam_model_registry
        model = sam_model_registry["vit_t"]()
        model.load_state_dict(torch.load(RUNTIME/"weights/mobile_sam.pt",
                                         map_location="cpu", weights_only=True))
        predictor = SamPredictor(model.eval())
        masks = {}
        with torch.inference_mode():
            predictor.set_image(np.where(subject[:,:,None], rgb, 255).astype("uint8"))
            y,x = np.indices(subject.shape)
            for name, (cx,cy,_,rx,ry,rz,*angle) in prompts.items():
                theta = np.radians(angle[0] if angle else 0)
                u,v = np.cos(theta),np.sin(theta)
                dx,dy = x-cx,y-cy
                inside = ((u*dx+v*dy)/rx)**2 + ((u*dy-v*dx)/ry)**2 <= 1
                a,b = 1.16*np.array([np.hypot(rx*u,ry*v),np.hypot(rx*v,ry*u)])
                h,w = subject.shape
                box = np.array([max(0,cx-a),max(0,cy-b),min(w-1,cx+a),min(h-1,cy+b)])
                choices, scores, _ = predictor.predict(point_coords=np.array([[cx,cy]]),
                    point_labels=np.array([1]), box=box, multimask_output=True)
                best = .0
                for choice,score in zip(choices,scores):
                    labels,n = ndi.label(choice & subject)
                    if not n:
                        continue
                    index = np.bincount(labels[inside], minlength=n+1)[1:].argmax()+1
                    mask = ndi.binary_fill_holes(labels==index) & subject
                    iou = (mask & inside).sum()/max(1,(mask | inside).sum())
                    rank = .75*iou+.25*float(score)
                    if iou >= .28 and rank > best:
                        masks[name] = mask
                        best = rank
        if not masks:
            raise ValueError("No MobileSAM masks agreed with the guide")
        return masks

    key = (SAM+"-masks1"+json.dumps(prompts,sort_keys=True)).encode()+Path(source).read_bytes()
    return cached(key, infer)


def spans(mask):
    rows = []
    for y in np.flatnonzero(mask.any(1)):
        ends = np.flatnonzero(np.diff(np.pad(mask[y],1)))
        rows.extend([int(y),int(a),int(b)] for a,b in ends.reshape(-1,2))
    return rows


def spline_paths(mask):
    """Trace binary strokes with VTracer. Tessellate only at the STL boundary."""
    from xml.etree import ElementTree
    import vtracer
    from svg.path import parse_path, Move, Close
    from skimage.measure import approximate_polygon
    from shapely import Polygon, orient_polygons

    cfg = vtracer.Config.bw()
    cfg.filter_speckle = 0
    cfg.path_precision = 4
    cfg.corner_threshold = 52
    image = Image.fromarray(~mask).convert("RGBA")
    xml = vtracer.convert_pixels(image.tobytes(), *image.size, cfg)
    shape = Polygon()
    for item in ElementTree.fromstring(xml).findall(".//{*}path"):
        if "transform" in item.attrib:
            raise ValueError("Unexpected transform in VTracer paths")
        for segment in parse_path(item.attrib["d"]):
            if isinstance(segment, Move):
                points = [segment.end]
            elif isinstance(segment, Close):
                xy = np.array([[p.real,p.imag] for p in points+[points[0]]])-.5
                ring = Polygon(approximate_polygon(xy,.09))
                if not ring.is_valid:
                    raise ValueError("VTracer returned a self-intersecting stroke")
                shape = shape.symmetric_difference(ring)
            else:
                n = max(1,int(np.ceil(segment.length()/.35)))
                points.extend(segment.point(i/n) for i in range(1,n+1))
    if shape.is_empty or not .8 <= shape.area/mask.sum() <= 1.2:
        raise ValueError("VTracer stroke area changed excessively")
    shape = orient_polygons(shape, exterior_cw=True)
    parts = [shape] if isinstance(shape, Polygon) else shape.geoms
    paths = [np.asarray(ring.coords)[:-1].round(5).tolist() for p in parts
             for ring in (p.exterior,*p.interiors)]
    if len(paths) != ndi.label(mask)[1]+ndi.label(ndi.binary_fill_holes(mask) & ~mask)[1]:
        raise ValueError("VTracer changed stroke topology")
    return paths, xml


def features(rgb, mask, *, model_cache=None):
    """Fit the same object frame on a 24x24 grid of DINOv2-S/14 patches."""
    y,x = np.nonzero(mask)
    scale = 308/max(np.ptp(y)+1, np.ptp(x)+1)
    yy,xx = np.indices((336,336),dtype="f")-167.5
    coords = [yy/scale+(y.min()+y.max())/2, xx/scale+(x.min()+x.max())/2]
    pixels = np.where(mask[:,:,None],rgb[:,:,:3],255)
    frame = np.stack([ndi.map_coordinates(c,coords,order=1,cval=255)
                      for c in pixels.transpose(2,0,1)],axis=0)

    def infer():
        torch = cpu()
        from transformers import Dinov2Model
        from transformers.utils import logging
        logging.disable_progress_bar()
        model = model_cache.get("dino") if model_cache is not None else None
        if model is None:
            model = Dinov2Model.from_pretrained(RUNTIME/"dino",local_files_only=True).eval()
            if model_cache is not None:
                model_cache["dino"] = model
        array = torch.from_numpy(frame).float()/255
        array = (array-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor(
            [.229,.224,.225])[:,None,None]
        with torch.inference_mode():
            result = model(pixel_values=array[None]).last_hidden_state[0]
            return dict(tokens=torch.nn.functional.normalize(result,dim=1).numpy())
    tokens = cached((DINO+"-frame1").encode()+frame.tobytes(),infer)["tokens"]
    return tokens, coords


class Evaluator:
    def __init__(self, source, masks):
        self.source = source
        self.tokens, coords = features(*read_art(source))
        self.weights = {}
        for name,mask in masks.items():
            region = ndi.map_coordinates(mask.astype("f"),coords,order=1)
            weights = region.reshape(24,14,24,14).mean((1,3)).ravel()
            if weights.sum():
                self.weights[name] = weights

    def measure(self, folder):
        from visual_match import visual_match
        from qwen_guide import edge_match
        render = folder/"view-0.png"
        rgba = np.asarray(Image.open(render).convert("RGBA"))
        candidate,_ = features(rgba,rgba[:,:,3]>=128)
        cosine = (candidate*self.tokens).sum(1)
        parts = {k:round(float(np.average(cosine[1:],weights=w)),6) for k,w in self.weights.items()}
        semantic = float(cosine[0])
        local = float(np.mean(list(parts.values())))
        ssim = visual_match(self.source,render,{"matched":{}})[0]["whole"]
        edge = edge_match(self.source,render)
        iou = json.loads((folder/"comparison.json").read_text())["front_iou"]
        score = .30*semantic+.25*local+.20*ssim+.15*edge+.10*iou
        return dict(score=round(score,6), dino=round(semantic,6), parts=parts,
                    part_mean=round(local,6), ssim=ssim, edges=edge, front_iou=iou)


def decision(before, best, trial):
    if trial["front_iou"] < before["front_iou"]-.003 or trial["edges"] < before["edges"]-.01:
        return "outline_or_edges"
    if trial["ssim"] < before["ssim"]-.01 or any(
            trial["parts"][k] < score-.025 for k,score in before["parts"].items()):
        return "region_regression"
    if trial["score"] <= best["score"]+.0005:
        return "plateau"
    return "accepted"


def profiled(guide, masks, names):
    parts = [dict(p,profile_runs=spans(masks[p["name"]])) if p["name"] in names else p
             for p in guide["parts"]]
    return dict(guide,parts=parts)


def interior_profiles(subject, masks, names):
    # Keep parts defining the camera frame fixed when the global fit regresses.
    y,x = np.nonzero(subject)
    u,v = .1*np.ptp(x),.1*np.ptp(y)
    inside = []
    for name in names:
        rows,cols = np.nonzero(masks[name])
        if (x.min()+u < cols.min() and cols.max() < x.max()-u and
                y.min()+v < rows.min() and rows.max() < y.max()-v):
            inside.append(name)
    return inside


def traced_guide(source, guide, root, info, layout=None):
    from vector_details import vectorize
    if not guide.get("vector_clearance"):
        if any(f["name"]=="lettering" for f in guide.get("restored",[])):
            guide = vectorize(source,guide)
        elif layout:
            from qwen_guide import feature_masks
            found = feature_masks(source,layout)
            if "lettering" in found:
                guide = vectorize(source,guide,found["lettering"])
    if not guide.get("vector_clearance"):
        info["vtracer"] = "no_lettering"
        return guide
    mask = np.zeros(guide["canvas"][::-1],bool)
    for row,a,b in guide["vector_clearance"]:
        mask[row,a:b] = True
    try:
        paths,xml = spline_paths(mask)
    except ValueError as exc:
        info["vtracer"] = str(exc)
        return guide
    dest = root/"strokes.svg"
    with dest.open("x",encoding="utf-8") as stream:
        stream.write(xml)
    info["vtracer"] = dict(svg=str(dest), paths=len(paths), vertices=sum(map(len,paths)))
    return dict(guide,vector_paths=paths)


async def refine_vision(args, report, path, built, build, log):
    """Compare a full profile fit, per-part selection and bounded depth edits."""
    from figurine_compare import compare, gallery
    from pipeline import copy_new, check_mesh
    from workflow import inspect_stl
    if not built.get("output"):
        raise ValueError("Vision baseline failed printer fit or volume")
    baseline = Path(built["output"])
    root = baseline.parent
    report["stage"] = "vision"
    info = report["vision"] = dict(iterations=[],stop="limit")
    check_mesh(inspect_stl(baseline,args.printer))
    guide = json.loads(path.read_text(encoding="utf-8"))
    log("vision: segmenting the guided volumes locally")
    masks = segment(args.source,guide)
    info["masks"] = len(masks)
    layout = None
    if args.qwen:
        plan = path.parent/"plan.json"
        layout = json.loads(plan.read_text(encoding="utf-8"))
    if args.vector_details is not False and args.detail != 0:
        guide = traced_guide(args.source,guide,root,info,layout)
    scorer = Evaluator(args.source,masks)
    views = {}

    async def measure(name, model):
        folder = root/name
        await compare(args.source,model,folder,front_only=True,label=name)
        views[name] = folder
        return scorer.measure(folder)

    before = best = info["before"] = await measure("baseline",baseline)
    chosen = "baseline"
    trial = profiled(guide,masks,masks)
    for step in range(args.vision_passes):
        name = f"pass-{step+1}"
        file = root/(name+".parts.json")
        model = root/(name+".stl")
        with file.open("x",encoding="utf-8") as f:
            json.dump(trial,f,allow_nan=False)
        item = dict(name=name, profiles=[p["name"] for p in trial["parts"] if p.get("profile_runs")])
        info["iterations"].append(item)
        log(f"vision: {name}, {len(item['profiles'])} segmented volumes")
        try:
            candidate = await build(file,model)
            if not candidate.get("output"):
                raise ValueError("Printer fit or volume failed")
            check_mesh(inspect_stl(model,args.printer))
        except (ValueError,RuntimeError) as exc:
            info["stop"] = "invalid"
            item.update(decision="invalid",error=str(exc)[:240])
            break
        metrics = await measure(name,model)
        verdict = decision(before,best,metrics)
        item.update(metrics=metrics,decision=verdict)
        log(f"vision: {name} {metrics['score']:.5f}, {verdict}")
        if verdict == "accepted":
            chosen,built,path,best = name,candidate,file,metrics
        if step+1 == args.vision_passes:
            if verdict != "accepted":
                info["stop"] = verdict
            break
        if step == 0:
            # Retain gains even if the full fit failed the global guard.
            improved = [k for k in masks if metrics["parts"][k] > before["parts"][k]+.001]
            if improved and len(improved)<len(masks):
                trial = profiled(guide,masks,improved)
                continue
        if (verdict == "region_regression" and metrics["part_mean"] > best["part_mean"]
                and any(p.get("profile_runs") and p.get("profile_mix",.65) > .3
                        for p in trial["parts"])):
            if metrics["front_iou"] < before["front_iou"]:
                inner = interior_profiles(read_art(args.source)[1],masks,item["profiles"])
                if inner and len(inner) < len(item["profiles"]):
                    trial = profiled(guide,masks,inner)
                    continue
            # A better semantic match may obscure fine shading. Back off the mask fit once.
            for part in trial["parts"]:
                if part.get("profile_runs"):
                    part["profile_mix"] = .3
            continue
        if verdict != "accepted":
            info["stop"] = verdict
            break
        # Rebuild only the weakest quarter's depth parameters, never edit the source guide.
        names = item["profiles"]
        weak = sorted(names,key=best["parts"].get)[:max(1,len(names)//4)]
        trial = json.loads(file.read_text(encoding="utf-8"))
        for part in trial["parts"]:
            if part["name"] in weak:
                part["solids"][0][5] *= 1.10
        item["next_targets"] = weak
    gallery(args.source,views,root/"comparison.html")
    info.update(chosen=chosen,guide=str(path.resolve()),after=best,comparison=str(root/"comparison.html"))
    copy_new(Path(built["output"]),args.out)
    return dict(built,output=str(args.out))
