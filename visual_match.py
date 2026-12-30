"""Compare local tonal structure across a colored drawing and a clay render."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity

from illustration import read_art


def visual_match(source, render, layout, *, local=False):
    rgb, mask = read_art(source)
    with Image.open(render) as im:
        rgba = np.asarray(im.convert("RGBA"))
    y,x = np.nonzero(mask)
    v,u = np.nonzero(rgba[:,:,3]>=128)
    scale = (np.ptp(u)+1)/(np.ptp(x)+1)
    span = max(np.ptp(x), np.ptp(y))+1
    # Uniform scale and center alignment only. Preserve local displacement errors.
    step = span/320
    grid = np.indices((352,352), dtype="f")-175.5
    coords = grid*step + np.array([(y.min()+y.max())/2,(x.min()+x.max())/2])[:,None,None]
    camera = grid*step*scale + np.array([(v.min()+v.max())/2,(u.min()+u.max())/2])[:,None,None]
    def sample(a, p):
        return ndi.map_coordinates(a.astype("f"), p, order=1)
    inside = (sample(mask, coords)>.5) & (sample(rgba[:,:,3], camera)>127)
    interior = ndi.distance_transform_edt(inside)>7
    if interior.sum()<80:
        raise ValueError("Insufficient interior for visual comparison")
    def normalize(image, p):
        gray = sample(image[:,:,:3] @ [.299,.587,.114],p)/255
        smooth = lambda a: ndi.gaussian_filter(a, 10)
        weight = smooth(inside.astype("f")).clip(.001)
        local = gray-smooth(gray*inside)/weight
        spread = np.sqrt(smooth(local**2*inside)/weight+.0009)
        return np.clip(.5+.23*local/spread,0,1)
    art, clay = normalize(rgb,coords),normalize(rgba,camera)
    maps = [structural_similarity(art,clay,data_range=1.,gaussian_weights=True,
            sigma=s,full=True)[1] for s in (1.5,4)]
    similarity = np.mean(maps,axis=0)
    regions, windows = {}, {}
    for name,key in layout["matched"].items():
        cx,cy,a,b,angle = layout["regions"][key]["ellipse"]
        c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
        dx,dy = coords[1]-cx,coords[0]-cy
        radius2 = ((c*dx+s*dy)/a)**2+((c*dy-s*dx)/b)**2
        area = interior & (radius2 <= 1.35)
        if area.sum() >= 30:
            regions[name] = round(float(similarity[area].mean()),5)
            if local:
                windows[name] = np.clip((1.35-radius2)/.55,0,1)*interior
    whole = float(similarity[interior].mean())
    score = .55*whole+.45*np.mean(list(regions.values()) or [whole])
    metrics = dict(score=round(float(score),6), whole=round(whole,5), regions=regions)
    if local:
        error = ndi.gaussian_filter((clay-art)*np.clip(1-similarity,0,1), .95)
        return metrics, (error, windows)
    # Find under-defined or excessively dark strokes. Ignore broad color fills.
    ink = (sample(rgb.max(2),coords)<85) & interior
    delta = np.clip((clay-art)*3,-.55,1)*ink
    gain = ndi.gaussian_filter(delta,4)/ndi.gaussian_filter(ink.astype("f"),4).clip(.18)
    return metrics,gain


def adjust(guide, gain):
    # Store a small guide-relative correction grid, so --parts replays the result.
    result = dict(guide)
    previous = np.asarray(guide.get("visual_gain", 0))
    change = gain.reshape(44,8,44,8).mean((1,3))
    result["visual_gain"] = np.round(np.clip(previous+change,-.45,1.45),3).tolist()
    return result


def decision(start, current, trial, original, candidate, required, coverage):
    if trial["score"] < current["score"]+.001:
        return "plateau"
    if (candidate["front_iou"] < original["front_iou"]-.003 or
            candidate["edge_match"] < original["edge_match"]-.01 or
            any(coverage[k] < min(.85,v) for k,v in required.items())):
        return "quality_guard"
    if any(trial["regions"].get(k,-1) < v-.08 for k,v in start["regions"].items()):
        return "region_regression"
    return "accepted"


async def visual_refine(args, layout, root, chosen, best, guide, scores, info, evaluate, coverage):
    def measure(name):
        return visual_match(args.source, root/name/"view-0.png", layout)
    try:
        current,gain = measure(chosen)
    except ValueError as exc:
        info["visual_skipped"] = str(exc)
        return chosen,best,scores
    log = info["visual"] = dict(baseline=chosen, before=current, iterations=[], stop="limit")
    original, required = info["candidates"][chosen], scores
    for n in range(1,args.visual_passes+1):
        name = f"visual-{n}"
        proposed = adjust(guide,gain)
        if proposed == guide:
            log["stop"] = "plateau"
            break
        entry = dict(candidate=name)
        log["iterations"].append(entry)
        try:
            built = await evaluate(name, proposed)
            trial, next_gain = measure(name)
            details = coverage(name)
        except (ValueError, RuntimeError) as exc:
            info["rejected"] = str(exc)[:240]
            entry["decision"] = log["stop"] = "invalid"
            break
        verdict = decision(log["before"],current,trial,original,info["candidates"][name],required,details)
        entry.update(metrics=trial, coverage=details, decision=verdict)
        if verdict != "accepted":
            log["stop"] = verdict
            break
        chosen,best,guide,scores,current,gain = name,built,proposed,details,trial,next_gain
    log["after"] = current
    return chosen,best,scores
