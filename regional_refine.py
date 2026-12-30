"""Prioritize weak Qwen regions using the actual front render of each candidate."""
import numpy as np
from itertools import count

from visual_match import visual_match


def weakest(metrics):
    scores = metrics["regions"]
    return sorted(scores, key=scores.get)[:max(1, (len(scores)+3)//4)]


def propose(guide, current, residual, try_emblem):
    targets = weakest(current)
    if not targets:
        return guide, [], "none"
    features = guide.get("restored", [])
    # A raised stroke can have excellent edge coverage but the opposite shading
    # to a dark emblem. Test an alternative profile using the same source mask.
    if try_emblem and "badge" in targets:
        for idx, feature in enumerate(features):
            if feature["name"] == "lettering" and feature.get("profile") != "incised":
                updated = features.copy()
                updated[idx] = dict(feature, profile="incised", height=feature["height"]*1.8,
                                    rounding=feature["rounding"]*.65)
                return dict(guide, restored=updated), ["badge"], "incise"
    error, windows = residual
    # Keep earlier edits outside the current weakest regions. Use a soft taper
    # and the maximum window weight so overlapping regions are not counted twice.
    weight = np.maximum.reduce([windows[k] for k in targets])
    offsets = np.zeros((176,176),dtype="f")
    for patch in guide.get("regional_offsets", []):
        r,c = patch["row"], patch["col"]
        array = np.asarray(patch["values"])
        offsets[r:r+len(array),c:c+array.shape[1]] = array
    change = (error*weight).reshape(176,2,176,2).mean((1,3))
    offsets = np.round(np.clip(offsets+7*change,-5,5),2)
    rows,cols = np.nonzero(offsets)
    if not len(rows):
        return guide, targets, "offset"
    a,b = max(0,int(rows.min())-1),max(0,int(cols.min())-1)
    box = offsets[a:rows.max()+2,b:cols.max()+2]
    patch = dict(row=a, col=b, values=box.astype(float).round(2).tolist())
    return dict(guide, regional_offsets=[patch]), targets, "offset"


def verdict(start, current, trial, targets, original, candidate, required, coverage):
    if (candidate["front_iou"] < original["front_iou"]-.003 or
            candidate["edge_match"] < original["edge_match"]-.01 or
            any(coverage.get(k,0) < min(.85,v) for k,v in required.items())):
        return "quality_guard"
    if any(trial["regions"].get(k,-1) < max(v,current["regions"][k])-.025
           for k,v in start["regions"].items()):
        return "region_regression"
    gain = np.mean([trial["regions"][k]-current["regions"][k] for k in targets])
    if gain < .005 or trial["score"] < current["score"]+.0005:
        return "plateau"
    return "accepted"


async def refine_regions(args, layout, root, chosen, best, guide, scores, info, evaluate, coverage):
    def measure(name):
        return visual_match(args.source, root/name/"view-0.png", layout, local=True)
    try:
        current, residual = measure(chosen)
    except ValueError as exc:
        info["regional_skipped"] = str(exc)
        return chosen,best,scores
    log = info["regional"] = dict(baseline=chosen, before=current, iterations=[], stop="limit")
    original, required = info["candidates"][chosen], scores
    try_emblem, retry = True, None
    # Each accepted edit increases a bounded score by at least .0005.
    for n in count(1):
        if args.region_passes is not None and n > args.region_passes:
            break
        if retry is not None:
            proposed, targets, method = retry, ["badge"], "align"
            retry = None
        else:
            proposed, targets, method = propose(guide, current, residual, try_emblem)
        if guide == proposed:
            log["stop"] = "plateau" if targets else "no_regions"
            break
        name = f"regional-{n}"
        entry = dict(candidate=name, targets=targets, method=method)
        log["iterations"].append(entry)
        try:
            built = await evaluate(name, proposed)
            trial, next_residual = measure(name)
            details = coverage(name)
        except (ValueError, RuntimeError) as exc:
            info["rejected"] = str(exc)[:240]
            entry["decision"] = log["stop"] = "invalid"
            break
        decision = verdict(log["before"], current, trial, targets, original,
                           info["candidates"][name], required, details)
        entry.update(metrics=trial, coverage=details, decision=decision)
        if method=="incise":
            try_emblem = False
        if decision != "accepted":
            if method=="incise" and details.get("lettering",1)<.85:
                from emblem_alignment import align_emblem
                retry = align_emblem(args.source,root/name/"view-0.png",proposed)
            if method=="incise":
                continue  # Try the normal residual correction from the unchanged winner.
            log["stop"] = decision
            break
        chosen,best,guide,scores,current,residual = name,built,proposed,details,trial,next_residual
    log["after"] = current
    return chosen,best,scores
