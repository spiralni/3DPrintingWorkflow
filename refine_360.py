"""Local eight-camera evaluation and bounded refinement of a Phase 6 STL."""
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import trimesh

from diffusion_views import POSES
from figurine_views import camera, bilinear
from figurine_fusion import prepare
from illustration import read_art
from local_vision import features
from qwen_guide import ask, model_for, MODEL
import workflow


ANGLES = (0,30,90,150,180,210,270,330)
SIDE = {90:"right",150:"rear",210:"rear",270:"left"}
GAIN = .0005
SECTORS = {"rear": (150,180,210), "sides": (90,270)}
RETRIES = 3


def filename(angle):
    return f"view-{angle}.png" if angle in (0,180) else f"guide-{angle}-{dict(POSES)[angle]}.png"


def rgba(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGBA"))
    return a[:,:,:3],a[:,:,3]>=128


def review(folder, refs, refresh=False, *, model=MODEL):
    """One small visual review, then all repeat decisions run without a language model."""
    sheet = Image.new("RGB",(256,384),"white")
    for row,az in enumerate((90,180,270)):
        for col,(rgb,mask) in enumerate((refs[az],rgba(folder/filename(az)))):
            tile = Image.fromarray(np.where(mask[:,:,None],rgb,255).astype("uint8"))
            tile.thumbnail((128,128),Image.Resampling.LANCZOS)
            sheet.paste(tile,(col*128+(128-tile.width)//2,row*128+(128-tile.height)//2))
    path = folder/"review.png"
    sheet.save(path)
    fields = dict(priority=dict(type="string",enum=["right","rear","left","balanced"]),
                  adjustment=dict(type="string",enum=["subtle","moderate"]))
    return ask([path],"Compare 3 rows of figurine views: right, rear, left. Reference on left, "
               "current STL on right. Choose which side needs most shape correction, balanced if tied. "
               "Choose subtle for small differences. Ignore color, lighting and text.",fields,40,refresh,model=model)


def references(folder,doc,source):
    refs = {0:read_art(source) if source else rgba(folder/doc["input"])}
    rear = next(v for v in doc["level"] if v["azimuth"]==180 and v["accepted"])
    refs[180] = rgba(folder/rear["image"])
    for item in doc["native"]:
        if item["accepted"]:
            with np.load(folder/item["registered"],allow_pickle=False) as a:
                refs[item["azimuth"]] = (a["rgb"],a["mask"].astype(bool))
    if set(refs)!=set(ANGLES):
        raise ValueError("360 refinement needs six accepted native views and a rear projection")
    return refs


class Evaluator:
    def __init__(self,refs):
        self.cache = {}
        self.targets = {}
        for az,(rgb,mask) in refs.items():
            tokens,coords = features(rgb,mask,model_cache=self.cache)
            frame = bilinear(mask.astype("f"),coords)
            weight = frame.reshape(24,14,24,14).mean((1,3))
            self.targets[az] = tokens,weight

    def measure(self,folder):
        scores,errors = {},{}
        for az in ANGLES:
            rgb,mask = rgba(folder/filename(az))
            tokens,coords = features(rgb,mask,model_cache=self.cache)
            target,weight = self.targets[az]
            cosine = (tokens*target).sum(1)
            patches = cosine[1:].reshape(24,24)
            scores[az] = round(float(.45*cosine[0]+.55*np.average(patches,weights=weight)),6)
            if az in SIDE:
                errors[az] = (np.clip(1-patches,0,1)*weight,np.asarray(coords))
        return scores,errors


async def render(stl,folder):
    from pipeline import blender
    mesh = trimesh.load_mesh(stl)
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)/"model.npz"
        np.savez(data,vertices=mesh.vertices,faces=mesh.faces)
        await blender("background","figurine_compare.py","render",data=str(data),
                      folder=str(folder),angles=[0,180],poses=POSES)


class Surface:
    """Keep fixed Phase 5 correspondences so every candidate has the same test points."""
    def __init__(self,stl,manifest,base,work):
        from scipy import ndimage as ndi
        self.start = trimesh.load_mesh(stl)
        data = work/"base.npz"
        mesh,locked,limit,angles = prepare(base,manifest,data)
        self.origin,self.locked,self.limit = mesh.vertices,locked,limit
        if (not np.array_equal(mesh.faces,self.start.faces) or
                not np.array_equal(mesh.vertices[locked],self.start.vertices[locked]) or
                np.linalg.norm(mesh.vertices-self.start.vertices,axis=1).max()>limit+.0001):
            raise ValueError("Phase 6 topology, locked front or displacement does not match the guide")
        with np.load(data,allow_pickle=False) as item:
            self.weights,self.taper = item["weights"],item["taper"]
        # Keep the camera framing constant across candidates, including the rear extent.
        lo,hi = self.start.bounds
        margin = np.minimum(self.start.vertices-lo,hi-self.start.vertices).min(axis=1)
        self.taper *= np.clip(margin/(2*limit),0.,1.)
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        rig = json.loads((manifest.parent/doc["rig"]).read_text())
        xyz = (mesh.vertices-rig["center"])/rig["size"]
        self.uv,self.normals,self.targets = {},[],[]
        self.angles = angles
        for az in angles:
            view = next(v for v in rig["novel"] if v["azimuth"]==az)
            record = next(v for v in doc["native"] if v["azimuth"]==az)
            u,v,n = camera(view)
            self.normals.append(n)
            z = view["distance"]-xyz@n
            uv = 159.5+view["focal_px"]*np.array([-xyz@v,xyz@u])/z
            self.uv[az] = uv
            with np.load(manifest.parent/record["registered"],allow_pickle=False) as maps:
                depths,weight = maps["depth"],maps["confidence"]
            anchor = np.load(manifest.parent/record["camera"],allow_pickle=False)
            valid = np.isfinite(anchor)&np.isfinite(depths)
            residual = np.where(valid,anchor-depths,0.)*rig["size"]
            filtered = ndi.gaussian_filter(weight*residual,1.3)/ndi.gaussian_filter(weight,1.3).clip(.0001)
            self.targets.append(bilinear(filtered,uv))
        self.targets = np.array(self.targets)

    def residual(self,vertices):
        return self.targets-np.array(self.normals)@(vertices-self.origin).T

    def measure(self,vertices,scores):
        errors = abs(self.residual(vertices))
        mae = float(np.average(errors,weights=self.weights))
        visual = float(np.mean(list(scores.values())))
        fit = float(np.average(np.exp(-errors/(4*self.limit)),weights=self.weights))
        sectors = {}
        for name,angles in SECTORS.items():
            idx = [i for i,az in enumerate(self.angles) if az in angles]
            sectors[name] = dict(dino=round(float(np.mean([scores[a] for a in angles])),6),
                depth_mae_mm=round(float(np.average(errors[idx],weights=self.weights[idx])),6))
        return dict(dino=round(visual,6),angles=scores,sectors=sectors,depth_mae_mm=round(mae,6),
                    depth_fit=round(fit,6),score=round(.65*visual+.35*fit,6))

    def project_patches(self,az,patch,coords):
        """Map the rendered object's 14-pixel DINO patch centers to vertices."""
        scale = coords[0,1,0]-coords[0,0,0]
        pixels = (self.uv[az]-coords[:,0,0,None])/scale
        return bilinear(patch,(pixels-6.5)/14)

    def feedback(self,errors,trial,losses):
        """Back-project patch similarity changes and combine only visible observations."""
        from scipy.ndimage import gaussian_filter
        gain = np.zeros(len(self.origin))
        for i,az in enumerate(self.angles):
            patch,coords = errors[az]
            change = gaussian_filter(patch-trial[az][0],.8)
            # A local gain can still damage the overall shape seen by that camera.
            # Fade out the entire visible footprint of a regressing view.
            local = np.clip(self.project_patches(az,change,coords),-.02,.02)
            gain += self.weights[i]*(local-4*max(0,losses[az]))
        return gain/np.maximum(self.weights.sum(axis=0),1.e-8)

    def propose(self,vertices,errors,best,review,step,data,feedback=None,retry=0):
        strength = .82 if review["adjustment"]=="moderate" else .58
        limit = self.limit*strength*.68**(step-1)*.82**retry
        priority = review["priority"]
        weights = self.weights.copy()
        weakest = min(self.angles,key=lambda a:best["angles"][a])
        for i,az in enumerate(self.angles):
            # Project the current DINO patch mismatch back onto the same surface.
            patch,coords = errors[az]
            importance = self.project_patches(az,patch,coords)
            boost = (1.4 if SIDE[az]==priority else 1.)*(1.3 if az==weakest else 1.)
            weights[i] *= (.45+1.6*importance)*boost
        if feedback is not None:
            # Gate before mesh smoothing so protected patches blend at their borders.
            weights *= np.clip(.5+feedback/.02,0,1)
        remaining = np.linalg.norm(vertices-self.start.vertices,axis=1)
        taper = self.taper*np.clip((self.limit-remaining)/limit,0,1)
        values = limit*np.tanh(self.residual(vertices)/(3*self.limit))
        np.savez(data,vertices=vertices.astype("f"),faces=self.start.faces.astype("i"),
                 locked=self.locked,taper=taper,limit=limit,weights=weights,values=values)
        return weakest


def decision(initial,best,trial):
    if any(trial["angles"][a]<v-.005 for a,v in initial["angles"].items()):
        return "view_regression"
    if trial["dino"]<best["dino"] or trial["depth_mae_mm"]>=best["depth_mae_mm"]:
        return "quality_guard"
    for name,base in initial["sectors"].items():
        sector = trial["sectors"][name]
        if sector["dino"]<base["dino"] or sector["depth_mae_mm"]>=base["depth_mae_mm"]:
            return "sector_regression"
    if trial["score"]<best["score"]+GAIN:
        return "plateau"
    return "accepted"


def gallery(root,info):
    from base64 import b64encode
    def card(name,title,angle,score):
        src = b64encode((root/name/filename(angle)).read_bytes()).decode("ascii")
        return f'<article><b>{title}</b><img alt="{title} {angle} degrees" src="data:image/png;base64,{src}">DINOv2 {score:.4f}</article>'
    before,after = info["before"],info["after"]
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>360° refinement</title>
    <style>body{background:#edf2f4;color:#173644;font:16px/1.5 system-ui;width:94%;max-width:1040px;margin:24px auto}
    article,footer{background:white;padding:16px;border-radius:12px}section{display:grid;grid-template-columns:1fr 1fr;gap:12px}
    section[hidden]{display:none}img{display:block;object-fit:contain;width:100%;aspect-ratio:1}
    article{text-align:center}footer{margin-top:16px}button{padding:9px 12px;font:inherit;cursor:pointer;color:inherit;background:white;
    border:0;border-radius:8px;margin:0 5px 12px 0}button[aria-pressed=true]{background:#08685f;color:white}
    h1{margin-bottom:6px}b{color:#08685f}p{margin:6px 0 15px}</style><h1>360° refinement</h1>"""
    page += f"""<p>Combined score {before['score']:.5f} → {after['score']:.5f} · Mean DINOv2 {before['dino']:.5f} → {after['dino']:.5f}
    · Depth error {before['depth_mae_mm']:.3f} → {after['depth_mae_mm']:.3f} mm</p>"""
    for name,base in before["sectors"].items():
        final = after["sectors"][name]
        page += (f"<p><b>{name.title()}</b> · DINOv2 {base['dino']:.5f} → {final['dino']:.5f}"
                 f" · Depth error {base['depth_mae_mm']:.3f} → {final['depth_mae_mm']:.3f} mm</p>")
    for a in ANGLES:
        page += f'<button value="{a}" aria-pressed="{str(a==180).lower()}">{a}°</button>'
    for a in ANGLES:
        page += f'<section data-angle="{a}"'+(" hidden" if a!=180 else "")+">"
        page += card("baseline","Phase 6",a,before["angles"][a])
        page += card(info["chosen"],"Phase 7",a,after["angles"][a])+"</section>"
    page += f'<footer><b>Selected {info["chosen"]} · Stop reason {info["stop"]}</b>'
    for entry in info["iterations"]:
        page += f'<br>{entry["candidate"]} · {entry.get("metrics",{}).get("score","—")} · {entry["decision"]}'
        if "metrics" in entry and entry["decision"]!="accepted":
            az = min(ANGLES,key=lambda a:entry["metrics"]["angles"][a]-before["angles"][a])
            page += f'<details><summary>Largest view loss at {az}°</summary><section>'
            page += card("baseline","Phase 6",az,before["angles"][az])
            page += card(entry["candidate"],"Rejected",az,entry["metrics"]["angles"][az])+"</section></details>"
    page += """<p>0° and 180° are level views. Other cameras match the original diffusion elevations.
    Hidden-view scores compare generated references with renders. They cannot verify the true rear shape.</p></footer>
    <script>for(const b of document.querySelectorAll("button"))b.onclick=()=>{
    for(const s of document.querySelectorAll("section[data-angle]"))s.hidden=s.dataset.angle!==b.value
    for(const c of document.querySelectorAll("button"))c.setAttribute("aria-pressed",String(c===b))}
    </script></html>"""
    (root/"comparison.html").write_text(page,encoding="utf-8")


async def refine(args,report,stl,destination,log):
    from pipeline import blender,check_mesh,copy_new
    front = args.reference_image if args.mode=="inspect" else args.source
    if "fusion" in report:
        prior = report["fusion"]
    else:
        saved = stl.with_name(stl.stem+"-report.json")
        if not saved.exists():
            raise ValueError("Keep the Phase 6 report beside the STL, or use --fuse-views")
        old = json.loads(saved.read_text(encoding="utf-8"))
        if "fusion" not in old or old.get("stage")!="complete":
            raise ValueError("Expected a completed Phase 6 job")
        prior = old["fusion"]
        if front is None and old["options"]["mode"]=="figurine":
            front = Path(old["options"]["source"])
    manifest,base = Path(prior["manifest"]),Path(prior["source"])
    root = destination.with_name(destination.stem+"-360")
    root.mkdir()
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    model = model_for(args.llm,"360",args.llm_model)
    info = report["refinement_360"] = dict(source=str(stl),manifest=str(manifest),model=model,
            front=str(front or manifest.parent/doc["input"]),iterations=[],minimum_gain=GAIN)
    log("360: verifying the Phase 6 mesh and camera registration")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        shape = Surface(stl,manifest,base,work)
        refs = references(manifest.parent,doc,front)
        await render(stl,root/"baseline")
        plan,usage = review(root/"baseline",refs,args.qwen_refresh,model=model)
        info.update(plan=plan,usage=usage)
        log(f"360: {model} selected {plan['priority']}, {plan['adjustment']} correction")
        evaluator = Evaluator(refs)
        scores,errors = evaluator.measure(root/"baseline")
        vertices = shape.start.vertices.copy()
        initial = best = info["before"] = shape.measure(vertices,scores)
        log(f"360: baseline {best['score']:.6f}")
        chosen,winner = "baseline",stl
        feedback = None
        retry = accepted = 0
        while True:
            step = len(info["iterations"])+1
            name = f"pass-{step}"
            candidate = root/(name+".stl")
            data,output = work/"inputs.npz",work/"vertices.npy"
            target = shape.propose(vertices,errors,best,plan,accepted+1,data,feedback,retry)
            entry = dict(candidate=name,weakest=target,retry=retry)
            info["iterations"].append(entry)
            await blender(args.blender,"blender_fusion.py","fuse",data=str(data),output=str(output))
            result = np.load(output,allow_pickle=False)
            shift = np.linalg.norm(result-shape.start.vertices,axis=1)
            if (not np.isfinite(shift).all() or shift.max()>shape.limit+.0001
                    or np.any(shift[shape.locked]!=0)):
                raise ValueError("360 refinement exceeded the displacement or front lock constraint")
            if np.linalg.norm(result-vertices,axis=1).max()<.001:
                entry["decision"] = info["stop"] = "plateau"
                break
            trial = trimesh.Trimesh(result,shape.start.faces,process=False)
            workflow.save_stls((candidate,trial))
            try:
                check_mesh(workflow.inspect_stl(candidate,args.printer))
            except ValueError as exc:
                entry["decision"] = info["stop"] = "invalid_mesh"
                entry["error"] = str(exc)
                break
            await render(candidate,root/name)
            scores,patches = evaluator.measure(root/name)
            metrics = shape.measure(result,scores)
            verdict = decision(initial,best,metrics)
            entry.update(metrics=metrics,decision=verdict)
            log(f"360: {name} {metrics['score']:.6f}, {verdict}")
            if verdict!="accepted":
                if (retry<RETRIES and verdict!="plateau"
                        and metrics["depth_mae_mm"]<best["depth_mae_mm"]
                        and (not args.refine_passes or step<args.refine_passes)):
                    losses = {a:best["angles"][a]-scores[a] for a in SIDE}
                    gain = shape.feedback(errors,patches,losses)
                    feedback = gain if feedback is None else .5*feedback+gain
                    retry += 1
                    continue
                info["stop"] = verdict
                break
            feedback = None
            retry = 0
            accepted += 1
            best,vertices,errors,chosen,winner = metrics,result,patches,name,candidate
            if args.refine_passes and step>=args.refine_passes:
                info["stop"] = "limit"
                break
    info.update(after=best,chosen=chosen,comparison=str(root/"comparison.html"),
                max_shift_mm=round(float(np.linalg.norm(vertices-shape.start.vertices,axis=1).max()),6))
    gallery(root,info)
    checked = workflow.inspect_stl(winner,args.printer)
    check_mesh(checked)
    copy_new(winner,destination)
    return checked
