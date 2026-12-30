"""Offline TripoSR shape prediction and pose-preserving registration for figurines."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from learned_photo import RUNTIME, clean_density, predict


def drawing(source):
    from illustration import read_art
    rgb,mask = read_art(source)
    y,x = np.nonzero(mask)
    crop = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    cut = Image.fromarray(np.where(mask[crop][...,None],rgb[crop],128).astype("uint8"))
    size = round(max(cut.size)/.85)
    canvas = Image.new("RGB",(size,size),(128,128,128))
    canvas.paste(cut,((size-cut.width)//2,(size-cut.height)//2))
    return canvas.resize((512,512),Image.Resampling.LANCZOS)


def infer(source,resolution):
    if not 64<=resolution<=192:
        raise ValueError("Neural grid must be between 64 and 192")
    image = drawing(source)
    key = hashlib.sha256(b"TripoSR-pose-v1"+image.tobytes()).hexdigest()
    cache = RUNTIME/"cache"
    cache.mkdir(exist_ok=True,parents=True)
    path = cache/f"figurine-{key}-{resolution}.npz"
    if path.is_file():
        with np.load(path,allow_pickle=False) as data:
            return path,dict(json.loads(str(data["stats"])),cached=True)
    if not (RUNTIME/"model.ckpt").is_file():
        raise ValueError("Run python setup_photo.py to install TripoSR")
    import torch
    stats = dict(model="TripoSR",resolution=resolution,cached=False)
    try:
        density,_ = predict(image,resolution,staged=True,stats=stats)
    except torch.cuda.OutOfMemoryError:
        stats["fallback"] = "CUDA out of memory"
    if "fallback" in stats:
        torch.cuda.empty_cache()
        density,_ = predict(image,resolution,staged=True,stats=stats,force_cpu=True)
    density -= np.float32(np.log(25))
    stats["discarded_components"] = int(clean_density(density)-1)
    # Native front is +X, workflow front is -Y. Keep Z up.
    field = density[::-1].transpose(1,0,2)
    with tempfile.NamedTemporaryFile(dir=cache,delete=False) as temp:
        np.savez(temp,field=field,stats=json.dumps(stats))
    os.replace(temp.name,path)
    return path,stats


def prediction(source,quality):
    """Run Torch separately so Blender and the optional diffusion stage recover VRAM."""
    import subprocess
    size = {"draft":96,"standard":144,"high":192}[quality]
    proc = subprocess.run([sys.executable,str(Path(__file__).resolve()),str(source),str(size)],
                          capture_output=True,text=True)
    if proc.returncode:
        raise RuntimeError((proc.stderr.strip() or "TripoSR worker failed").splitlines()[-1])
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    with np.load(result["path"],allow_pickle=False) as data:
        field = data["field"]
    if field.shape!=(size,)*3 or not np.isfinite(field).all():
        raise ValueError("Invalid TripoSR cache")
    return field,result["stats"]


def direct(field,width,thickness,printer,out):
    from reconstruction import surface
    from pipeline import check_mesh
    import workflow
    mesh = surface(field,width,thickness)
    checked = workflow.preflight(mesh,printer,dict(method="TripoSR",hidden_geometry="inferred"),None)
    check_mesh(dict(checked,shells=mesh.body_count,winding_consistent=mesh.is_winding_consistent,
                    degenerate_faces=int((mesh.area_faces<=0).sum())))
    workflow.save_stls((out,mesh))
    return dict(checked,output=str(out))


def register(mesh,field,source,data):
    """Match reliable 3D surface samples without flattening the skeleton to model depth."""
    from scipy.spatial import cKDTree
    from reconstruction import surface
    from figurine_compare import overlap
    from illustration import read_art
    mask = read_art(source)[1]
    model_iou = overlap(mask,(field>0).any(axis=1).T[::-1])
    if model_iou<.68:
        raise ValueError("TripoSR disagrees with the drawing. Try a cleaner crop or omit --neural")
    vertices = mesh.vertices
    width = mesh.extents[0]
    # Check that the STL is upright and matches this drawing, before alignment.
    pix = np.rint((vertices-mesh.bounds[0])*(128/max(mesh.extents))).astype(int)
    projected = np.zeros((pix[:,2].max()+5,pix[:,0].max()+5),bool)
    projected[pix[:,2]+2,pix[:,0]+2] = True
    projected = ndi.binary_closing(projected,iterations=2)
    base_iou = overlap(mask,ndi.binary_fill_holes(projected[::-1]))
    if base_iou<.78:
        raise ValueError("Use the matching upright figurine STL and original drawing")
    # Compare in millimeters. Anisotropic registration uses the posed model's
    # proportions, so a shallow neural prediction cannot collapse limb depth.
    target = surface(ndi.gaussian_filter(field,.85),width)
    target.apply_scale(mesh.extents/target.extents)
    target.apply_translation(mesh.bounds[0]-target.bounds[0])
    tree = cKDTree(target.vertices)
    distance,index = tree.query(vertices)
    normals = mesh.vertex_normals
    agreement = np.einsum("ij,ij->i",normals,target.vertex_normals[index])
    residual = np.einsum("ij,ij->i",normals,target.vertices[index]-vertices)
    limit = min(1.5,width*.024)
    confidence = np.clip((agreement-.45)/.5,0,1)*np.exp(-.5*(distance/(2.75*limit))**2)
    # Lock complete front triangles, the outline and the dimensional extrema.
    margin = np.minimum(vertices-mesh.bounds[0],mesh.bounds[1]-vertices).min(1)
    locked = margin<.01*limit
    locked[mesh.faces[mesh.face_normals[:,1]<=.02]] = True
    clearance = cKDTree(vertices[locked]).query(vertices)[0]
    taper = np.clip(np.minimum(clearance,margin)/(2*limit),0,1)
    taper = taper*taper*(3-2*taper)
    confidence[locked] = 0
    used = (confidence>.1)&(taper>.1)
    if used.sum()<.01*len(vertices):
        raise ValueError("Insufficient compatible TripoSR surface for this pose")
    values = limit*np.tanh(residual/(1.5*limit))
    # Smooth the displacement at a physical scale before mesh-edge diffusion.
    # Normalize by sample weight so silhouettes and sparsely sampled areas do
    # not attract the surface. Never smooth the sculpted mesh itself.
    spacing = max(.5*limit,max(mesh.extents)/192)
    grid = ((vertices-mesh.bounds[0])/spacing+2).T
    shape = tuple(np.ceil(grid.max(1)).astype(int)+3)
    cells = tuple(np.rint(grid).astype(int))
    def smooth(samples):
        volume = np.zeros(shape,dtype="f")
        np.add.at(volume,cells,samples)
        return ndi.map_coordinates(ndi.gaussian_filter(volume,2.),grid,order=1)
    weight = smooth(confidence)
    values = smooth(confidence*values)/np.maximum(weight,1.e-5)
    np.savez(data,vertices=vertices.astype("f"),faces=mesh.faces.astype("i"),locked=locked,
             taper=taper,limit=limit,weights=(.32*confidence)[None,:],values=values[None,:])
    def error(points):
        return float(tree.query(points[used])[0].mean())
    stats = dict(model_iou=model_iou,base_iou=base_iou,matched=int(used.sum()),
                 locked=int(locked.sum()),limit_mm=round(limit,5))
    return locked,limit,error,stats


async def refine(stl,source,field,out,printer,backend):
    import trimesh
    import workflow
    from pipeline import blender,check_mesh,copy_new
    mesh = trimesh.load_mesh(stl)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        data = Path(folder)/"input.npz"
        output = Path(folder)/"vertices.npy"
        locked,limit,error,info = register(mesh,field,source,data)
        await blender(backend,"blender_fusion.py","fuse",data=str(data),output=str(output))
        result = np.load(output,allow_pickle=False)
        shift = np.linalg.norm(result-mesh.vertices,axis=1)
        if not np.isfinite(result).all() or np.any(shift[locked]!=0) or shift.max()>limit+.0001:
            raise ValueError("Neural correction moved a locked vertex or exceeded the travel limit")
        before,after = error(mesh.vertices),error(result)
        if after>=before or shift.max()<.001:
            raise ValueError("No improvement in registered 3D fit. Keep the source STL")
        mesh.vertices = result
        candidate = Path(folder)/"candidate.stl"
        workflow.save_stls((candidate,mesh))
        checked = workflow.inspect_stl(candidate,printer)
        check_mesh(checked)
        if checked["triangles"]!=len(mesh.faces):
            raise ValueError("Neural correction changed topology")
        copy_new(candidate,out)
    info.update(source=str(stl),backend=backend,mean_distance_before_mm=round(before,6),
                mean_distance_after_mm=round(after,6),max_shift_mm=round(float(shift.max()),6),
                moved=int((shift>.001).sum()),front_shift_mm=float(shift[locked].max()))
    return dict(checked,output=str(out),method="TripoSR + Blender"),info


if __name__=="__main__":
    path,stats = infer(Path(sys.argv[1]),int(sys.argv[2]))
    print(json.dumps(dict(path=str(path),stats=stats)))
