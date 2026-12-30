"""Offline TripoSR inference. Only the compact report crosses the Blender bridge."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

RUNTIME = Path(__file__).resolve().parent / ".photo-runtime"


def subject(source):
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    alpha = im.getchannel("A")
    if alpha.getextrema()[0] >= 128:
        import onnxruntime as ort
        weights = RUNTIME / "u2net.onnx"
        if not weights.exists():
            weights = Path.home() / ".u2net" / "u2net.onnx"
        rgb = np.asarray(im.convert("RGB").resize((320, 320)), dtype=np.float32)
        rgb /= max(float(rgb.max()), 1)
        rgb = (rgb - [.485, .456, .406]) / [.229, .224, .225]
        net = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
        scores = net.run([net.get_outputs()[0].name],
                         {net.get_inputs()[0].name: rgb.transpose(2, 0, 1)[None].astype("f")})[0][0, 0]
        alpha = Image.fromarray(np.uint8(255 * scores.clip(0, 1))).resize(im.size)
    box = alpha.point(lambda a: 255 if a > 100 else 0).getbbox()
    if not box:
        raise ValueError("No clear subject detected. Try a tighter crop or transparent PNG")
    cutout = im.crop(box)
    cutout.putalpha(alpha.crop(box))
    size = int(max(cutout.size) / .85)
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(cutout, ((size-cutout.width)//2, (size-cutout.height)//2), cutout)
    return canvas.resize((512, 512), Image.Resampling.LANCZOS)


def predict(image, samples, *, staged=False, stats=None, force_cpu=False):
    sys.path[:0] = [str(RUNTIME / "packages"), str(RUNTIME)]
    import torch
    from tsr.system import TSR
    device = "cuda" if not force_cpu and torch.cuda.is_available() else "cpu"
    if staged and device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    model = TSR.from_pretrained(str(RUNTIME), "config.yaml", "model.ckpt").eval()
    if device == "cuda":
        model.half()
    with torch.inference_mode():
        if staged:
            # Only one major TripoSR module lives on the GPU at a time.
            pixels = model.image_processor([image],model.cfg.cond_image_size)
            pixels = pixels.permute(0,3,1,2).to(device=device,dtype=next(model.parameters()).dtype)
            features = model.image_tokenizer.to(device)(pixels).transpose(1,2)
            del model.image_tokenizer,pixels
            tokens = model.tokenizer(1).to(device)
            tokens = model.backbone.to(device)(tokens,encoder_hidden_states=features)
            del model.backbone,features
            scene = model.post_processor.to(device)(model.tokenizer.detokenize(tokens))[0].float()
            del tokens
        else:
            model.to(device)
            scene = model([image], device=device)[0].float()
        renderer, decoder = model.renderer, model.decoder.float()
        del model
        if staged:
            decoder.to(device)
            renderer.to(device)
            if device=="cuda":
                torch.cuda.empty_cache()
        # Sample native XYZ in slabs. Keep the density decoder in float32.
        axis = torch.linspace(-renderer.cfg.radius, renderer.cfg.radius, samples, device=device)
        density = np.empty((samples,)*3, np.float32)
        luminance = np.empty_like(density)
        step = max(1, (32768 if staged else 65536) // samples**2)
        for i in range(0, samples, step):
            xyz = torch.stack(torch.meshgrid(axis[i:i+step], axis, axis, indexing="ij"), dim=-1)
            result = renderer.query_triplane(decoder, xyz, scene)
            # Use log density to preserve precision around the native isosurface.
            density[i:i+step] = (result["density"][..., 0] + renderer.cfg.density_bias).cpu().numpy()
            luminance[i:i+step] = result["color"].mean(dim=-1).cpu().numpy()
    if stats is not None:
        stats.update(device=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                     peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1) if device=="cuda" else 0,
                     peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,1) if device=="cuda" else 0,
                     precision="fp16/fp32" if device=="cuda" else "fp32")
    if not np.isfinite(density).all() or not np.isfinite(luminance).all():
        raise ValueError("Nonfinite model predictions")
    return density, luminance


def fields(source, samples, mirror=False):
    if not 48 <= samples <= 384:
        raise ValueError("Learned mode needs 48-384 samples")
    if not (RUNTIME / "model.ckpt").is_file():
        raise ValueError("Install the local model with python setup_photo.py")
    with open(source, "rb") as file:
        key = hashlib.file_digest(file, "sha256").hexdigest()
    cache = RUNTIME / "cache"
    cache.mkdir(exist_ok=True)
    variant = "mirror" if mirror else "v1"
    path = cache / f"{variant}-{key}-{samples}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return data["density"], data["light"]
    image = subject(source)
    density, light = predict(ImageOps.mirror(image) if mirror else image, samples)
    if mirror:
        # The native camera points along -X and horizontal image coordinates are Y.
        density, light = density[:, ::-1].copy(), light[:, ::-1].copy()
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
        np.savez(temp, density=density, light=light)
    os.replace(temp.name, path)
    return density, light


def reconstruct_photo(source, width, samples, thickness, detail):
    from reconstruction import surface

    if not 0 <= detail <= 1:
        raise ValueError("Detail strength must be between 0 and 1")
    density, light = fields(source, samples)
    density -= np.float32(np.log(25))
    if detail:
        # Emphasize local variation on the *3D* predicted surface. Limit the
        # displacement to one grid cell even at sharp pigment transitions.
        contrast = light - ndi.gaussian_filter(light, max(1, samples/80))
        gradient = np.zeros_like(density)
        for axis in range(3):
            gradient += np.gradient(density, axis=axis)**2
        density += detail * np.tanh(contrast * 12) * np.sqrt(gradient)
        del gradient, contrast
    count = clean_density(density)
    # Native camera looks down -X. Rotate to workflow front (-Y), Z up.
    mesh = surface(density[::-1].transpose(1, 0, 2), width, thickness)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Invalid learned mesh. Try another resolution or reduce detail")
    return mesh, dict(method="TripoSR", views=1, hidden_geometry="inferred",
                      detail=detail, discarded_components=count-1)


def clean_density(density):
    """Drop isolated predictions and seal enclosed voids, keeping open tunnels."""
    labels, count = ndi.label(density > 0)
    if not count:
        raise ValueError("No solid predicted. Try a clearer photo or transparent cutout")
    sizes = np.bincount(labels.ravel())[1:]
    main = sizes.argmax() + 1
    inside = labels == main
    if any(np.take(inside, (0, -1), axis=i).any() for i in range(3)):
        raise ValueError("Prediction reaches volume boundary. Check subject framing")
    density[(labels > 0) & ~inside] = -1
    density[ndi.binary_fill_holes(inside) & ~inside] = 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute an offline photo reconstruction for Blender")
    parser.add_argument("source", type=Path)
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--multiview", action="store_true", help="Cache the mirrored prediction too")
    args = parser.parse_args()
    fields(args.source, args.samples)
    if args.multiview:
        fields(args.source, args.samples, mirror=True)
    print('{"cached":true}')
