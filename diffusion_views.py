"""Local Zero123++ six-view sampling and relative depth estimation."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from learned_photo import RUNTIME, subject
from setup_diffusion import ROOT

POSES = [(30, 20), (90, -10), (150, 20), (210, -10), (270, 20), (330, -10)]


def sample(image, seed, steps, checkpoint, guides=None):
    import torch
    from pipeline import (AutoencoderKL, CLIPImageProcessor, CLIPTextModel, CLIPTokenizer,
                          DDPMScheduler, EulerAncestralDiscreteScheduler, RefOnlyNoisedUNet,
                          UNet2DConditionModel, unscale_image, unscale_latents)
    from transformers import CLIPVisionModelWithProjection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(seed)

    def load(cls, subfolder):
        return cls.from_pretrained(str(ROOT/subfolder), torch_dtype=dtype,
                                   local_files_only=True, use_safetensors=True).eval().to(device)

    def pixels(name):
        processor = CLIPImageProcessor.from_pretrained(str(ROOT/name), local_files_only=True)
        return processor(images=image, return_tensors="pt").pixel_values.to(device, dtype)

    # Stage the encoders, denoiser and decoder separately on small GPUs.
    vae = AutoencoderKL.from_pretrained(str(ROOT/"vae"), local_files_only=True,
                                        use_safetensors=True).eval().float().to(device)
    def decode(x):
        vae.enable_tiling()
        vae.tile_sample_min_size = 384
        vae.tile_latent_min_size = 48
        grid = unscale_image(vae.to(device).decode(unscale_latents(x.float()) / vae.config.scaling_factor).sample)
        if not torch.isfinite(grid).all():
            raise ValueError("Nonfinite VAE decoding")
        pixels_out = (grid[0].permute(1, 2, 0) * .5 + .5).clamp(0, 1)
        return Image.fromarray((255*pixels_out).round().byte().cpu().numpy())

    if checkpoint.exists():
        return decode(torch.from_numpy(np.load(checkpoint, allow_pickle=False)).to(device))
    if guides is not None:
        # Encode each camera separately so the VAE never needs a 640x960 input on the GPU.
        from pipeline import scale_image, scale_latents
        encoded = []
        for tile in guides:
            data = torch.tensor(tile,device=device,dtype=torch.float32).permute(2,0,1)[None]/127.5-1
            mean = vae.encode(scale_image(data)).latent_dist.mode()
            encoded.append(scale_latents(mean*vae.config.scaling_factor))
        prior = torch.cat([torch.cat(encoded[i:i+2],3) for i in (0,2,4)],2).to(dtype)
    rgb = pixels("feature_extractor_vae").float()
    latent = vae.encode(rgb).latent_dist.sample()
    cond = torch.cat([vae.encode(torch.zeros_like(rgb)).latent_dist.sample(), latent]).to(dtype)
    if not torch.isfinite(cond).all():
        raise ValueError("Nonfinite VAE conditioning")
    vae.cpu()
    vision = CLIPVisionModelWithProjection.from_pretrained(str(ROOT/"vision_encoder"),
                local_files_only=True, use_safetensors=True).eval().float()
    embedding = vision(pixels("feature_extractor_clip").cpu().float()).image_embeds[:, None].to(device, dtype)
    del vision
    tokenizer = CLIPTokenizer.from_pretrained(str(ROOT/"tokenizer"), local_files_only=True)
    ids = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length,
                    return_tensors="pt").input_ids.to(device)
    encoder = CLIPTextModel.from_pretrained(str(ROOT/"text_encoder"), local_files_only=True,
                                            use_safetensors=True).eval().float()
    empty = encoder(ids.cpu())[0].to(device, dtype)
    del encoder
    ramp = json.loads((ROOT/"model_index.json").read_text())["ramping_coefficients"]
    context = torch.cat([empty, empty + embedding * embedding.new_tensor(ramp)[:, None]])
    if not torch.isfinite(context).all():
        raise ValueError("Nonfinite CLIP conditioning")
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        str(ROOT/"scheduler"), timestep_spacing="trailing", local_files_only=True)
    net = RefOnlyNoisedUNet(load(UNet2DConditionModel, "unet"),
                            DDPMScheduler.from_config(scheduler.config), scheduler).eval()
    if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        # On Turing mobile GPUs a half-precision convolution can return NaNs
        # even for bounded inputs. Upcast one layer at a time to conserve VRAM.
        import types
        def conv32(layer, data):
            bias = None if layer.bias is None else layer.bias.float()
            return layer._conv_forward(data.float(), layer.weight.float(), bias).to(data.dtype)
        for layer in net.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.forward = types.MethodType(conv32, layer)
    scheduler.set_timesteps(steps, device=device)
    noise = torch.randn((1, 4, 120, 80), dtype=dtype, device=device)
    start = 0
    if guides is None:
        x = noise * scheduler.init_noise_sigma
    else:
        # Image-to-image initialization on the trained six-camera grid. Preserve
        # the inferred back and the thickness that free sampling often loses.
        start = steps-guided_steps(steps)
        scheduler.set_begin_index(start)
        x = prior+noise*scheduler.sigmas[start].to(device,dtype)
    for step, t in enumerate(scheduler.timesteps[start:], 1):
        model_input = scheduler.scale_model_input(x.repeat(2, 1, 1, 1), t)
        pred = net(model_input, t, context, cross_attention_kwargs={"cond_lat": cond}).sample
        negative, positive = pred.chunk(2)
        x = scheduler.step(negative + 4*(positive-negative), t, x).prev_sample
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite diffusion step {step}")
        if step % 7 == 0 and __name__ == "__main__":
            print(f"Diffusion {step}/{steps-start}", file=sys.stderr, flush=True)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    np.save(checkpoint, x.cpu().numpy())
    return decode(x)


def relative_depth(tiles):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(str(ROOT/"depth"), local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(str(ROOT/"depth"), local_files_only=True,
                                                        use_safetensors=True).to(device).eval()
    maps = []
    for image in tiles:
        data = processor(images=image, return_tensors="pt").to(device)
        prediction = model(**data).predicted_depth
        maps.append(torch.nn.functional.interpolate(prediction[:, None], size=(320, 320),
                    mode="bicubic", align_corners=False)[0, 0].cpu().numpy())
    return np.stack(maps)


def guided_steps(steps):
    return max(1,round(steps*.22))


def camera_grid(folder):
    tiles = []
    for az,el in POSES:
        with Image.open(Path(folder)/f"guide-{az}-{el}.png") as image:
            if image.size != (320,320):
                raise ValueError("Expected six 320x320 Blender camera renders")
            rgba = image.convert("RGBA")
            tile = Image.new("RGB",rgba.size,(128,128,128))
            tile.paste(rgba,mask=rgba.getchannel("A"))
            tiles.append(np.asarray(tile))
    return np.stack(tiles)


def cache_path(source, seed, steps, guides=None):
    with open(source, "rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    mode = "full"
    if guides is not None:
        digest.update(guides.tobytes())
        mode = "guided-v1"
    return RUNTIME / "cache" / f"zero12-{mode}-{digest.hexdigest()}-{seed}-{steps}.npz"


def generate(source, seed=42, steps=28, guide_folder=None):
    if not isinstance(steps, int) or not isinstance(seed, int) or not 1 <= steps <= 100 or not 0 <= seed < 2**32:
        raise ValueError("Use 1-100 steps and an unsigned 32-bit seed")
    guides = camera_grid(guide_folder) if guide_folder else None
    path = cache_path(source, seed, steps, guides)
    if path.exists():
        return path
    if not (ROOT/"pipeline.py").exists():
        raise ValueError("Run python setup_diffusion.py first")
    sys.path[:0] = [str(ROOT/"packages"), str(RUNTIME/"packages"), str(ROOT)]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(ROOT / "hf")
    import torch
    path.parent.mkdir(exist_ok=True)
    with torch.inference_mode():
        grid = sample(subject(source), seed, steps, path.with_suffix(".npy"),guides)
        torch.cuda.empty_cache()
        tiles = [grid.crop((x, y, x+320, y+320)) for y in (0, 320, 640) for x in (0, 320)]
        depth = relative_depth(tiles)
    if not np.isfinite(depth).all() or np.any(np.ptp(depth, axis=(1,2)) == 0):
        raise ValueError("Invalid diffusion depth predictions")
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp, images=np.stack([np.asarray(t) for t in tiles]), depth=depth)
    os.replace(tmp.name, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guide-folder",type=Path,help="Use the six Blender pose renders for image-to-image sampling")
    parser.add_argument("--prepare", action="store_true", help="Also cache the TripoSR geometry")
    parser.add_argument("--samples", type=int, default=192, help="TripoSR resolution for --prepare")
    args = parser.parse_args()
    if args.prepare:
        subprocess.run([sys.executable, str(Path(__file__).with_name("learned_photo.py")),
                        str(args.source), "--samples", str(args.samples), "--multiview"],
                       check=True, stdout=subprocess.DEVNULL)
    generate(args.source, args.seed, args.steps,args.guide_folder)
    print(json.dumps(dict(cached=True, views=6, seed=args.seed, steps=args.steps)))
