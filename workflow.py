"""Local relief generation, single and multiview reconstruction and STL preflight in mm."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import trimesh

BEDS = {"saturn": (218.88, 122.88, 260), "kobra": (250, 250, 260)}


def cutout(mask, heights, width, height, z):
    """Extrude only the foreground, including vertical outer and hole walls."""
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes
    if not mask.any():
        raise ValueError("No foreground. Check transparency or --threshold")
    # Two identical layers give a vertical rim. Snap both cap rings to
    # their cap and interpolate heights using only foreground samples.
    layers = np.pad(np.stack([mask, mask]), 1)
    points, faces, _, _ = marching_cubes(layers, .5, allow_degenerate=False)
    layer, row, col = points.T
    coords = (row - 1, col - 1)
    def sample(values):
        return map_coordinates(values, coords, order=1, mode="nearest")
    top = sample(heights * mask) / sample(mask.astype(float))
    vertices = np.column_stack(((col - .5) * (width / mask.shape[1]),
                                (row - .5) * (height / mask.shape[0]),
                                z + (layer > 1) * top))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def relief(source, width, base, depth, samples, mode, separate=False, *,
           platform=None, threshold=None):
    platform = platform or ("separate" if separate else "fused")
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        gray = bg.convert("L")
        ratio = gray.height / gray.width
        cols = max(2, round(samples / max(1, ratio)))
        rows = max(2, round(samples * min(1, ratio)))
        pixels = np.asarray(gray.resize((cols, rows), Image.Resampling.LANCZOS))
        if platform != "fused":
            # Avoid Lanczos ringing, which can produce detached specks near outlines.
            alpha = np.asarray(im.getchannel("A").resize((cols, rows), Image.Resampling.BILINEAR))[::-1]
            gray_mask = np.asarray(gray.resize((cols, rows), Image.Resampling.BILINEAR))[::-1]
    dark = 1 - pixels[::-1].astype(float) / 255
    if mode == "logo":
        dark = pixels[::-1] < (threshold or 128)
    if platform != "fused":
        from scipy.ndimage import binary_fill_holes
        if alpha.min() < 128:
            mask = alpha >= 128
        elif mode == "logo":
            mask = gray_mask < (threshold or 128)
        else:
            # Exclude exterior white while retaining enclosed white features.
            mask = binary_fill_holes(gray_mask < (threshold or 245))
        floor = min(.6, depth)
        heights = np.full(mask.shape, depth) if mode == "logo" else floor + (depth-floor)*dark
        obj = cutout(mask, heights, width, width * ratio, base if platform == "separate" else 0)
        if platform == "none":
            return obj
        plate = trimesh.creation.box((width, width * ratio, base))
        plate.apply_translation((width/2, width*ratio/2, base/2))
        return obj, plate
    x, y = np.meshgrid(np.linspace(0, width, cols), np.linspace(0, width * ratio, rows))
    top = np.column_stack((x.ravel(), y.ravel(), base + depth * dark.ravel()))
    bottom = top.copy()
    bottom[:, 2] = 0
    n = len(top)
    grid = np.arange(n).reshape(rows, cols)
    a = grid[:-1, :-1].ravel()
    b = a + cols
    cap = np.vstack((np.c_[a, a+1, b], np.c_[a+1, b+1, b]))
    ring = np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))
    nxt = np.roll(ring, -1)
    faces = np.vstack((cap, cap[:, ::-1]+n, np.c_[ring, ring+n, nxt],
                       np.c_[nxt, ring+n, nxt+n]))
    return trimesh.Trimesh(np.vstack((top, bottom)), faces, process=False)


def parser(description=__doc__, extra_modes=()):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("source", type=Path)
    p.add_argument("--printer", choices=BEDS, required=True)
    p.add_argument("--mode", choices=["photo", "logo", "single", "reconstruct", "inspect", *extra_modes], default="photo")
    p.add_argument("--shape", choices=["auto", "revolve", "inflate", "learned"], help="Single-image shape prior")
    p.add_argument("--detail", type=float, help="Learned texture displacement strength, 0-1 (default .45)")
    p.add_argument("--thickness", type=float, help="Single-image overall Y depth in mm")
    p.add_argument("--right", type=Path, help="Right side silhouette for a front image")
    p.add_argument("--top", type=Path, help="Optional top silhouette")
    p.add_argument("--threshold", type=int, help="Cutoff 1-255 (photo cutout 245, others 128)")
    p.add_argument("--width", type=float, default=100)
    p.add_argument("--base", "--platform-height", type=float, default=2)
    p.add_argument("--depth", type=float, default=2)
    p.add_argument("--samples", type=int, help="Longest grid dimension (single/reconstruct 192, relief 384)")
    p.add_argument("--out", type=Path)
    p.add_argument("--platform", choices=["fused", "separate", "none"],
                   help="Relief backing (default fused). Full objects use none.")
    return p


def execute(args):
    details = {}
    if args.mode not in ("photo", "logo") and args.platform not in (None, "none"):
        raise ValueError("Backing platforms require --mode photo or logo")
    if args.threshold is not None and not 1 <= args.threshold <= 255:
        raise ValueError("Use --threshold 1-255")
    if args.mode != "single" and (args.shape or args.thickness is not None or args.detail is not None):
        raise ValueError("--shape, --detail and --thickness require --mode single")
    if args.mode != "reconstruct" and (args.right or args.top):
        raise ValueError("--right and --top require --mode reconstruct")
    if args.mode == "inspect":
        if args.out or args.source.suffix.lower() != ".stl":
            raise ValueError("inspect requires an STL and no --out")
        return inspect_stl(args.source, args.printer)
    elif args.mode in ("reconstruct", "single"):
        samples = 192 if args.samples is None else args.samples
        if not 16 <= samples <= 384 or not 0 < args.width <= 10000:
            raise ValueError("Use 16-384 samples and width in (0, 10000] mm")
        if args.mode == "single":
            from single_image import infer
            mesh, details = infer(args.source, args.width, samples, args.threshold or 128,
                                  args.shape or "auto", args.thickness, args.detail)
        else:
            from reconstruction import reconstruct
            mesh, details = reconstruct(args.source, args.right, args.top, args.width,
                                        samples, args.threshold or 128)
    else:
        if args.samples is None:
            args.samples = 384
        if not 2 <= args.samples <= 1024 or not all(
                0 < v <= 10000 for v in (args.width, args.base, args.depth)):
            raise ValueError("Use positive dimensions up to 10000 mm and 2 to 1024 samples")
        mesh = relief(args.source, args.width, args.base, args.depth, args.samples, args.mode,
                      platform=args.platform, threshold=args.threshold)
    out = args.out or args.source.with_suffix(".stl")
    if not isinstance(mesh, tuple):
        return preflight(mesh, args.printer, details, out)
    obj, plate = mesh
    plate_out = out.with_name(out.stem + "-platform.stl")
    report = preflight(obj, args.printer, details, None)
    backing = preflight(plate, args.printer, {}, None)
    report["platform_size_mm"] = backing["size_mm"]
    report["fits_xyz"] &= backing["fits_xyz"]
    report["volume_ok"] &= backing["volume_ok"]
    if report["fits_xyz"] and report["volume_ok"]:
        save_stls((out, obj), (plate_out, plate))
        report.update(output=str(out), platform=str(plate_out))
    return report


def main():
    p = parser()
    try:
        report = execute(p.parse_args())
    except (ValueError, TypeError, OSError, RuntimeError, EOFError) as exc:
        p.error(str(exc))
    print(json.dumps(report))
    return 0 if report["fits_xyz"] and report["volume_ok"] else 1


def save_stls(*items):
    for path, _ in items:
        if path.suffix.lower() != ".stl":
            raise ValueError("Output must end in .stl")
        if path.exists():
            raise FileExistsError(f"Already exists: {path}. Choose a new --out")
    created = []
    try:
        for path, mesh in items:
            with path.open("xb") as stream:
                created.append(path)
                stream.write(mesh.export(file_type="stl"))
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def inspect_stl(path, printer):
    mesh = trimesh.load_mesh(path)
    report = preflight(mesh, printer, {}, None)
    report.update(shells=int(mesh.body_count), degenerate_faces=int((mesh.area_faces <= 0).sum()),
                  winding_consistent=bool(mesh.is_winding_consistent))
    return report


def preflight(mesh, printer, details, out):
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("Empty or invalid mesh")
    fits = bool(np.all(mesh.extents <= np.array(BEDS[printer]) + 1e-5))
    report = dict(printer=printer, size_mm=mesh.extents.round(3).tolist(),
                  fits_xyz=fits, triangles=len(mesh.faces), watertight=bool(mesh.is_watertight),
                  volume_ok=bool(mesh.is_volume), **details)
    if out is not None and fits and mesh.is_volume:
        save_stls((out, mesh))
        report["output"] = str(out)
    return report


if __name__ == "__main__":
    raise SystemExit(main())
