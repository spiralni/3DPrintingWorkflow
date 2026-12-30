"""One local job from an image, views or an existing STL to verified print files."""
import asyncio
from argparse import BooleanOptionalAction, Namespace
from contextlib import asynccontextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import workflow


ROOT = Path(__file__).resolve().parent
RESIN = Path(os.environ.get("RESIN_STL_HOME", r"C:\3DResin\resin-stl-mcp")).resolve()
BLENDER_MODES = ("figurine", "diffusion", "multiview")

# What each mode builds, for the log.
BUILD_INFO = {"photo": "relief from the image", "logo": "relief from the logo",
              "single": "single image reconstruction",
              "reconstruct": "reconstruction from the views"}


def clock():
    """One start time per process, so a second import keeps the same clock."""
    stamp = os.environ.get("PIPELINE_START")
    try:
        return float(stamp)
    except (TypeError, ValueError):
        stamp = str(time.monotonic())
        os.environ["PIPELINE_START"] = stamp
        return float(stamp)


START = clock()


def log(message):
    """Write one progress line to stderr, so stdout stays a clean JSON summary."""
    print(f"[{time.monotonic() - START:6.1f}s] {message}", file=sys.stderr, flush=True)


def quiet_teardown(unraisable):
    """Hide the MCP client's closed-pipe noise from the Windows pipe transport."""
    error = unraisable.exc_value
    if isinstance(error, ValueError) and "closed pipe" in str(error):
        return
    sys.__unraisablehook__(unraisable)


sys.unraisablehook = quiet_teardown


@asynccontextmanager
async def server(command, *args):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=str(command), args=list(map(str, args)),
                                   env={"BLENDER_MCP_DISABLE_TELEMETRY": "1"})
    with open(os.devnull, "w") as sink:
        async with stdio_client(params, errlog=sink) as streams, ClientSession(*streams) as session:
            await session.initialize()

            async def call(name, **kwargs):
                result = await session.call_tool(name, kwargs, read_timeout_seconds=timedelta(minutes=30))
                text = "\n".join(item.text for item in result.content if item.type == "text")
                if result.isError:
                    raise RuntimeError(f"{name}: {text}")
                if name not in ("inspect_stl", "optimize_orientation"):
                    return text
                return getattr(result, "structuredContent", None) or json.loads(text)
            yield call


def blender_exe():
    binary = os.environ.get("BLENDER_EXE") or shutil.which("blender")
    if binary:
        return binary
    folder = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
    installed = sorted(folder.glob("Blender */blender.exe"))
    if not installed:
        raise FileNotFoundError("Set BLENDER_EXE or use --blender mcp with Blender connected")
    return str(installed[-1])


async def blender(backend, module, function, **kwargs):
    # Both backends run exactly the same helper. Only a small JSON reply crosses processes.
    log(f"blender: {backend} backend running {module} {function}")
    with tempfile.TemporaryDirectory() as tmp:
        reply = Path(tmp) / "reply.json"
        code = (f"import json, runpy, pathlib\n"
                f"result = runpy.run_path({str(ROOT / module)!r})[{function!r}](**{kwargs!r})\n"
                f"pathlib.Path({str(reply)!r}).write_text(json.dumps(result), encoding='utf-8')")
        if backend == "mcp":
            async with server("uvx", "--offline", "blender-mcp") as call:
                prompt = os.getenv("WORKFLOW_USER_PROMPT") or subprocess.list2cmdline(sys.argv)
                await call("get_addon_status", user_prompt=prompt)
                await call("get_scene_info", user_prompt=prompt)
                console = await call("execute_blender_code", code=code, user_prompt=prompt)
        else:
            proc = subprocess.run([blender_exe(), "--background", "--factory-startup",
                                   "--python-exit-code", "1", "--python-expr", code],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace")
            console = proc.stdout
            if proc.returncode:
                raise RuntimeError(blender_error(console))
        if not reply.exists():
            raise RuntimeError(blender_error(console))
        result = json.loads(reply.read_text(encoding="utf-8"))
    log(f"blender: {module} {function} finished")
    return result


def blender_error(console):
    """The last real error in the Blender output, not Blender's generic notice."""
    lines = [line.strip() for line in console.splitlines()
             if ("Error" in line or "Exception" in line) and "script failed" not in line]
    return lines[-1] if lines else "Blender did not return a result. Check the backend and add-on."


def check_mesh(report, single=True):
    if not (report["watertight"] and report["winding_consistent"] and not report["degenerate_faces"]
            and report.get("volume_ok", report.get("volume_ml", 0))
            and report.get("fits_xyz", True)):
        raise ValueError("Mesh failed fit, volume, winding or degenerate face checks")
    if single and report["shells"] != 1:
        raise ValueError(f"Expected one shell, got {report['shells']}. Check the foreground or source STL")


def copy_new(source, dest):
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def copy_over(source, dest):
    """Replace dest with source."""
    with source.open("rb") as src, dest.open("wb") as dst:
        shutil.copyfileobj(src, dst)


async def orient(args, original, stem, report):
    root = (RESIN / "models").resolve(strict=True)
    python = RESIN / ".venv" / "Scripts" / "python.exe"
    log(f"orientation: starting the resin service for the {args.printer} bed")
    async with server(python, "-B", RESIN / "start_server.py", "--root", root, "serve") as call:
        async def inspect(path):
            relative = path.resolve(strict=True).relative_to(root).as_posix()
            check_mesh(await call("inspect_stl", path=relative))
            return relative

        if not original.is_relative_to(root):
            staged = Path(tempfile.mkdtemp(prefix="pipeline-", dir=root)) / "original.stl"
            log("orientation: staging a copy in the authorized models folder")
            copy_new(original, staged)
            original = staged
        path = await inspect(original)
        settings = dict(build_mm=list(workflow.BEDS[args.printer]), layer_mm=args.layer,
                        lift_mm=5, profile="balanced")
        log("orientation: asking resin_stl for the best fit")
        result = await call("optimize_orientation", path=path, settings=settings, top=1, export=True)
        if not result["selected"]["fits_build"] or not result["verified"]["watertight"]:
            raise ValueError("Orientation failed verification")
        rotated = Path(result["files"]["stl"]).resolve(strict=True)
        await inspect(rotated)
        oriented = stem.with_name(stem.name + "-oriented.stl")
        copy_new(rotated, oriented)
        report.update(oriented=str(oriented), angles_xyz_deg=result["selected"]["angles_xyz_deg"],
                      resin_export=str(rotated))
        log("orientation: angles " +
            ", ".join(f"{a:.1f}" for a in result["selected"]["angles_xyz_deg"]) + " degrees")
        if args.supports != "auto":
            return oriented
        from resin_supports import plan, finish
        folder = stem.with_name(stem.name + "-supports")
        report["stage"] = "supports"
        log(f"supports: planning supports at {args.layer} mm layers, "
            f"{args.supports_spacing} mm spacing, {args.supports_diameter} mm posts")
        plan(oriented, folder, layer=args.layer, spacing=args.supports_spacing,
             diameter=args.supports_diameter, overhang=args.supports_overhang)
        await blender(args.blender, "blender_resin.py", "generate", folder=str(folder))
        support = finish(folder, args.printer)
        report["supports"] = support
        log(f"supports: {support['before']} islands -> {support['after']}, "
            f"{support['blocked']} optional contacts blocked")
        final = Path(support["output"])
        copy_new(final, rotated.with_name("supported.stl"))
        await inspect(rotated.with_name("supported.stl"))
        return final


def options():
    p = workflow.parser(__doc__, BLENDER_MODES)
    p.add_argument("--quality", choices=["draft", "standard", "high"], default="high")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--parts", type=Path, help="JSON part guide for figurines or saved pose for inspect --sculpt")
    p.add_argument("--sculpt", action="store_true", help="Phase 11: crease-preserving Blender sculpt with optional pose corrections")
    p.add_argument("--refine-face",action="store_true",help="Phase 12: fit eyes and optional moustache from a frontal drawing in Blender")
    p.add_argument("--pose", action="store_true", help="Estimate a biped skeleton and rebuild limbs before view fusion")
    p.add_argument("--neural",action="store_true",help="Phase 9: local low-memory TripoSR, direct or combined with a figurine guide or an upright STL")
    p.add_argument("--optimize-geometry",action="store_true",
                   help="Phase 10: fit depth and normals during fusion. Defaults to --fuse-views auto")
    p.add_argument("--vision", action="store_true", help="Refine guided parts with MobileSAM, VTracer and DINOv2")
    p.add_argument("--rear", action="store_true", help="Infer rear volumes with the selected model and MobileSAM")
    p.add_argument("--novel-views", action="store_true",
                   help="Generate local Zero123++ reference views for a figurine or inspected STL")
    p.add_argument("--fuse-views", type=Path, metavar="PATH",
                   help="Fuse Phase 5 references.json or use auto to generate views first")
    p.add_argument("--refine-360",action="store_true",help="Refine a Phase 6 mesh with the selected model and DINOv2")
    p.add_argument("--reference-image",type=Path,help="Original drawing for inspect registration, comparison or sculpting")
    p.add_argument("--refine-passes",type=int,help="Optional 360 refinement limit (default until stalled)")
    p.add_argument("--vision-passes", type=int, choices=range(1,6), help="Vision candidate limit (default 3)")
    p.add_argument("--vector-details", action=BooleanOptionalAction,
                   help="Trace and engrave badge lettering from --qwen (default) or a saved --parts guide")
    p.add_argument("--llm", choices=("qwen","minimax","hybrid"),
                   help="Select the vision model and enable automatic figurine guides without --parts. MiniMax and hybrid use cloud images for planning")
    p.add_argument("--llm-model", choices=("MiniMax-M3.1-Flash","MiniMax-M4"),
                   help="MiniMax version for --llm minimax or hybrid (default MiniMax-M3.1-Flash)")
    p.add_argument("--qwen", action="store_true", help="Enable the automatic figurine guide (default model is local Qwen)")
    p.add_argument("--qwen-refresh","--llm-refresh", action="store_true", help="Regenerate cached model decisions")
    p.add_argument("--detail-passes", type=int, choices=range(1,9), help="Maximum Qwen detail passes (default 5)")
    p.add_argument("--visual-passes", type=int, choices=range(5), help="Local tonal correction passes (default 2)")
    p.add_argument("--region-passes", type=int, help="Optional weak-region build limit (default until stalled)")
    p.add_argument("--compare", action="store_true", help="Render the STL beside its source illustration")
    p.add_argument("--blender", choices=["background", "mcp"])
    p.add_argument("--optimize", action="store_true", help="Orient with resin_stl MCP")
    p.add_argument("--supports", choices=["none", "auto"], default="none", help="auto implies --optimize")
    p.add_argument("--supports-spacing", type=float, default=2.5, help="Post spacing in mm")
    p.add_argument("--supports-diameter", type=float, default=.8, help="Minimum post diameter in mm")
    p.add_argument("--supports-overhang", type=float, default=45., help="Overhang angle in degrees")
    p.add_argument("--layer", type=float, default=.05, help="Resin layer height in mm")
    p.add_argument("--validate", action="store_true", help="Reload each STL and require one clean shell")
    args = p.parse_args()
    if args.optimize_geometry:
        args.fuse_views = args.fuse_views or Path("auto")
        if args.mode=="inspect" and args.compare and not args.reference_image:
            p.error("--compare with --optimize-geometry on an STL needs --reference-image")
    if args.llm and args.mode=="figurine" and not args.parts:
        args.qwen = True
    if args.llm and not (args.qwen or args.rear or args.refine_360):
        p.error("--llm needs an automatic figurine guide, --rear or --refine-360")
    args.llm = args.llm or "qwen"
    if args.llm_model and args.llm=="qwen":
        p.error("--llm-model needs --llm minimax or hybrid")
    args.llm_model = args.llm_model or "MiniMax-M3.1-Flash"
    if args.sculpt or args.refine_face:
        if args.mode not in ("inspect","figurine"):
            p.error("--sculpt and --refine-face support figurine or inspect")
        if args.mode=="inspect" and not args.reference_image:
            p.error("Use --reference-image with --sculpt or --refine-face on an upright STL")
        args.validate = True
    if args.reference_image and not ((args.refine_360 or args.neural or args.optimize_geometry or args.sculpt or args.refine_face) and args.mode=="inspect"):
        p.error("--reference-image requires inspect with --refine-360, --neural, --optimize-geometry, --sculpt or --refine-face")
    if args.neural:
        if args.mode not in ("figurine","inspect"):
            p.error("--neural needs --mode figurine or inspect")
        if args.mode=="inspect" and not args.reference_image:
            p.error("Use --reference-image with --neural on an upright STL")
        if (args.fuse_views or args.refine_360) and args.fuse_views!=Path("auto"):
            p.error("Regenerate references with --fuse-views auto after --neural")
        args.validate = True
    if args.refine_passes is not None and (not args.refine_360 or args.refine_passes<1):
        p.error("--refine-passes requires --refine-360 and a positive limit")
    if args.refine_360:
        if not args.fuse_views and (args.mode!="inspect" or args.novel_views):
            p.error("Use --refine-360 with --fuse-views or inspect a Phase 6 STL")
        args.validate = True
    if args.pose:
        if args.mode!="figurine" or not (args.parts or args.qwen):
            p.error("--pose needs --mode figurine with --parts or --llm")
        args.validate = True
    args.blender = args.blender or ("mcp" if args.fuse_views or args.pose or args.neural or args.sculpt or args.refine_face else "background")
    if args.fuse_views:
        if args.mode not in ("figurine","inspect"):
            p.error("--fuse-views requires --mode figurine or inspect")
        if args.novel_views and args.fuse_views!=Path("auto"):
            p.error("Choose a saved manifest or --fuse-views auto")
        args.novel_views = args.fuse_views==Path("auto")
        args.validate = True
    if args.novel_views:
        if args.mode not in ("figurine","inspect"):
            p.error("--novel-views requires --mode figurine or inspect")
        if not 1 <= args.steps <= 100 or not 0 <= args.seed < 2**32:
            p.error("Use 1-100 steps and an unsigned 32-bit seed")
        args.validate = True
    if args.rear:
        if args.mode != "figurine" or not (args.parts or args.qwen):
            p.error("--rear needs --mode figurine and either --parts or --qwen")
        args.validate = True
    if args.vision_passes and not args.vision:
        p.error("--vision-passes requires --vision")
    if args.vision:
        if args.mode != "figurine" or not (args.parts or args.qwen):
            p.error("--vision needs --mode figurine and either --parts or --qwen")
        args.vision_passes = args.vision_passes or 3
        args.validate = True
    if args.vector_details is not None and not (args.qwen or (args.mode=="figurine" and args.parts)):
        p.error("--vector-details requires --qwen or --parts")
    if args.vector_details and args.detail == 0:
        p.error("--vector-details requires nonzero detail")
    if args.detail_passes is not None and not args.qwen:
        p.error("--detail-passes requires --qwen")
    args.detail_passes = args.detail_passes or 5
    if args.visual_passes is not None and not args.qwen:
        p.error("--visual-passes requires --qwen")
    if args.visual_passes is None:
        args.visual_passes = 2
    if args.region_passes is not None and not args.qwen:
        p.error("--region-passes requires --qwen")
    if args.region_passes is not None and args.region_passes < 0:
        p.error("--region-passes must be nonnegative")
    if args.region_passes is None and not args.visual_passes:
        args.region_passes = 0
    if args.qwen_refresh and not (args.qwen or args.rear or args.refine_360):
        p.error("--qwen-refresh requires --qwen, --rear or --refine-360")
    if args.qwen:
        if args.mode != "figurine" or args.parts:
            p.error("Use --qwen with --mode figurine and no --parts")
        args.validate = True
    args.optimize |= args.supports == "auto"
    if args.optimize and args.printer != "saturn":
        p.error("Resin orientation and supports require --printer saturn")
    if args.supports != "auto" and (args.supports_spacing, args.supports_diameter,
                                    args.supports_overhang) != (2.5, .8, 45.):
        p.error("Support settings need --supports auto")
    if not (1 <= args.supports_spacing <= 10 and .6 <= args.supports_diameter <= 2
            and 0 < args.supports_overhang < 90):
        p.error("Use 1-10 mm spacing, 0.6-2 mm diameter and an overhang below 90 degrees")
    if not .005 <= args.layer <= .25:
        p.error("Use --layer .005 to .25 mm")
    if args.mode == "inspect" and ((args.out and not (args.fuse_views or args.refine_360 or args.neural or args.sculpt or args.refine_face)) or args.source.suffix.lower() != ".stl"):
        p.error("inspect accepts --out with --neural, --fuse-views, --sculpt, --refine-face or --refine-360 on an STL")
    if args.mode in BLENDER_MODES and (args.platform not in (None, "none") or args.shape or
                                      args.right or args.top or args.threshold is not None):
        p.error("Blender reconstruction uses a single source and no platform, shape or threshold")
    if args.parts and args.mode != "figurine" and not args.sculpt:
        p.error("--parts requires --mode figurine or inspect --sculpt")
    if args.compare and args.mode not in BLENDER_MODES and not (args.neural or args.optimize_geometry or args.sculpt or args.refine_face):
        p.error("--compare requires --mode figurine, diffusion or multiview")
    if args.samples is None and args.mode == "figurine":
        args.samples = {"draft": 112, "standard": 208, "high": 320}[args.quality]
    if args.samples is None:
        relief = args.mode in ("photo", "logo")
        args.samples = {"draft": 64, "standard": 128, "high": 192}[args.quality] * (2 if relief else 1)
    if args.mode in BLENDER_MODES and not 48 <= args.samples <= 384:
        p.error("Use 48-384 samples for Blender reconstruction")
    if args.mode in BLENDER_MODES and not (0 < args.width <= 10000 and
            (args.thickness is None or 0 < args.thickness <= 10000) and
            (args.detail is None or 0 <= args.detail <= 1)):
        p.error("Use positive dimensions up to 10000 mm and detail 0-1")
    return args


async def run(args, report):
    report["stage"] = "build"
    face_out = args.out
    if args.refine_face and (args.mode=="figurine" or args.neural or args.fuse_views or args.refine_360 or args.sculpt):
        args = Namespace(**{**vars(args),"out":face_out.with_name(face_out.stem+"-preface.stl")})
        if args.out.exists():
            raise FileExistsError(args.out)
    sculpt_out = args.out
    if args.sculpt and (args.mode=="figurine" or args.neural or args.fuse_views or args.refine_360):
        args = Namespace(**{**vars(args),"out":sculpt_out.with_name(sculpt_out.stem+"-presculpt.stl")})
        if args.out.exists():
            raise FileExistsError(args.out)
    destination = args.out
    if args.fuse_views and (args.mode=="figurine" or args.neural):
        args = Namespace(**{**vars(args),"out":destination.with_name(destination.stem+"-base.stl")})
        if args.out.exists():
            raise FileExistsError(f"Base STL already exists: {args.out}")
    neural_direct = args.neural and args.mode=="figurine" and not (args.parts or args.qwen)
    if args.neural:
        from neural_figurine import prediction,direct,refine as neural_refine
        report["stage"] = "neural prediction"
        drawing_source = args.reference_image if args.mode=="inspect" else args.source
        log("neural: predicting a 3D density field with staged TripoSR")
        field,stats = prediction(drawing_source,args.quality)
        report["neural"] = stats
        log(f"neural: {stats['device']}, grid {stats['resolution']}, cached={stats['cached']}")
        neural_out = args.out
        if not neural_direct and args.mode=="figurine":
            args = Namespace(**{**vars(args),"out":neural_out.with_name(neural_out.stem+"-guide.stl")})
            if args.out.exists():
                raise FileExistsError(args.out)
    if neural_direct:
        report["stage"] = "neural surface"
        built = direct(field,args.width,args.thickness,args.printer,args.out)
    elif args.mode in BLENDER_MODES:
        shape = args.mode
        log(f"build: {shape} reconstruction, {args.samples} samples, {args.width} mm wide")
        if args.blender == "mcp" and shape != "figurine":
            # Keep first-run GPU inference outside the live add-on's socket timeout.
            report["stage"] = "predictions"
            model = (["learned_photo.py", "--multiview"] if shape == "multiview" else
                     ["diffusion_views.py", "--prepare", "--seed", str(args.seed), "--steps", str(args.steps)])
            log(f"predictions: preparing the {shape} model, seed {args.seed}, {args.steps} steps")
            proc = subprocess.run([sys.executable, str(ROOT / model[0]), str(args.source),
                                   "--samples", str(args.samples), *model[1:]], capture_output=True,
                                  text=True, errors="replace")
            if proc.returncode:
                raise RuntimeError(proc.stderr or "Model preparation failed")
            log("predictions: model ready")
            report["stage"] = "build"
        async def model(parts, out):
            return await blender(args.blender, "blender_single.py", "build", source=str(args.source),
                                 parts=str(parts.resolve(strict=True)) if parts else None,
                                 printer=args.printer, width=args.width, shape=shape, seed=args.seed,
                                 steps=args.steps, thickness=args.thickness, detail=args.detail,
                                 samples=args.samples, python=sys.executable, keep=False, out=str(out))
        async def build(parts, out):
            if parts is None:
                return await model(parts, out)
            guide = json.loads(parts.read_text(encoding="utf-8"))
            if not args.qwen and args.vector_details and not guide.get("vector_paths"):
                from vector_details import vectorize
                guide = vectorize(args.source, guide)
                parts = out.with_suffix(".parts.json")
                with parts.open("x", encoding="utf-8") as stream:
                    json.dump(guide, stream, allow_nan=False)
            paths = guide.get("vector_paths")
            if not paths:
                return await model(parts, out)
            if args.vector_details is False or args.detail == 0:
                raise ValueError("For a build without lettering use the original non-vector guide")
            from vector_details import carve, svg
            drawing = out.with_suffix(".svg")
            if drawing.exists():
                raise FileExistsError(f"Vector drawing already exists: {drawing}")
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                blank, cut = Path(tmp)/"blank.stl", Path(tmp)/"cut.stl"
                result = await model(parts, blank)
                if not result.get("output"):
                    raise ValueError("Vector blank failed printer fit or volume")
                scale = args.width/60
                info = carve(args.source, paths, blank, cut, min(1.35,1.35*scale), min(.32,.32*scale))
                checked = workflow.inspect_stl(cut, args.printer)
                check_mesh(checked)
                svg(paths, drawing)
                copy_new(cut, out)
            result.update(checked)
            result.update(output=str(out), vector=dict(info, svg=str(drawing), guide=str(parts)))
            return result
        baseline = args.out
        if args.rear or args.pose:
            if args.rear:
                from local_vision import check_runtime
                check_runtime()
            baseline = args.out.with_name(args.out.stem+"-front.stl")
        front = Namespace(**{**vars(args),"out":baseline})
        if args.vision:
            from local_vision import refine_vision, check_runtime
            check_runtime()
            root = front.out.with_name(front.out.stem+"-vision")
            root.mkdir()
            baseline = root/"baseline.stl"
        if args.qwen:
            from qwen_guide import refine
            built = await refine(Namespace(**{**vars(args),"out":baseline}), report, build, log)
        elif args.vision or not (args.rear or args.pose):
            built = await build(args.parts, baseline)
        if args.vision:
            guide = (report["qwen"]["guide"] if args.qwen else
                     built.get("vector",{}).get("guide",args.parts))
            built = await refine_vision(front, report, Path(guide), built, build, log)
        if args.rear or args.pose:
            selected = report.get("vision",report.get("qwen",{})).get("guide",args.parts)
            guide = json.loads(Path(selected).read_text(encoding="utf-8"))
        if args.rear:
            from rear_geometry import prepare
            report["stage"] = "rear"
            if guide.get("rear_solids"):
                raise ValueError("Guide already contains rear volumes. Replay with --parts alone")
            log(f"rear: matching MobileSAM masks and inferring rear features ({args.llm})")
            guide,info = prepare(args.source,guide,args.qwen_refresh,mode=args.llm,minimax=args.llm_model)
            path = args.out.with_name(args.out.stem+"-rear.parts.json")
            with path.open("x",encoding="utf-8") as stream:
                json.dump(guide,stream,allow_nan=False)
            report["rear"] = dict(info,guide=str(path))
        if args.pose:
            from pose_geometry import prepare
            report["stage"] = "pose"
            guide = prepare(guide,args.source)
            path = args.out.with_name(args.out.stem+"-pose.parts.json")
            with path.open("x",encoding="utf-8") as stream:
                json.dump(guide,stream,allow_nan=False)
            pose = guide["pose"]
            report["pose"] = dict(guide=str(path),stance=pose["stance"],joints=len(pose["joints"]),
                                  segments=len(pose["segments"]),shapes=len(pose["shapes"]))
            log("pose: building articulated arms and legs")
        if args.rear or args.pose:
            built = await build(path,args.out)
            report["pose" if args.pose else "rear"]["guide"] = built.get("vector",{}).get("guide",str(path))
    else:
        request = Namespace(**vars(args))
        if args.mode == "inspect":
            request.out = None  # The job path is only for derived files.
            log("build: reading the existing STL")
        else:
            log(f"build: {BUILD_INFO[args.mode]}, {args.samples} samples, {args.width} mm wide")
        built = workflow.execute(request)
    if args.neural and not neural_direct:
        report["stage"] = "neural registration"
        base = args.source if args.mode=="inspect" else Path(built["output"])
        check_mesh(workflow.inspect_stl(base,args.printer))
        log("neural: registering the 3D prediction and locking front detail")
        args.out = neural_out
        built,registration = await neural_refine(base,drawing_source,field,neural_out,args.printer,args.blender)
        stats.update(registration)
    if args.neural:
        del field
    report["build"] = built
    dims = " x ".join(f"{v:.1f}" for v in built.get("size_mm", []))
    log(f"build: {dims} mm, {built.get('triangles', 0)} triangles, "
        f"{'watertight' if built.get('watertight') else 'not watertight'}")
    log(f"build: {'fits' if built['fits_xyz'] else 'does not fit'} the {args.printer} bed, "
        f"volume {'ok' if built['volume_ok'] else 'too large'}")
    if not built["fits_xyz"] or not built["volume_ok"]:
        size = built.get("platform_size_mm", built["size_mm"])
        raise ValueError(f"Build failed preflight for {args.printer}: {size} mm. Check size and volume")
    original = args.source if args.mode == "inspect" and not args.neural else Path(built["output"])
    final = original
    if args.validate or args.optimize:
        report["stage"] = "validate"
        log("validate: reloading the STL and checking the shell")
        report["original"] = built if args.mode == "inspect" else workflow.inspect_stl(original, args.printer)
        check_mesh(report["original"])
        shells = report["original"].get("shells", 0)
        log(f"validate: watertight, {shells} shell{'s' if shells != 1 else ''}, "
            f"{report['original'].get('degenerate_faces', 0)} degenerate faces")
        if "platform" in built:
            report["backing"] = workflow.inspect_stl(Path(built["platform"]), args.printer)
            check_mesh(report["backing"])
            log("validate: the backing platform is clean")
    if args.novel_views:
        from figurine_views import generate_views
        report["stage"] = "novel views"
        folder = args.out.with_name(args.out.stem+"-views")
        report["novel_views"] = await generate_views(original,folder,args.seed,args.steps,log)
    if args.fuse_views:
        from figurine_fusion import fuse
        report["stage"] = "fusion"
        manifest = Path(report["novel_views"]["manifest"]) if args.novel_views else args.fuse_views.resolve()
        args.out = destination
        fused = destination.with_name(destination.stem+"-phase6.stl") if args.refine_360 else destination
        checked,report["fusion"] = await fuse(original,manifest,fused,args.printer,args.blender,log,
                                             optimize_geometry=args.optimize_geometry)
        report["final"] = checked
        original = final = fused
    if args.refine_360:
        from refine_360 import refine
        report["stage"] = "360 refinement"
        report["final"] = await refine(args,report,original,destination,log)
        original = final = destination
    if args.sculpt:
        from figurine_sculpt import sculpt
        report["stage"] = "sculpt"
        args.out = sculpt_out
        guide = report.get("pose",{}).get("guide",args.parts)
        if args.mode=="inspect" and guide and not json.loads(guide.read_text(encoding="utf-8")).get("pose"):
            raise ValueError("Use a Phase 8 pose guide for --parts or omit it to skip joint corrections")
        log("sculpt: preserving creases and shaping the surface in Blender")
        report["final"],report["sculpt"] = await sculpt(original,args.reference_image or args.source,
            guide,sculpt_out,args.printer,args.blender)
        original = final = sculpt_out
    if args.refine_face:
        from facial_details import refine
        report["stage"] = "face"
        log("face: fitting eye and moustache contours to the upright mesh")
        args.out = face_out
        report["final"],report["face"] = await refine(original,args.reference_image or args.source,
                                                     face_out,args.printer,args.blender)
        original = final = face_out
    if args.compare:
        from figurine_compare import compare
        report["stage"] = "compare"
        log("compare: rendering the STL beside the source")
        folder = original.with_name(original.stem + "-comparison")
        report["comparison"] = await compare(args.reference_image or args.source, original, folder,
                                             before=Path(report["face"]["source"]) if args.refine_face else
                                             Path(report["sculpt"]["source"]) if args.sculpt else None,
                                             label="Phase 12" if args.refine_face else "Phase 11" if args.sculpt else "Phase 10" if args.optimize_geometry else
                                             built["method"] if args.neural else
                                             "Guided figurine" if args.parts else args.mode.title())
        log(f"compare: front overlap {100 * report['comparison'].get('front_iou', 0):.1f}%")
    if args.optimize:
        report["stage"] = "orientation"
        log(f"orientation: orienting the part for the {args.printer} bed")
        # Intermediates live in a build folder so the job keeps one obvious STL.
        stem = args.out.parent / "build" / args.out.stem
        stem.parent.mkdir(parents=True, exist_ok=True)
        raw = stem.with_suffix(".stl")
        if args.mode != "inspect" and args.out.exists():
            copy_over(args.out, raw)
            if args.refine_face:
                report["face"]["unoriented"] = str(raw)
            elif args.sculpt:
                report["sculpt"]["unoriented"] = str(raw)
            elif args.fuse_views:
                report["fusion"]["unoriented"] = str(raw)
            elif isinstance(report.get("build"), dict):
                report["build"]["output"] = str(raw)
        final = await orient(args, original, stem, report)
        report["stage"] = "validate"
        log("validate: checking the oriented STL")
        report["final"] = workflow.inspect_stl(final, args.printer)
        check_mesh(report["final"])
        log("validate: the oriented part is clean")
        if args.mode != "inspect" and final.resolve() != args.out.resolve():
            copy_over(final, args.out)
            final = args.out
    report.update(stage="complete", output=str(final))
    log(f"complete: {final}")
    result = dict(ok=True, output=str(final), size_mm=report.get("final", built)["size_mm"],
                  validated=args.validate or args.optimize)
    result.update(report.get("comparison", {}))
    if args.neural:
        result["neural"] = report["neural"]
    if args.pose:
        result["pose"] = report["pose"]
    if args.qwen or args.rear or args.refine_360:
        result["llm"] = args.llm
    if "novel_views" in report:
        result["novel_views"] = report["novel_views"]
    if "fusion" in report:
        result["fusion"] = {k:report["fusion"][k] for k in ("angles","moved","max_change_mm","front_change_mm")}
        if "geometry" in report["fusion"]:
            g = report["fusion"]["geometry"]
            result["geometry"] = {k:[g[s][k] for s in ("before","after")] for k in ("depth_mm","normal_deg")}
    if args.refine_360:
        info = report["refinement_360"]
        result["refinement_360"] = dict(before=info["before"]["score"],after=info["after"]["score"],
            passes=len(info["iterations"]),stop=info["stop"],chosen=info["chosen"],comparison=info["comparison"])
    if args.qwen:
        info = report["qwen"]
        result.update(chosen=info["chosen"], guide=info["guide"], refinement=info["comparison"],
                      front_iou=info["candidates"][info["chosen"]]["front_iou"])
        result["restored"] = info.get("restored", [])
        check = info["detail_check"]
        result.update(passes=len(check["iterations"]), stop=check["stop"], remaining=check["remaining"])
        if "visual" in info:
            visual = info["visual"]
            result["visual"] = dict(before=visual["before"]["score"], after=visual["after"]["score"],
                                    stop=visual["stop"])
        if "rejected" in info:
            result["refinement_warning"] = info["rejected"]
        if "regional" in info:
            regional = info["regional"]
            result["regions"] = dict(passes=len(regional["iterations"]), stop=regional["stop"],
                                     before=regional["before"]["score"], after=regional["after"]["score"])
    if args.vision:
        info = report["vision"]
        result["vision"] = dict(chosen=info["chosen"], masks=info["masks"], stop=info["stop"],
                                before=info["before"]["score"], after=info["after"]["score"],
                                guide=info["guide"], comparison=info["comparison"])
        if args.qwen:
            result["qwen_chosen"] = result["chosen"]
            result.update(chosen=info["chosen"], guide=info["guide"])
        result["front_iou"] = info["after"]["front_iou"]
    if args.rear:
        info = report["rear"]
        result["rear"] = {k:info[k] for k in ("masks","volumes","marks")}
        result["guide"] = info["guide"]
        result.pop("front_iou",None)
        result.update(report.get("comparison",{}))
    if args.sculpt:
        result["sculpt"] = {k:report["sculpt"][k] for k in ("creases","joints","moved","max_change_mm")}
    if args.refine_face:
        result["face"] = {k:report["face"][k] for k in ("eyes","moustache","added_mm3")}
    if args.pose or args.neural or args.sculpt or args.refine_face:
        if args.pose:
            result["guide"] = report["pose"]["guide"]
        result.pop("front_iou",None)
        result.update(report.get("comparison",{}))
    for key in ("platform", "method", "guided", "novel_fused", "warning", "vector"):
        if key in built:
            result[key] = built[key]
    if "supports" in report:
        support = report["supports"]
        result.update(islands_before=support["before"], islands_after=support["after"],
                      blocked=support["blocked"],
                      support_settings=dict(layer_mm=support["layer_mm"], spacing=support["spacing"],
                                            diameter=support["diameter"], overhang=support["overhang"]))
        if support["blocked"]:
            result["review"] = "Inspect blocked optional contacts in your slicer"
    elif args.optimize:
        result["review"] = "Oriented part has 5 mm lift. Add supports before slicing"
    return result


def main():
    args = options()
    report = dict(stage="setup", options=vars(args).copy())
    dest = None
    try:
        log(f"setup: mode {args.mode}, printer {args.printer}, quality {args.quality}")
        args.source = args.source.resolve(strict=True)
        if args.out:
            args.out = args.out.resolve()
            if args.out.suffix.lower() != ".stl" or args.out.exists():
                raise ValueError("Use a new --out path ending in .stl")
            args.out.parent.mkdir(parents=True, exist_ok=True)
        else:
            jobs = ROOT / "jobs"
            jobs.mkdir(exist_ok=True)
            folder = tempfile.mkdtemp(prefix=f"{args.source.stem}-{args.mode}-", dir=jobs)
            args.out = Path(folder) / "final.stl"
        log(f"setup: source {args.source}")
        log(f"setup: output {args.out}")
        target = args.out.with_name(args.out.stem + "-report.json")
        if target.exists():
            raise FileExistsError(f"Report already exists: {target}")
        dest = target
        result = asyncio.run(run(args, report))
    except Exception as exc:
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        report["error"] = str(exc).strip().splitlines()[-1][:400] if str(exc).strip() else type(exc).__name__
        result = dict(ok=False, stage=report["stage"], error=report["error"])
        log(f"failed at {report['stage']}: {report['error']}")
    if dest:
        with dest.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, default=str)
        result["report"] = str(dest)
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
