import subprocess, sys, tempfile, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh
from photo_views import integrate
from novel_fusion import register
from illustration import reconstruct as figurine
from figurine_compare import overlap

def run(*args, expected=0):
    result = subprocess.run([sys.executable, "workflow.py", *args], capture_output=True, text=True)
    assert result.returncode == expected, result.stderr or result.stdout
    return json.loads(result.stdout)

with tempfile.TemporaryDirectory() as folder:
    src = Path(folder) / "test.png"
    im = Image.new("RGBA", (40, 20))
    im.putpixel((2, 3), (0, 0, 0, 255))
    im.save(src)
    for mode, printer in [("photo", "saturn"), ("logo", "kobra")]:
        out = src.with_name(mode + ".stl")
        run(src, "--mode", mode, "--printer", printer, "--samples", "40", "--out", out)
        check = run(out, "--mode", "inspect", "--printer", printer)
        assert check["volume_ok"] and check["size_mm"] == [100, 50, 4]
    assert not run(src, "--printer", "saturn", "--width", "220", expected=1)["fits_xyz"]
    assert not src.with_suffix(".stl").exists()

    # A 40 x 30 x 20 block with a through hole along Y and a cut at +X,+Y.
    front, right, top = [src.with_name(f"{name}.png") for name in ("front", "right", "top")]
    im = Image.new("RGBA", (48, 28))
    draw = ImageDraw.Draw(im)
    draw.rectangle((4, 4, 43, 23), fill="white")
    draw.rectangle((20, 10, 27, 17), fill=(0, 0, 0, 0))
    im.save(front)
    # A white foreground with an alpha hole must have real side walls and
    # never retain a rectangular bottom, even at the thinnest white areas.
    cut = src.with_name("cut.stl")
    relief = ("--printer", "saturn", "--samples", "48", "--width", "48")
    result = run(front, *relief, "--platform", "separate", "--platform-height", "3", "--out", cut)
    obj = trimesh.load_mesh(cut)
    plate = trimesh.load_mesh(result["platform"])
    assert obj.is_volume and obj.body_count == 1 and obj.euler_number == 0
    assert np.allclose(obj.bounds, [[4, 4, 3], [44, 24, 3.6]])
    assert plate.is_volume and np.allclose(plate.bounds, [[0, 0, 0], [48, 28, 3]])
    assert obj.bounds[0, 2] == plate.bounds[1, 2]
    only = src.with_name("only.stl")
    result = run(front, *relief, "--platform", "none", "--out", only)
    assert "platform" not in result and not src.with_name("only-platform.stl").exists()
    assert np.allclose(trimesh.load_mesh(only).bounds, obj.bounds - [0, 0, 3])
    # The 200 mm object would fit by itself, but its backing is too wide.
    pair = src.with_name("large.stl")
    fail = run(front, *relief, "--width", "240", "--platform", "separate", "--out", pair, expected=1)
    assert not fail["fits_xyz"] and "output" not in fail
    assert not pair.exists() and not pair.with_name("large-platform.stl").exists()
    saved = pair.with_name("large-platform.stl")
    saved.write_bytes(b"preserve")
    error = subprocess.run([sys.executable, "workflow.py", front, *relief, "--platform", "separate",
                            "--out", pair], capture_output=True, text=True)
    assert error.returncode == 2 and not pair.exists() and saved.read_bytes() == b"preserve"
    # Opaque light background, enclosed white area, and the unified CLI.
    badge = src.with_name("badge.png")
    im = Image.new("L", (48, 28), 255)
    ImageDraw.Draw(im).ellipse((4, 4, 43, 23), outline=0, width=3)
    im.save(badge)
    result = subprocess.run([sys.executable, "pipeline.py", badge, *relief, "--platform", "none",
                             "--validate", "--out", badge.with_suffix(".stl")], capture_output=True, text=True)
    summary = json.loads(result.stdout)
    assert result.returncode == 0 and summary["validated"], summary
    obj = trimesh.load_mesh(summary["output"])
    assert obj.is_volume and obj.euler_number == 2 and np.allclose(obj.extents, [40, 20, 2])
    assert obj.volume < 40 * 20 * 2 * .8
    logo = src.with_name("ring.stl")
    run(badge, *relief, "--mode", "logo", "--platform", "none", "--out", logo)
    assert trimesh.load_mesh(logo).euler_number == 0

    # Illustration mode must have a rounded back and preserve a transparent hole.
    solid, info = figurine(front, 40, 80, thickness=17)
    assert solid.is_volume and solid.body_count == 1 and solid.euler_number == 0
    assert not info["guided"] and np.allclose(solid.extents[:2], [40, 17])
    assert np.ptp(solid.vertices[:, 1]) > 0 and np.mean(solid.vertices[:, 1] < .1) < .1
    guide = src.with_name("badge.parts.json")
    guide.write_text(json.dumps({"canvas": [48, 28], "parts": [
        {"name": "main", "solids": [[24, 14, 0, 20, 10, 10]]}],
        "marks": [{"ellipse": [24, 14, 4, 3], "height": 2}]}))
    plain, _ = figurine(badge, 40, 80, detail=0, parts=guide)
    shaped, info = figurine(badge, 40, 80, parts=guide)
    assert info["guided"] and shaped.is_volume and shaped.body_count == 1
    assert shaped.extents[1] > plain.extents[1]+1
    # Scaling for comparison must not stretch an incorrect height into a match.
    assert overlap(np.ones((6, 6), bool), np.ones((4, 4), bool)) == 1
    assert overlap(np.ones((6, 6), bool), np.ones((3, 6), bool)) == .5
    im = Image.new("L", (34, 24), 255)
    ImageDraw.Draw(im).rectangle((2, 2, 31, 21), fill=0)
    im.save(right)
    im = Image.new("L", (40, 30), 0)
    ImageDraw.Draw(im).rectangle((30, 0, 39, 9), fill=255)
    im.save(top)
    args = ("--printer", "saturn", "--mode", "reconstruct", "--samples", "40", "--width", "40")
    report = run(front, *args, "--right", right, "--top", top)
    solid = trimesh.load_mesh(report["output"])
    assert solid.is_volume and solid.euler_number == 0
    assert report["size_mm"] == [40, 30, 20]
    assert abs(solid.volume / (40*30*20 - 8*8*30 - 10*10*20) - 1) < .01
    assert solid.center_mass[0] < 20 and solid.center_mass[1] < 15

    # The top depth map cuts a blind recess invisible in the other views.
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    Image.fromarray(~mask).save(src)
    depth = np.where(mask, .25, np.nan)
    depth[15:25, 15:25] = .5
    np.save(src.with_suffix(".npy"), depth)
    manifest = src.with_suffix(".json")
    manifest.write_text(json.dumps({"views": [
        {"file": "test.png", "projection": [[40,0,0,19.5],[0,0,-40,19.5],[0,0,0,1]]},
        {"file": "test.png", "azimuth": 90},
        {"file": "test.npy", "azimuth": 0, "elevation": 90}
    ]}))
    report = run(manifest, *args)
    solid = trimesh.load_mesh(report["output"])
    assert solid.is_volume and solid.euler_number == 2
    assert abs(solid.volume / (40**3 - 20**3) - 1) < .03
    assert solid.center_mass[2] < 20

    # One side view of a bottle should produce a solid of revolution with a neck.
    im = Image.new("RGB", (48, 64), "#222222")
    draw = ImageDraw.Draw(im)
    draw.rectangle((4, 20, 43, 59), fill="white")
    draw.rectangle((16, 4, 31, 20), fill="white")
    bottle = src.with_name("bottle.png")
    im.save(bottle)
    single = ("--mode", "single", "--samples", "56", "--printer", "saturn", "--width", "40")
    report = run(bottle, *single)
    solid = trimesh.load_mesh(report["output"])
    assert report["method"] == "revolve" and report["hidden_geometry"] == "inferred"
    assert solid.is_volume and solid.euler_number == 2
    assert abs(solid.volume / (np.pi * (20**2 * 40 + 8**2 * 16)) - 1) < .04

    # A silhouette opening should remain a tunnel through the inferred back.
    report = run(front, *single, "--thickness", "12", "--out", src.with_name("handle.stl"))
    solid = trimesh.load_mesh(report["output"])
    assert report["method"] == "inflate" and report["size_mm"][1] == 12
    assert solid.is_volume and solid.euler_number == 0 and solid.body_count == 1
    # Recover an off-center sphere from analytic first hits. The initial
    # field underestimates its radius and its center is one voxel too far back.
    axes = np.indices((48,)*3, dtype=np.float32) - 23.5
    offset = np.array([2., -1., 3.])
    truth = 15 - np.linalg.norm(axes - offset[:, None, None, None], axis=0)
    prior = 14 - np.linalg.norm(axes - np.array([2., 0., 3.])[:, None, None, None], axis=0)
    row, col = (np.indices((128, 128)) + .5 - 64) * .5
    views = []
    for az, el, u, v, z in [(0,0,2,3,1), (90,0,-1,3,2), (180,0,-2,3,-1),
                            (270,0,1,3,-2), (0,90,2,-1,3), (0,-90,2,1,-3)]:
        disc = 15**2 - (col-u)**2 - (row+v)**2
        depth = np.where(disc >= 0, .5-(z+np.sqrt(disc.clip(min=0)))/64, np.nan)
        name = f"sphere-{az}-{el}.npy"
        np.save(Path(folder)/name, depth)
        views.append(dict(file=name, azimuth=az, elevation=el))
    shell = np.abs(truth) < .5
    initial = np.mean(abs(prior[shell] - truth[shell]))
    fused = integrate(prior.copy(), np.ones_like(prior), Path(folder),
                      dict(center=[23.5]*3, size=64, views=views))
    assert np.mean(abs(fused[shell] - truth[shell])) < initial * .25

    # The relative depth model is only calibrated up to scale and shift.
    # Recover a known curved surface and reject a reversed depth ordering.
    anchor = depth + 1.35
    relative = np.nan_to_num(7/anchor - 2)
    rgb = np.zeros((*anchor.shape, 3), dtype=np.uint8)
    calibrated, _, confidence, _, _ = register(anchor, relative, rgb)
    visible = confidence > .5
    assert visible.sum() > 500
    assert np.max(abs(calibrated[visible] - anchor[visible])) < 1e-5
    try:
        register(anchor, np.where(np.isfinite(anchor), 5-relative, 0), rgb)
    except ValueError:
        pass
    else:
        raise AssertionError("Inconsistent depth accepted")

    if len(sys.argv) == 2:
        # Optional integration test with a real, isolated subject.
        photo = Path(sys.argv[1])
        for detail in ("0", ".45"):
            report = run(photo, "--mode", "single", "--shape", "learned", "--detail", detail,
                         "--width", "40", "--printer", "saturn", "--out", src.with_name(detail + ".stl"))
            solid = trimesh.load_mesh(report["output"])
            assert solid.is_volume and solid.body_count == 1
            assert report["method"] == "TripoSR" and np.isclose(solid.extents[0], 40)
            if detail == "0":
                baseline = solid
        assert not np.isclose(baseline.volume, solid.volume)
    print(json.dumps({"smoke": "PASS"}))
