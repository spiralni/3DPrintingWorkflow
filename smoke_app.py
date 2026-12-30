"""Headless checks for the pipeline_app command builder."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pipeline_app


ROOT = pipeline_app.ROOT
MARIO = str(ROOT / "models" / "mariotest.png")
PARTS = str(ROOT / "models" / "mariotest.parts.json")
# The command builder checks paths only. No previous reconstruction is needed.
fixtures = TemporaryDirectory()
STL = str(Path(fixtures.name) / "illustration.stl")
VIEWS = str(Path(fixtures.name) / "references.json")
Path(STL).touch()
Path(VIEWS).write_text("{}")


def make(mode, **values):
    app = pipeline_app.App()
    app.withdraw()
    app.vars["mode"].set(mode)
    app.vars["source"].set(MARIO)
    app.vars["printer"].set(values.pop("printer", "saturn"))
    for key, value in values.items():
        app.vars[key].set(value)
    app._sync()
    return app


def check(app, expected=(), absent=()):
    command = app.build_command()
    text = " ".join(command[2:])
    for fragment in expected:
        assert fragment in text, f"missing {fragment!r} in {text!r}"
    for fragment in absent:
        assert fragment not in text, f"unexpected {fragment!r} in {text!r}"
    assert app.check_command(command) is None, f"rejected: {app.check_command(command)}"
    print("  ", text)
    return text


CASES = [
    ("inspect",dict(refine_face=True,source=STL,reference_image=MARIO,compare=True),
     ("--refine-face","--reference-image","--compare","--blender mcp","--validate"),("--sculpt",)),
    ("figurine",dict(sculpt=True,refine_face=True),("--sculpt","--refine-face","--blender mcp"),()),
    ("inspect",dict(sculpt=True,source=STL,reference_image=MARIO,parts=PARTS,compare=True),
     ("--sculpt","--parts","--reference-image","--compare","--blender mcp","--validate"),("--fuse-views",)),
    ("figurine",dict(sculpt=True,pose=True,parts=PARTS),("--sculpt","--pose","--blender mcp"),()),
    ("inspect",dict(optimize_geometry=True,source=STL,reference_image=MARIO,compare=True,fuse_views=VIEWS),
     ("--optimize-geometry","--reference-image","--compare","--blender mcp"),("--fuse-views auto",)),
    ("figurine",dict(optimize_geometry=True),("--optimize-geometry","--fuse-views auto"),("--optimize ",)),
    ("figurine",dict(neural=True,pose=True,parts=PARTS),("--neural","--pose","--blender mcp"),()),
    ("inspect",dict(neural=True,source=STL,reference_image=MARIO,compare=True),
     ("--neural","--reference-image","--compare"),("--refine-360",)),
    ("inspect", dict(source=STL,refine_360=True,reference_image=MARIO),
     ("--refine-360","--reference-image"), ("--fuse-views",)),
    ("inspect", dict(source=STL,refine_360=True,reference_image=MARIO,refine_passes="3"),
     ("--refine-360","--reference-image","--refine-passes 3"), ("--fuse-views",)),
    ("inspect", dict(source=STL, fuse_views="auto", blender="mcp"),
     ("--fuse-views auto", "--blender mcp"), ("--novel-views",)),
    ("figurine", dict(width="60", fuse_views="auto", parts=PARTS),
     ("--fuse-views auto", "--seed 42", "--steps 28"), ("--novel-views",)),
    ("figurine", dict(width="60", fuse_views=VIEWS, parts=PARTS),
     ("--fuse-views", "--validate"), ("--novel-views", "--seed")),
    ("figurine", dict(novel_views=True), ("--novel-views", "--seed 42", "--steps 28"), ()),
    ("figurine", dict(width="60", rear=True, parts=PARTS), ("--parts", "--rear"), ("--qwen",)),
    ("figurine", dict(width="60", pose=True, parts=PARTS), ("--parts", "--pose","--blender mcp"), ("--qwen",)),
    ("figurine", dict(width="60", vision=True, parts=PARTS),
     ("--parts", "--vision"), ("--qwen",)),
    ("photo", dict(width="60", platform="none", validate=True),
     ("--mode photo", "--printer saturn", "--width 60", "--platform none", "--validate"),
     ("--threshold", "--shape", "--thickness", "--detail", "--samples", "--seed", "--steps")),
    ("photo", dict(width="60", platform="separate", base="2", depth="3", threshold="200"),
     ("--platform separate", "--base 2", "--depth 3", "--threshold 200"),
     ("--shape", "--samples", "--seed")),
    ("logo", dict(width="120", depth="3", samples="256", printer="kobra"),
     ("--mode logo", "--printer kobra", "--depth 3", "--samples 256", "--platform fused"),
     ("--optimize", "--threshold", "--shape")),
    ("single", dict(width="60", shape="learned", detail="0.3", thickness="35", samples="192"),
     ("--shape learned", "--detail 0.3", "--thickness 35", "--samples 192"),
     ("--platform", "--threshold", "--right", "--top")),
    ("single", dict(width="60", shape="inflate"),
     ("--shape inflate",),
     ("--detail", "--thickness", "--platform")),
    ("reconstruct", dict(width="60", right=MARIO, top=MARIO, threshold="128"),
     ("--right", "--top", "--threshold 128"),
     ("--platform", "--shape", "--detail")),
    ("figurine", dict(width="60", thickness="41", detail="0.65", compare=True, validate=True,
                       parts=PARTS),
     ("--thickness 41", "--detail 0.65", "--compare", "--parts", "--blender background"),
     ("--platform", "--shape", "--threshold", "--seed", "--steps")),
    ("figurine", dict(width="60", qwen=True, qwen_refresh=True),
     ("--qwen", "--qwen-refresh"),
     ("--parts",)),
    ("figurine", dict(width="60", vision=True, vision_passes="2", parts=PARTS),
     ("--vision", "--vision-passes 2"),
     ("--qwen",)),
    ("figurine", dict(width="60", vision=True, parts=PARTS),
     ("--vision",),
     ("--vision-passes",)),
    ("figurine", dict(width="60", parts=PARTS, vector_details="on"),
     ("--vector-details",),
     ("--no-vector-details",)),
    ("figurine", dict(width="60", parts=PARTS, vector_details="off"),
     ("--no-vector-details",),
     ("--vector-details",)),
    ("figurine", dict(width="60", parts=PARTS),
     ("--parts",),
     ("--vector-details", "--no-vector-details")),
    ("diffusion", dict(width="60", seed="42", steps="28", compare=True, optimize=True,
                       supports="auto", layer="0.05"),
     ("--seed 42", "--steps 28", "--optimize", "--supports auto", "--layer 0.05", "--compare"),
     ("--platform", "--shape")),
    ("multiview", dict(width="60", compare=True, blender="mcp"),
     ("--mode multiview", "--blender mcp", "--compare"),
     ("--seed", "--parts", "--platform")),
    ("inspect", dict(source=STL, optimize=True, supports="auto", validate=True),
     ("--mode inspect", "--optimize", "--supports auto", "--validate"),
     ("--out", "--width", "--platform", "--samples")),
    ("figurine", dict(width="60", supports="auto", supports_spacing="3",
                       supports_diameter="1", supports_overhang="50"),
     ("--supports auto", "--supports-spacing 3", "--supports-diameter 1",
      "--supports-overhang 50"), ()),
]

print("command builder")
for mode, values, expected, absent in CASES:
    app = make(mode, **values)
    check(app, expected, absent)
    app.destroy()

print("\nguards")
app = make("photo", width="60", printer="kobra")
app.vars["supports"].set("auto")
app._sync()
assert app.vars["supports"].get() == "none"
assert "--supports auto" not in " ".join(app.build_command())
bad = ["python", "pipeline.py", MARIO, "--mode", "photo", "--printer", "kobra", "--optimize"]
assert app.check_command(bad) == "Resin orientation and supports need the Saturn printer"
print("   saturn-only orientation")

app = make("diffusion", qwen=True)
assert app.vars["qwen"].get() is False
assert "--qwen" not in " ".join(app.build_command())
bad = ["python", "pipeline.py", MARIO, "--mode", "diffusion", "--printer", "saturn", "--qwen"]
assert app.check_command(bad) == "--qwen works with --mode figurine only"
print("   qwen mode")

for llm in ("qwen","minimax","hybrid"):
    app = make("figurine", qwen=True, llm=llm)
    check(app, ("--llm "+llm,"--qwen"))
    app.destroy()
app = make("figurine", qwen=True, llm="minimax", llm_model="MiniMax-M4")
check(app, ("--llm minimax","--llm-model MiniMax-M4","--qwen"))
app.destroy()
app = make("figurine", qwen=True, llm="qwen", llm_model="MiniMax-M4")
assert "llm_model" not in app.allowed
assert str(app.rows["llm_model"][1].cget("state")) == "disabled"
assert "--llm-model" not in " ".join(app.build_command())
bad = ["python", "pipeline.py", MARIO, "--mode", "figurine", "--printer", "saturn",
       "--llm", "qwen", "--llm-model", "MiniMax-M4"]
assert app.check_command(bad) == "--llm-model needs --llm minimax or hybrid"
app.destroy()
app = make("inspect", source=STL, refine_360=True, llm="hybrid", qwen_refresh=True)
check(app, ("--llm hybrid","--refine-360","--qwen-refresh"))
app.destroy()

app = make("figurine", qwen=True, parts=PARTS)
assert app.vars["qwen"].get() is True
assert "--parts" not in " ".join(app.build_command())
app.vars["qwen"].set(False)
app._sync()
assert "--parts" in " ".join(app.build_command())
print("   qwen replaces the parts guide")

app = make("figurine", qwen=True, qwen_refresh=True)
app.vars["qwen"].set(False)
app._sync()
assert app.check_command(app.build_command()) == "--qwen-refresh needs --qwen, --rear or --refine-360"
print("   qwen-refresh needs qwen or rear")

app = make("figurine", rear=True)
assert app.check_command(app.build_command()) == "--rear needs Qwen or a parts guide"
print("   rear needs a guide")

app = make("figurine", rear=True, parts=PARTS, qwen_refresh=True)
assert app.check_command(app.build_command()) is None
print("   qwen-refresh works with rear")

app = make("photo", novel_views=True)
assert app.vars["novel_views"].get() is False
assert "--novel-views" not in " ".join(app.build_command())
bad = ["python", "pipeline.py", MARIO, "--mode", "photo", "--printer", "saturn",
       "--novel-views"]
assert app.check_command(bad) == "--novel-views works with figurine or inspect mode"
print("   novel views mode")

app = make("photo", fuse_views="auto")
assert app.vars["fuse_views"].get() == "auto"
assert "--fuse-views" not in " ".join(app.build_command())
bad = ["python", "pipeline.py", MARIO, "--mode", "photo", "--printer", "saturn",
       "--fuse-views", "auto"]
assert app.check_command(bad) == "--fuse-views works with figurine or inspect mode"
print("   fuse views mode")

app = make("figurine", fuse_views=VIEWS, parts=PARTS, novel_views=True)
assert app.check_command(app.build_command()) == "Choose a manifest or --novel-views with auto"
print("   novel views with a manifest")

app = make("figurine", fuse_views=VIEWS, parts=PARTS)
assert app.check_command(app.build_command()) is None
print("   a manifest fuses on its own")

app = make("figurine", novel_views=True, parts=PARTS)
assert "--seed 42" in " ".join(app.build_command())
assert "--steps 28" in " ".join(app.build_command())
app.vars["steps"].set("0")
app._sync()
assert app._field_problem("steps") == "Use 1 to 100 steps"
app.vars["steps"].set("28")
app.vars["seed"].set("-1")
app._sync()
assert app._field_problem("seed") == "Use an unsigned 32-bit seed"
print("   novel views seed and steps")

app = make("inspect", source=STL, novel_views=True)
assert "--novel-views" in " ".join(app.build_command())
assert "--seed 42" in " ".join(app.build_command())
print("   novel views for an inspected STL")

app = make("figurine")
text = " ".join(app.build_command())
assert "--compare" in text, text
assert "--validate" in text, text
app.vars["mode"].set("photo")
app._sync()
assert "--compare" not in " ".join(app.build_command())
app.vars["mode"].set("diffusion")
app._sync()
assert "--compare" in " ".join(app.build_command())
print("   a new mode sets its own flags")

app = make("figurine")
app.vars["fuse_views"].set("auto")
app._sync()
assert app.vars["blender"].get() == "mcp"
assert "--blender mcp" in " ".join(app.build_command())
app.vars["fuse_views"].set("")
app._sync()
assert app.vars["blender"].get() == "background"
print("   the backend follows the fusion")

app = make("inspect", source=STL, refine_360=True, reference_image=MARIO)
assert "--refine-passes" not in " ".join(app.build_command())
app.vars["refine_passes"].set("3")
app._sync()
assert "--refine-passes 3" in " ".join(app.build_command())
assert "refine_passes" in app.allowed
app.vars["refine_360"].set(False)
app._sync()
assert "refine_passes" not in app.allowed
assert str(app.rows["refine_passes"][1].cget("state")) == "disabled"
print("   refine passes follow the refine toggle")

app = make("inspect", source=STL)
bad = ["python", "pipeline.py", STL, "--mode", "inspect", "--printer", "saturn",
       "--reference-image", MARIO]
assert app.check_command(bad) == "--reference-image needs Inspect with refinement, neural, geometry optimization, sculpt or face refinement"
print("   reference image needs refine-360")

app = make("inspect", source=STL, refine_360=True)
bad = ["python", "pipeline.py", STL, "--mode", "inspect", "--printer", "saturn",
       "--refine-passes", "3"]
assert app.check_command(bad) == "--refine-passes needs --refine-360"
bad = ["python", "pipeline.py", STL, "--mode", "inspect", "--printer", "saturn",
       "--refine-360", "--refine-passes", "0"]
assert app.check_command(bad) == "--refine-passes needs a positive limit"
app.vars["refine_passes"].set("0")
app._sync()
assert app._field_problem("refine_passes") == "Use 1 or more refine passes"
print("   refine pass limit")

app = make("figurine", vector_details="on")
assert app.check_command(app.build_command()) == "--vector-details needs Qwen or a parts guide"
print("   vector details needs a guide")

app = make("figurine", parts=PARTS, vector_details="on")
app.vars["detail"].set("0")
app._sync()
assert app.check_command(app.build_command()) == "--vector-details needs a nonzero detail"
print("   vector details needs detail")

app = make("figurine", vision=True, parts=PARTS, vision_passes="2")
app.vars["vision"].set(False)
app._sync()
assert "--vision-passes" not in " ".join(app.build_command())
bad = ["python", "pipeline.py", MARIO, "--mode", "figurine", "--printer", "saturn",
       "--vision-passes", "2"]
assert app.check_command(bad) == "--vision-passes needs --vision"
print("   vision passes need vision")

app = make("photo", layer="0.5")
assert "layer height" in app.check_command(app.build_command())
print("   layer range")

app = make("single", samples="8")
assert "samples" in app.check_command(app.build_command())
print("   sample range")

app = make("figurine", samples="1000")
assert "samples" in app.check_command(app.build_command())
print("   figurine sample range")

app = make("photo", width="60")
app.vars["out"].set(STL)
try:
    app.build_command()
    raise AssertionError("existing output accepted")
except ValueError as exc:
    assert "already exists" in str(exc)
print("   existing output rejected")

app = make("photo", width="60")
app.vars["out"].set(str(ROOT / "jobs" / "app-check.stl"))
assert "--out" in " ".join(app.build_command())
print("   new output accepted")

app = make("inspect", source=MARIO)
try:
    app.build_command()
    raise AssertionError("image accepted for inspect")
except ValueError as exc:
    assert "needs an STL" in str(exc)
print("   inspect needs an STL")

app.destroy()

print("\nvalidation")
app = make("photo", width="99999", layer="0.5")
app.vars["source"].set(MARIO)
app._sync()
assert app._field_problem("width") == "Width must be a positive number up to 10000 mm"
assert app._field_problem("layer") == "Use a layer height between 0.005 and 0.25 mm"
assert app._field_problem("base") is None
print("   per-field problems")

app.start()
assert app.process is None, "the run started with bad values"
assert len(app.error_list.winfo_children()) == 2, app.error_list.winfo_children()
assert app.state.get() == "Fix the highlighted fields", app.state.get()
print("   run blocked and both problems listed")

app.vars["width"].set("60")
app.vars["layer"].set("0.05")
app._validate_field("width")
app._validate_field("layer")
assert app.errors["width"].cget("text") == "", app.errors["width"].cget("text")
assert app.errors["layer"].cget("text") == "", app.errors["layer"].cget("text")
print("   messages clear once the values are fixed")

app = make("figurine")
for key in ("mode", "printer", "blender", "shape", "quality"):
    app._validate_field(key)
    assert app.errors[key].cget("text") == "", (key, app.errors[key].cget("text"))
assert app.rows["mode"][1].bind("<FocusOut>") == ""
assert app.rows["width"][1].bind("<FocusOut>") != ""
print("   dropdowns are never checked as numbers")

app = make("figurine", vision=True, parts=PARTS)
assert str(app.rows["vision_passes"][1].cget("state")) == "normal"
assert str(app.rows["vector_details"][1].cget("state")) == "readonly"
app.vars["vision"].set(False)
app._sync()
assert str(app.rows["vision_passes"][1].cget("state")) == "disabled"
assert "vision_passes" not in app.allowed
app = make("photo")
assert "vector_details" not in app.allowed
assert str(app.rows["vector_details"][1].cget("state")) == "disabled"
print("   the new controls follow the mode and the vision toggle")

app = make("figurine", vision=True, vision_passes="9", parts=PARTS)
assert app._field_problem("vision_passes") == "Use 1 to 5 vision passes"
print("   vision pass range")

app = make("figurine", supports="auto")
text = " ".join(app.build_command())
assert "--supports-spacing 2.5" in text, text
assert "--supports-diameter 0.8" in text, text
assert "--supports-overhang 45" in text, text
app.vars["supports"].set("none")
app._sync()
text = " ".join(app.build_command())
assert "--supports-spacing" not in text, text
assert "supports_spacing" not in app.allowed
bad = ["python", "pipeline.py", MARIO, "--mode", "figurine", "--printer", "saturn",
       "--supports-spacing", "3"]
assert app.check_command(bad) == "Support settings need --supports auto"
print("   the support settings follow the supports choice")

app = make("figurine", supports="auto", supports_spacing="20", supports_diameter="3",
           supports_overhang="120")
assert app._field_problem("supports_spacing") == "Use 1 to 10 mm post spacing"
assert app._field_problem("supports_diameter") == "Use a 0.6 to 2 mm post diameter"
assert app._field_problem("supports_overhang") == "Use an overhang angle below 90 degrees"
print("   support setting ranges")

app = make("figurine", qwen=True, llm="minimax")
app.deiconify()
app.book.select(2)
app.update()
canvas = app.pages[2][0]
before = canvas.yview()[0]
app.rows["llm"][1].event_generate("<MouseWheel>", delta=-120)
app.update()
assert canvas.yview()[0] > before, "the wheel over a control left the Flags page still"
print("   the wheel scrolls the page under the pointer")

app.destroy()
print("\nall command checks passed")
