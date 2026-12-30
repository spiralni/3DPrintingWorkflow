# Local 3D printing workflow

Use one checkout for the commands, Blender helpers and model caches. The examples
use `C:\Projects\3DPrintingWorkflow` and Python 3.13. In PowerShell run

    Set-Location -LiteralPath 'C:\Projects\3DPrintingWorkflow'
    python -m pip install -r requirements.txt

## One-command pipeline

Choose the result you want. For illustrations, a cutout follows the drawing
closely. A full figurine has an inferred back and can differ from the drawing.

~~~powershell
# Object only, with a flat underside at Z=0
python pipeline.py models\mariotest.png --mode photo --printer saturn --width 60 --platform none --validate

# Two aligned files, with a removable 2 mm backing
python pipeline.py models\mariotest.png --mode photo --printer saturn --width 60 --platform separate --platform-height 2 --validate

# Automatic full figurine from a drawing, including visual comparison
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --validate --compare

# Local Qwen plans the parts and reviews one revision in Blender
python pipeline.py models\mariotest.png --mode figurine --qwen --printer saturn --width 60 --compare

# Optional hand-authored part guide and the connected Blender MCP session
python pipeline.py models\mariotest.png --mode figurine --parts models\mariotest.parts.json --blender mcp --printer saturn --width 60 --validate --compare

# Previous photo pipeline with orientation, automatic supports and layer checks
python pipeline.py models\mariotest.png --mode diffusion --printer saturn --width 60 --optimize --supports auto --validate

# Reuse any original unsupported STL. Replace the path with the chosen output.
python pipeline.py jobs\phase3\illustration.stl --mode inspect --printer saturn --optimize --supports auto --validate
~~~

The first two commands need only the base requirements. For figurines also install
Blender. Only `--mode diffusion` needs both [photo setup](#real-photographs)
and [diffusion setup](#local-diffusion-and-blender-fusion). Install the MCP client
and support tools with `python -m pip install -r requirements-resin.txt`.
For orientation and supports the resin server must already be installed
with its own `.venv\Scripts\python.exe`, `start_server.py` and authorized `models`
directory. Its default home is `C:\3DResin\resin-stl-mcp`. Set `$env:RESIN_STL_HOME`
to the installed server folder if needed.

Each run prints a compact JSON summary. `output` points to the final STL and
`report` to the local job details. With `separate`, `platform` points to the
second STL. Open only the object for a cutout, or import the pair together
and preserve their relative placement for an assembly. Orientation and supports
apply to the object alone. Keep the original pair for alignment.

By default a fresh `jobs\<source>-<mode>-<id>` folder holds one `final.stl`
to print, the `final-report.json`, and the derived files. `--out` sets the
final STL path instead. Derived files use the same stem, so the job looks
like this:

    jobs\mariotest-figurine-ab12\final.stl            the model to print
    jobs\mariotest-figurine-ab12\final-report.json    the job report
    jobs\mariotest-figurine-ab12\final-qwen\          Qwen candidates and guides
    jobs\mariotest-figurine-ab12\final-comparison\    rendered views
    jobs\mariotest-figurine-ab12\build\               pre-orientation model

`final-platform.stl` appears next to `final.stl` only with `--platform
separate`. Existing files are preserved. Inspect mode reads the supplied STL
and uses a new job for results. Check `ok` and the exit status. On a failed
stage see `error` and the job report if available. Never slice an
intermediate `candidate.stl`.

### Pipeline options

`pipeline.py` shares the [workflow flags](#workflowpy-flags) below. Its additional options are

| Option | Behavior |
|---|---|
| `--mode figurine` | Build an illustration from overlapping rounded volumes in Blender. Accepts optional Y depth `--thickness` in mm and surface feature strength `--detail` from 0 to 1 (default 0.65). |
| `--parts PATH` | Optional JSON volume and surface guide for figurine mode. In `inspect --sculpt`, supply a saved Phase 8 pose guide for joint corrections. |
| `--pose` | Phase 8. Estimate shoulders, elbows, wrists, hips, knees and ankles for a guided biped. Requires `--mode figurine` and `--parts`, `--llm` or `--qwen`. Enables validation and defaults to Blender MCP. |
| `--neural` | Phase 9. Predict a 3D field locally with TripoSR. Use `figurine` for a direct or guided build, or `inspect` with the drawing for an existing upright STL. Enables validation. |
| `--vision` | Run local MobileSAM part fitting, VTracer lettering and DINOv2 selection after `--parts` or `--qwen`. Implies validation. Also available in the desktop app. |
| `--vision-passes N` | Limit `--vision` to 1–5 candidate builds after the baseline. Default 3. Also available in the desktop app. |
| `--rear` | Infer the back with the selected planner and MobileSAM. Requires a figurine guide, either automatic or from `--parts`. Runs after optional `--vision` and enables STL validation. |
| `--novel-views` | Use local Zero123++ to generate and check side and rear references from a figurine or inspected STL. Enables mesh validation. Available in the desktop app. |
| `--fuse-views PATH` | Phase 6. Supply Phase 5 `references.json` or `auto` to generate views first. Supports `figurine` and `inspect`. Validates the original mesh and exports a new fused STL. |
| `--optimize-geometry` | Phase 10. Jointly fit depth and surface normals during fusion. Uses `--fuse-views auto` by default or a matching saved manifest. Separate from resin orientation (`--optimize`). |
| `--sculpt` | Phase 11. Polish and sculpt a figurine or upright STL in Blender after reconstruction. Preserves creases and uses pose landmarks when available. Enables validation and defaults to MCP. |
| `--refine-face` | Phase 12. Fit rounded eyes and an optional moustache to a frontal figurine or upright STL. Runs after `--sculpt` if selected, enables validation and defaults to Blender MCP. |
| `--refine-360` | Phase 7. Use the selected reviewer and local DINOv2 across eight cameras. Needs `--fuse-views`, or `--mode inspect` on a Phase 6 STL, and enables STL validation. |
| `--reference-image PATH` | Original drawing for `inspect` with `--refine-360`, `--neural`, `--sculpt`, `--refine-face` or `--optimize-geometry`. Required for neural registration, sculpting, facial refinement and a Phase 10 comparison from an STL. |
| `--refine-passes N` | With `--refine-360`, stop after N refinement passes. The default continues until progress stops. Also available in the desktop app. |
| `--llm qwen/minimax/hybrid` | Choose the planner and reviewer. In figurine mode without `--parts` this also enables automatic guide generation. See [Vision model selection](#vision-model-selection) for image sharing. |
| `--llm-model MiniMax-M3.1-Flash/MiniMax-M4` | MiniMax version for every MiniMax stage of `--llm minimax` or `--llm hybrid`. Defaults to `MiniMax-M3.1-Flash`. Also available in the desktop app. |
| `--qwen` | Existing automatic guide switch. Defaults to local Qwen3.5:4b. An explicit `--llm` selects the provider. Requires `--mode figurine` and excludes `--parts`. |
| `--vector-details` / `--no-vector-details` | Try traced badge geometry automatically with `--qwen`, or disable that pass. With `--parts`, use `--vector-details` to convert saved lettering strokes. Guides containing vector paths replay them automatically. Also available in the desktop app. |
| `--llm-refresh` / `--qwen-refresh` | Recompute model decisions, including paid API calls when applicable. A saved guide keeps the existing front layout. |
| `--detail-passes N` | With `--qwen`, limit local detail attempts to 1–8. Default 5. Use 1 for the previous single-pass behavior. |
| `--visual-passes N` | With `--qwen`, run up to 0–4 whole-image corrections after detail restoration. Default 2. Setting 0 also disables regional refinement unless explicitly requested. |
| `--region-passes N` | Optional nonnegative limit on local builds targeting weak regions. The default continues until progress stops. Use `--region-passes 0 --no-vector-details` for the previous whole-image visual loop. |
| `--compare` | Render the unrotated STL in background Blender before orientation. Works with figurine, diffusion, multiview and `inspect` with `--neural`, `--optimize-geometry`, `--sculpt` or `--refine-face`. Returns `comparison` (local HTML) and `front_iou` (0–1). Phases 11 and 12 compare the input and output of the last pass. |
| `--mode diffusion` | Previous figurine implementation. Run local Zero123++, TripoSR and Blender fusion. Accepts `--thickness` and `--detail`. |
| `--mode multiview` | Use the inferred TripoSR surface and 14 Blender depth maps without diffusion. |
| `--quality draft/standard/high` | Choose 112/208/320 samples for figurines, 64/128/192 for other full objects or 128/256/384 for reliefs. Default high. An explicit `--samples` overrides the guide grid. Phase 9 uses an independent 96/144/192 neural grid. |
| `--seed N`, `--steps N` | Diffusion seed (unsigned 32-bit, default 42) and steps (1–100, default 28). Repeat both to reuse cached views. |
| `--blender background/mcp` | CLI fusion, pose builds, sculpting and guided neural registration default to MCP. Set `BLENDER_EXE` if detection fails. For live MCP, connect the Blender add-on and have `uvx blender-mcp` cached locally. Both backends use the same helpers without adding objects to the scene. |
| `--optimize` | Saturn only. Stage a fresh copy under the authorized models folder if needed. Call resin_stl MCP `inspect_stl`, `optimize_orientation` and `inspect_stl` on the exact returned path. The oriented part has 5 mm lift and needs supports. |
| `--supports none/auto` | Default none. Auto includes optimization, plans contacts, routes posts in Blender, joins the mesh, rescans every layer and checks the exported STL with resin_stl. |
| `--supports-spacing MM`, `--supports-diameter MM`, `--supports-overhang DEG` | Post spacing (1–10 mm, default 2.5), minimum post diameter (0.6–2 mm, default 0.8) and the overhang angle that needs a post (below 90°, default 45). They change the support plan, not the orientation, and need `--supports auto`. Also available in the desktop app. |
| `--layer MM` | Resin layer height, 0.005–0.25 mm. Default 0.05. Match this in the slicer. |
| `--validate` | Reload each output and require bed fit, one watertight positive-volume shell, consistent winding and zero degenerate faces. Optimization includes these checks. A disconnected logo may have several shells and fail this stricter check. |

The supported result already contains solid posts. Preserve its orientation
and inspect the sliced layers before printing. A zero island count checks
layer overlap only. Review `blocked` optional contacts, weak overhangs, suction
and drainage separately. An unreachable required island stops the job. The
summary lists the layer height, spacing, diameter and overhang it used under
`support_settings`.

In the earlier Mario diffusion test, five of six generated views passed registration.
The mirrored prediction disagreed, so the original prediction anchored the
reconstruction. Both Blender backends produced the same supported STL. It had
one watertight shell, zero degenerate faces and zero remaining islands across
1,709 layers at 0.05 mm. Five optional contacts were blocked. Check them in
the slicer. Mesh checks cannot establish how closely a figurine matches the drawing.

For minimal chat traffic ask GPT to run the relevant command and return only
the summary. Meshes, predictions, detailed reports and layer data stay local.

### Desktop app

`pipeline_app.py` is a Tkinter front end for the same pipeline. It needs no
extra packages and drives the identical command.

    python pipeline_app.py

Pick a source, choose a mode and a printer, then press Run. The app shows the
exact command line under the form, runs `pipeline.py` as a child process,
streams the log and shows the JSON summary. Stop kills the whole job tree.
Ctrl+Enter runs the job and Esc stops it.

The log names each stage with the time it took, so a long Blender, model or
resin step shows what it is doing while it runs:

    [   0.0s] setup: mode photo, printer saturn, quality high
    [   0.4s] build: 49.3 x 64.8 x 2.0 mm, 234760 triangles, watertight
    [   1.1s] validate: watertight, 1 shell, 0 degenerate faces
    [   1.1s] complete: C:\...\jobs\mariotest-photo-dwr0qppt\final.stl

The last line of the log is the JSON summary the Summary pane reads. The
progress lines go to stderr, so `pipeline.py` still writes one JSON summary to
stdout.

Most options above are on the form: `--vision` with its Vision passes count,
`--rear` for the inferred back, `--novel-views` for the Zero123++ side and
rear references, `--fuse-views` for the Phase 5 manifest or `auto`,
`--refine-360` with its Refine passes limit and the Original drawing used by
an inspected mesh, `--vector-details` as a Vector details choice of auto, on or
off, the Vision LLM selector with its MiniMax model choice and the automatic
and saved guides. Choosing
**Supports** as auto also opens the post spacing, diameter and overhang angle.
The automatic guide pass limits
`--detail-passes`, `--visual-passes` and `--region-passes` stay on the
command line. Choosing a mode sets the flags that mode expects: figurine,
diffusion and multiview start with `--validate` and `--compare`, and the
Blender backend follows the Fuse views field, so a fusion uses the live
add-on and everything else uses a clean process. Controls the selected mode
does not accept are disabled, so a
photo run cannot send a
shape prior and the Saturn-only resin steps are unavailable on a Kobra. Blank
fields keep the command defaults, which lets Quality choose the sample count.
Each tab scrolls when its list is longer than the page. The form and the log
panes share the window height three to two, so a taller window shows more of
both. Run `python smoke_app.py` for the option checks and
`python smoke_app_run.py` for one live job.

A field that holds a bad value says so underneath it as soon as you leave it,
and a list of everything that still needs fixing appears above the form with a
link to each field. The run is held back until all of them are cleared.

## Phase 3 · Illustrations

Use `--mode figurine` for one connected cartoon on a transparent or plain
background. Automatic reconstruction estimates the foreground, sweeps spheres
along its medial axes, rounds regions enclosed by dark ink and carves visible
lines. Blender checks and smooths the resulting 3D mesh. No diffusion weights
or separate backing are needed. Transparent cutouts can preserve open holes.
A white region surrounded by ink on an opaque drawing is treated as solid.

When arms, shoes or clothing overlap, a single outline cannot tell which part
is forward. `--parts models\mariotest.parts.json` supplies an editable example
drawn by hand for this pose. The solver fits the guide to the source contour,
blends the volumes and applies separate front and back marks. Rear features
such as the hair and pocket are artistic choices. The guide is only used
when explicitly selected. Use a new guide for a different pose.

- `canvas` is the image width and height in pixels after EXIF rotation.
- Each entry in `parts` has a `name` and `solids`. Each solid is
  `[x, row, depth, radiusX, radiusRow, radiusDepth, rollDegrees]`. The last
  value is optional. X increases right, row increases down, positive depth
  points toward the viewer and positive roll is clockwise. Use pixel units.
  Overlap adjacent solids. `blend` softens joins within a part and `join`
  softens its contact with earlier parts.
- Each `marks` or `back_marks` entry defines an `ellipse` as
  `[x, row, radiusX, radiusRow, rollDegrees]` or a `path` of XY points with
  a `radius`. Positive `height` raises the mark. Negative values engrave it.
  Use the same front-image coordinates for both sides. `--detail 0` disables marks.

### Vision model selection

Qwen is the local default. In the desktop app, open **Flags**, enable
**Automatic guide**, **--rear** or **--refine-360**, then choose **Vision LLM**
and, for MiniMax, **MiniMax model**.

| `--llm` | Part and rear planning | Front and Phase 7 reviews |
|---|---|---|
| `qwen` | Local Qwen3.5:4b | Local Qwen3.5:4b |
| `minimax` | MiniMax M3.1 Flash | MiniMax M3.1 Flash |
| `hybrid` | MiniMax M3.1 Flash | Local Qwen3.5:4b |

`--llm-model` picks the MiniMax version for every MiniMax stage:
`MiniMax-M3.1-Flash` (default) or `MiniMax-M4`. Hybrid keeps its local reviews
whatever the version.

**Image sharing and cost.** MiniMax calls send PNG thumbnails (up to 384 px)
and short prompts to `https://api.minimax.io/v1/chat/completions`. Planning
sends the drawing and region choices. A front review sends the drawing and
render. Phase 7 sends a single sheet showing the side and rear references
beside Blender renders. Hybrid keeps both reviews local. Mesh data and
DINOv2 scoring stay on the machine. Use `qwen` for entirely local processing.

For cloud calls, set `MINIMAX_API_KEY` in the environment of the terminal
or desktop app. In PowerShell 7 you can enter the key without echoing it.
Launch the app or pipeline from that session.

~~~powershell
$env:MINIMAX_API_KEY = Read-Host "MiniMax API key" -MaskInput
~~~

Run one of these examples. The last two can incur API charges.

~~~powershell
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --llm qwen --compare
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --llm minimax --compare
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --llm hybrid --vision --rear --fuse-views auto --refine-360 --blender mcp
~~~

To compare planning quality, use the same flags and seed for each model and
rebuild from the drawing. Starting with a Phase 6 STL tests only the reviewer.
Hybrid then runs the same local review as Qwen and needs no API key.

The [MiniMax API](https://platform.minimax.io/docs/api-reference/text-openai-api)
uses the `--llm-model` version, `MiniMax-M3.1-Flash` by default, with low
reasoning effort. The workflow validates
answers against the allowed choices and caches them by model and request
in `jobs\.qwen-cache`, so each version keeps its own answers. Repeated
refinement passes make no further LLM calls.
Missing credentials or invalid replies stop the requested stage without
switching providers. Reports retain the existing `qwen` field for compatibility.
Check `options.llm` for the mode and the usage entries for model and cache hits.

**Mario regression test.** With `models\mariotest.png` and the saved Phase 6
STL, `--llm qwen` reproduced `jobs\qwen\phase7-focused.stl` byte for byte.
The run reused the cached Qwen review and chose pass 7 of 11 (DINOv2
0.782478, combined score 0.729656). Replaying the same candidates with
the hybrid Phase 7 reviewer selected the same pass. Run `python smoke_llm.py`
to check routing, caching and response validation offline. The MiniMax
requests in this offline test use simulated responses.

**Live hybrid test.** Rebuilding `mariotest.png` at 60 mm with the hybrid
command above used MiniMax M3.1 Flash for parts and rear planning, then
local Qwen for review. The first rear reply failed validation. A retry
produced a valid plan with a patch pocket. Phase 7 kept pass 7 of 10.
The result was one watertight shell with 582,944 triangles.

Both STLs were scored against both sets of eight references with equal weight.
These means differ from the individual job scores, which use each job's own
references. The front silhouette overlap was 98.45% for both.

| DINOv2 similarity | Previous Phase 7 | Hybrid |
|---|---:|---:|
| All views | 0.779178 | 0.778952 |
| Sides | 0.761503 | 0.768300 |
| Rear | 0.748999 | 0.744499 |

Hybrid improved side agreement but showed no overall gain on this drawing.
The generated rear views cannot establish the true shape. The local test
gallery is `jobs\qwen\phase7-hybrid-vs-previous.html`.

### Local Qwen guide and refinement

Start Ollama with `qwen3.5:4b` installed. Run `ollama show qwen3.5:4b`
to check for vision support. Keep Blender installed for local renders.
No cloud API key, photo model, resin server or manual part file is needed.
For a quicker test, use `--quality standard` and omit `--compare`.

~~~powershell
python pipeline.py models\mariotest.png --mode figurine --qwen --printer saturn --width 60 --quality standard
~~~

1. The workflow measures color regions, inner circles and the outline.
   Qwen sees a small copy of the drawing and assigns body parts to region
   IDs. Local rules resolve duplicates and implausible placements using
   upright pose assumptions. The larger hand is assumed to be nearer,
   with the opposite foot forward. This works best for an isolated cartoon with
   distinct colors. Unusual poses and overlapping limbs can confuse it.
2. The workflow writes an editable guide with overlapping round solids,
   surface marks and an `ink_depth` in source pixels. The core cover joins
   separated solids along the widest opening in the drawing, so a thin leg or
   arm stays attached instead of splitting the body. Blender builds a full
   solid. The local preflight reloads the STL before rendering it.
3. Qwen compares the illustration and front render, selects a feature to
   adjust and suggests a line strength. Only predefined choices affect
   the guide. The model cannot supply executable code or file paths.
4. Blender builds and validates a second candidate. Selection weights front
   silhouette overlap at 75% and alignment of internal image edges at 25%.
   An invalid revision, a tie, or a drop in outline overlap greater than
   0.3 percentage points keeps the initial mesh. These are visual heuristics.
   Review the face, pose and inferred rear geometry before printing.

5. A local check searches for contrasting lettering inside the identified
   badge and a dark moustache below the nose. It traces existing pixels
   in the drawing. It neither guesses letters nor calls Qwen again.
   If fewer than 85% of a feature's perimeter points have nearby render
   edges, the workflow tests a raised version, renders the STL and measures
   the edges again. Subsequent passes adjust height, rounding and border
   shape only for features still below target. Each pass uses the last
   accepted guide and requires one Blender build and front render.
6. The loop stops when all detected features reach 85%, progress stalls,
   a candidate fails validation, or the pass limit is reached. At least
   one pending feature must gain over two percentage points or cross the
   target. Pending features cannot regress and completed ones must stay
   above or at the target. From the pre-restoration baseline, silhouette
   overlap can drop at most 0.3 percentage points and overall edge alignment
   at most one point. A rejected candidate never replaces the last accepted STL.

### Visual comparison and correction

    python pipeline.py models\mariotest.png --mode figurine --qwen --printer saturn --width 60 --visual-passes 2 --compare

After detail restoration, the workflow aligns the drawing and front render by
width and center. It normalizes local brightness and contrast to compare a
colored drawing with an unpainted surface. It measures structural similarity
(SSIM) at two smoothing scales on the shared interior. The visual score
weights the entire interior at 55% and the mean of Qwen's matched regions
at 45%. Higher is better. This score is a relative comparison across renders
of the same drawing, not a percentage of visual accuracy.

The workflow deepens faint ink strokes and softens excessively dark ones.
The guide stores local corrections in `visual_gain`. A buffer protects
previously restored details. Each pass builds and checks a new STL and
renders it locally, without another model call. The loop retains the last
accepted mesh if the score gains less than 0.001, a matched region drops
more than 0.08 from baseline, or geometry and detail checks fail.
See `qwen.visual` in the report for per-region scores and pass decisions.
`visual.stop` describes this stage separately from the detail loop's `stop`.
Use `--detail 0` to skip Qwen surface refinement, including vector tracing.

### Weakest-region refinement

    python pipeline.py models\mariotest.png --mode figurine --qwen --printer saturn --width 60 --compare

After the whole-image passes, the workflow ranks the matched regions again
after every accepted edit. It targets the lowest-scoring quarter and tapers
surface adjustments at their boundaries. If a weak badge has traced lettering,
the workflow first tests a recessed version using the drawing's stroke mask.
If the apparent rim misses the outline, it can test a small position correction.
The original drawing and comparison camera remain fixed.

Each attempt builds, reloads and renders a candidate. The average score
on the targeted regions must rise by at least 0.005 and the combined score
by at least 0.0005. Guards protect previously restored details, the silhouette,
overall edge alignment and other regions. Rejected edits never replace the
winner. The loop stops on a plateau, failed guard, invalid candidate, or
an explicit pass limit. Emblem alternatives count against that limit.
For a shorter run use `--region-passes 3`. No additional
Qwen requests are needed. Check `qwen.regional.iterations` in the report for
each target, score and decision. The summary's `regions.stop` gives the reason
for stopping. Region scores compare front views and cannot verify unseen geometry.

### Local part reconstruction with MobileSAM, VTracer and DINOv2

This optional figurine stage uses CPU inference with up to six PyTorch threads
to leave the 4 GB laptop GPU available for Blender or Ollama. On the tested
Windows installation, Python 3.13 already had PyTorch 2.11, torchvision 0.26,
timm 1.0.26 and Transformers 5.5. On a fresh installation, install these
dependencies alongside the normal Blender setup.

    python -m pip install -r requirements-resin.txt torch==2.11.0 torchvision==0.26.0 timm==1.0.26 transformers==5.5.0
    python setup_vision.py
    python smoke_vision.py

Setup downloads pinned MobileSAM and DINOv2 Small files, VTracer and its
supporting packages into `.vision-runtime`. Subsequent inference runs offline.
The local cache stores masks by source and prompts, and DINOv2 features by
normalized frame and model revision. It contains data derived from the artwork.

To reuse the previous vector guide without any language-model calls, run

    python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\vector.parts.json --vision --compare

Substitute your saved guide path. For a new drawing, let local Qwen create
the guide first in the same command.

    python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --qwen --vision --compare

1. MobileSAM encodes the image once. Each named single-solid part supplies
   a center and box prompt. The best overlapping mask defines a rounded
   volume with its own depth center, thickness and orientation. Each cross
   section narrows toward the front and back. The guide's core and compound
   solids remain intact. Blender smooths and exports the joined solid.
2. When the guide contains lettering strokes, VTracer fits splines to them.
   The original spline SVG is `strokes.svg` inside the vision folder.
   The cutter uses tessellated contours after area and topology checks.
   An unsuitable trace keeps the previous path. Without detected strokes,
   the workflow skips lettering. The selected guide replays via `--parts`
   alone without loading the neural networks.
3. Blender renders the baseline and each candidate. DINOv2-S/14 compares
   the full frame (30%) and corresponding patches inside each part (25%).
   The remaining weights are interior SSIM (20%), edge alignment (15%)
   and silhouette overlap (10%). These relative scores estimate front-view
   similarity. They cannot establish the accuracy of hidden geometry.
4. The loop tests all eligible profiles, then retains parts with improved
   patch similarity. If the overall fit suffers, it can protect silhouette
   extremities or soften the profile contribution. Accepted fits can receive
   further depth edits to the weakest parts. A score gain above 0.0005 and
   checks on geometry, outline, edges, SSIM and individual parts are required.
   The best passing model wins, including the baseline if necessary.

See `vision.comparison` for all candidate fronts and `vision.guide` for the
winner. The report includes per-part scores and rejection reasons. `--compare`
also renders four views of the winner. The `--vision` stage adds no Qwen
requests. Use `--vision-passes 1` to try only the full mask fit.

#### Local benchmark with `mariotest.png`

The 60 mm Saturn run used 320 samples and the saved vector guide. The
rebuilt baseline was byte-identical to `jobs/qwen/vector.stl`. The first two
fits lost interior SSIM. Pass 3 retained the torso and brim mask profiles,
the remaining original volumes and VTracer lettering. Both STLs passed
the one-shell, winding, volume, bed fit and degenerate-face checks.

| Front-view metric | Previous vector | Pass 3 |
|---|---:|---:|
| Combined vision score | 0.7000 | 0.7052 |
| Mean part similarity | 0.7186 | 0.7316 |
| Brim similarity | 0.5824 | 0.6492 |
| Emblem SSIM in the saved Qwen region | 0.4721 | 0.4421 |
| Silhouette overlap | 98.46% | 98.45% |

The largest gain was the brim. The earlier vector version retained higher
emblem contrast. Open `jobs/qwen/vector-vs-local-vision.html` on this machine
to inspect the front, three-quarter, side and rear renders.

### Phase 4 — inferred rear geometry

Install the local vision runtime above and have Ollama running with
`qwen3.5:4b`. Use the previous winner's `vision.guide` to skip front
refinement and reuse the cached mask prompts.

    python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\local-vision-vision\pass-3.parts.json --rear --compare

For a new character, generate the guide and reconstruct both sides in one run.

    python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --qwen --vision --rear --compare

The front layout identifies hands, feet and the main body parts. MobileSAM
provides their image boundaries. Qwen selects headwear, hair, clothing,
pocket, glove and footwear styles from a bounded set using a thumbnail.
These decisions are cached. A hand-authored guide may require an additional
local layout pass for the mask prompts.

The geometry builder uses those measurements to place overlapping solids
behind the midplane and taper them into the original outline. Back seams
and straps follow the rear surface. The model is a full joined solid.
The inferred design assumes a character with a distinct head and torso.
Occlusion, unusual poses or unsupported costumes can produce incorrect
features. Inspect the side and back before printing.

The JSON summary's `guide` contains the complete assembly. Edit
`rear_solids` and `back_marks` there. Each rear `shape` contains center X,
image row, positive rear depth, three radii in source pixels and roll in
degrees. To rebuild without model calls, pass the saved guide alone.

    python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\phase4-rear.parts.json --compare --validate

On `mariotest.png` the selected style added a cap, short hair, overalls,
gloves and boots using 24 volumes and 11 marks. Depth increased from 33.83
to 39.48 mm. Front overlap stayed at 98.45%. The local comparison is
`jobs\qwen\phase4-before-after.html`. No rear reference was available to
measure accuracy. Run `python smoke_rear.py` for offline geometry checks.

### Phase 5 — local Zero123++ side and rear references

Use the [local diffusion setup](#local-diffusion-and-blender-fusion) and
Blender. The simplest route reuses a finished Phase 4 STL. This avoids
running Qwen, MobileSAM or the geometry builder again.

    python pipeline.py jobs\qwen\phase4.stl --mode inspect --printer saturn --novel-views --seed 42 --steps 28

To start with the original illustration and replay the Phase 4 guide, run

    python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\phase4-rear.parts.json --novel-views --compare

For a new illustration, replace `--parts PATH` with `--qwen --vision --rear`.
The desktop app exposes `--novel-views` for figurines and STL inspection.

1. Background Blender renders the validated, upright STL from the front and
   from the six native diffusion cameras. Free sampling from the original
   illustration repeated the face on the back and made the sides paper-thin.
   The front view conditions Zero123++ and the six renders guide the pose.
2. Zero123++ v1.2 encodes the six 320 × 320 guides separately to save VRAM.
   It adds noise and jointly denoises the grid over the final 22% of the
   schedule (six updates for `--steps 28`). Depth Anything V2 Small estimates
   relative depth. The worker reuses the local cache when front and guide
   pixels, seed and schedule match. The existing photo diffusion mode
   still samples the full schedule.
3. Blender samples the STL at each diffusion camera. The workflow aligns
   silhouettes and fits inverse depth. Native views need silhouette IoU
   ≥ 0.55, depth correlation ≥ 0.25, median normalized depth error ≤ 0.075
   and local shading correlation ≥ 0.15. The last check helps reject repeated
   faces even when the outline matches.
   The workflow projects visible RGB samples onto level camera rays, checks
   overlapping predictions after compensating for smooth lighting changes,
   and omits conflicting pixels. Level references need at least 50% coverage
   and 65% agreement on tested overlaps. Both rear angles must contribute
   to the back. Each side needs support from its own native side camera.
4. Open `novel_views.comparison` for side-by-side previews and all six raw
   predictions. `novel_views.manifest` points to `references.json` with camera
   parameters, registration scores, confidence maps and accepted views.
   Native rear predictions are oblique at 150° and 210°. The straight rear
   reference is a reprojection of those predictions onto the existing shape.
   `*-projection.png` leaves unsupported pixels transparent. For review,
   `*-preview.png` blends the projected detail over the level Blender render.
   `zero-*.png` contains the native diffusion output before reprojection.

An incomplete set produces a warning and keeps the review files. Check
the rejected poses and try another seed if needed. Front, side and back
labels assume the front camera looks along +Y with Z up. This stage leaves
the STL unchanged. Coverage measures supported image pixels, not the accuracy
of hidden geometry. Run `python smoke_views.py` for offline checks.

#### Phase 5 benchmark

The local `mariotest.png` test used the Phase 4 guide at 60 mm, seed 42
and a 28-step schedule. All six guided proposals passed registration.
The right, rear and left projections covered about 96%, 95% and 81%
of the respective visible surfaces. The left preview relies most on the
existing clay render. The exported STL was byte-identical to Phase 4.
See `jobs\qwen\phase5-views\comparison.html` on this machine.

### Phase 6 — fuse rear and side depth in Blender

Connect the Blender MCP add-on. For the lowest-cost run, reuse the Phase 4
STL and the complete Phase 5 view folder. This path needs no new model calls.
Choose a fresh output filename or omit `--out` for an automatic job folder.

    python pipeline.py jobs\qwen\phase4.stl --mode inspect --printer saturn --blender mcp --fuse-views jobs\qwen\phase5-views\references.json --out jobs\qwen\fused.stl

To rebuild from the drawing and compare the fused STL against the source,
use the same guide, width, sampling and detail that produced the references.

    python pipeline.py models\mariotest.png --mode figurine --parts jobs\qwen\phase4-rear.parts.json --width 60 --printer saturn --blender mcp --fuse-views jobs\qwen\phase5-views\references.json --compare

For a new illustration, run the combined workflow.

    python pipeline.py models\mariotest.png --mode figurine --qwen --vision --rear --fuse-views auto --blender mcp --printer saturn --width 60 --compare

In the desktop app, select figurine or inspect, enter the manifest path
or `auto` in **Fuse views** and select **mcp** as the Blender backend.
Use `--blender background` for an isolated Blender process.

- Keep the camera and registered depth files alongside the manifest. The
  base STL must match the Phase 5 input byte for byte. Older manifests need
  the original STL at the recorded path. If the base changed, use `auto`.
- Fusion requires accepted level views and native depths at 90°, 150°, 210°
  and 270°. Each vertex is checked for visibility, camera angle and confidence.
  The script uses the registered depth maps before preview blending.
- Blender combines the depth corrections on a temporary unlinked mesh.
  It locks front-facing triangles and the outline, smooths the displacement,
  tapers near locked vertices and limits movement to 1.2% of width or 0.75 mm,
  whichever is smaller. Corrections that would fold triangles are reduced.
- The original stays in place. A figurine build saves its pre-fusion mesh as
  `*-base.stl`. The workflow checks the fused STL before comparison, orientation
  or supports. Run `python smoke_fusion.py` to test the fusion rules offline.

#### Phase 6 benchmark

The `mariotest.png` rebuild matched the original Phase 4 STL byte for byte
before fusion. Blender MCP 5.3.1 kept 176,050 vertices fixed. Across 12,391
shared front-to-back rays at 0.5 mm spacing, maximum front movement was
0.000 mm and mean absolute rear movement was 0.344 mm. Both versions had
98.45% front overlap, one watertight shell and 582,646 triangles.

| Generated camera | Phase 4 depth error (mm) | Phase 6 depth error (mm) |
|---|---:|---:|
| 90° | 2.758 | 2.733 |
| 150° | 1.691 | 1.474 |
| 210° | 2.004 | 1.752 |
| 270° | 2.312 | 2.174 |

These confidence-weighted mean absolute errors measure agreement with
the generated depths. The true rear shape is still unknown. Review
`jobs\qwen\phase4-vs-phase6.html` and `jobs\qwen\phase6-fused.stl` locally.

### Phase 7 — refine the fused mesh around 360°

Phase 7 keeps the Phase 6 camera registration, its front lock and the
displacement limit. It renders the fused mesh from eight cameras, compares
them with the accepted references through DINOv2, asks local Qwen which side
needs the most correction, then nudges the surface along the registered depth
residuals. The front stays locked. Corrections fade near the bounding box
so a change in camera framing cannot masquerade as better geometry.

    python pipeline.py jobs\qwen\phase6-fused.stl --mode inspect --printer saturn --blender mcp --refine-360 --reference-image models\mariotest.png

To refine a mesh that the same run fuses, add `--refine-360` to a figurine
build. The fused mesh is kept beside the result as `*-phase6.stl`.

    python pipeline.py models\mariotest.png --mode figurine --qwen --vision --rear --fuse-views auto --refine-360 --printer saturn --width 60

For an already fused STL, keep its `*-report.json` alongside it and retain
the original mesh and registered views referenced by the report. Omit
`--fuse-views` to avoid repeating fusion. `--refine-passes N` caps attempts,
including retries.

Phase 7 uses one cached model review per setup. When a trial improves depth
but loses similarity, DINOv2 identifies which image patches regressed.
The loop projects those changes onto visible vertices and reduces movement
in areas seen by declining cameras. It retries from the last accepted mesh
up to three times with smaller corrections. No extra LLM calls are needed.

Each accepted pass must meet all of these checks.

- The combined score (65% mean DINOv2, 35% confidence-weighted depth fit)
  increases by at least 0.0005. Overall depth error falls and mean DINOv2
  stays level or rises compared with the last accepted mesh.
- Rear (150°, 180°, 210°) and side (90°, 270°) mean similarity each match
  or exceed Phase 6. Neither group can compensate for a loss in the other.
  Individual views may lose up to 0.005 relative to Phase 6.
- Both groups reduce depth error relative to Phase 6. Only the registered
  150° and 210° depth maps contribute to rear error. The 180° projection
  is a visual reference.

The loop stops on a plateau, exhausted retries, a movement below 0.001 mm,
an invalid mesh or the requested pass limit. If no trial passes, it exports
an unchanged copy of Phase 6.

**Test with `mariotest.png` at 60 mm** — Blender MCP applied the corrections
using the cached Qwen review and Phase 5 views. Passes 2, 4 and 7 were
accepted. The last four attempts exceeded the per-view loss limit, so
the workflow exported pass 7 of 11 as `jobs\qwen\phase7-focused.stl`.

| Metric | Phase 6 | Phase 7 |
|---|---:|---:|
| Mean DINOv2, eight views | 0.780106 | 0.782478 |
| Rear DINOv2 | 0.748640 | 0.753700 |
| Side DINOv2 | 0.764724 | 0.767316 |
| Rear depth error (mm) | 1.5876 | 1.5465 |
| Side depth error (mm) | 2.1152 | 2.0553 |
| Overall depth error (mm) | 1.7027 | 1.6575 |
| Combined score | 0.725483 | 0.729656 |
| Front silhouette IoU | 98.45% | 98.45% |

The largest individual loss was 0.00479 at 90°. All 176,050 locked
vertices stayed fixed. Maximum movement was 0.6715 mm. The output retained
one watertight shell, 582,646 triangles and the original dimensions.

In the desktop app, select figurine or inspect, tick **--refine-360** and set
**Refine passes** to stop early. In inspect mode the **Original drawing**
field supplies the front reference.

- The comparison page `*-360\comparison.html` shows the baseline and the
  chosen pass side by side for every camera, with the DINOv2 score of each.
- The summary reports `refinement_360` with the score before and after, the
  number of passes and the stop reason.
- Hidden-view scores compare generated references with renders. They cannot
  verify the true rear shape.

### Phase 8 — jointed figurines

Use `--pose` for a standing, running or jumping character with a visible head,
torso, two hands and two feet. In the desktop app, select **Figurine**, choose
a parts guide or enable **Automatic guide**, then tick **--pose** in **Flags**.
Connect the Blender MCP add-on before running. The pipeline leaves the open
scene intact. Use `--blender background` to run the same mesh helper offline.

Rebuild the 60 mm test from the saved Qwen rear guide without any LLM calls.

~~~powershell
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\phase4-rear.parts.json --pose --blender mcp --compare
~~~

For a new drawing, generate the guide and rear features in the same run.

~~~powershell
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --llm qwen --vision --rear --pose --blender mcp --compare
~~~

The pose stage operates on the guide before meshing. It replaces the
neutral-depth limb volumes, estimates limb depth from the torso scale and
near/far labels, and uses two-bone inverse kinematics to bend elbows and
knees. Tapered segments join independently positioned palms, thumbs, knuckles,
cuffs, boots and soles. The local geometry worker blends them into one solid,
fits the front contour and preserves the guide's surface marks. Blender checks
the mesh, smooths it and recalculates normals. The STL is a static figurine.

The `*-pose.parts.json` file stores joints in drawing pixels (x right, y down,
z toward the viewer). Edit elbow or knee positions there and pass that file
to `--parts` alone to replay the pose. Older guides without labels use the
higher endpoint on each image side as the hand. Crossed or hidden limbs can
confuse this estimate. Check the side and back before printing.

Near/far labels take precedence when projected feet have zero depth. For a
front-facing symmetric stance with poorly localized generated parts, Phase 8
can recover the hands, torso and split legs from horizontal outline scans.
Check `pose.stance` in the job report. To resume a failed pose build, use
its saved `*-rear.parts.json` with `--parts` and `--pose`. Omit `--qwen`,
`--vision` and `--rear` because those steps have already run.

For additional Phase 5–7 processing, append `--fuse-views auto --refine-360`.
Generate fresh references because posing changes the geometry. The earlier
STL and camera registration cannot be reused for fusion.

**Mario test.** The standalone pose build used the same front and rear guide
as the local Phase 7 baseline, without rerunning diffusion or refinement.
Open `jobs\qwen\phase8-vs-phase7.html` to compare four Blender angles.

| Measure | Phase 7 Qwen | Phase 7 hybrid | Phase 8 pose |
|---|---:|---:|---:|
| Front silhouette overlap | 98.45% | 98.45% | 99.29% |
| Internal edge match | 86.02% | 85.92% | 83.77% |
| Depth at 60 mm width | 39.45 mm | 39.36 mm | 50.97 mm |

The projected hand and boot separate more clearly from the body in side
views. Internal drawing edges match less closely. Greater depth alone cannot
verify the hidden pose. The selected `jobs\qwen\phase8-jointed.stl` has
657,506 triangles, one watertight shell, consistent winding and no degenerate
faces. It fits the Saturn. Check supports separately before slicing.
Run `python smoke_pose.py` and `python smoke.py` after geometry changes.

### Phase 9 — low-memory image-to-3D

Phase 9 reuses the local TripoSR weights in `.photo-runtime`. Run
`python setup_photo.py` once if they are missing. On the desktop, tick
**--neural** in **Flags**. Use a single isolated subject with a transparent
or plain background. The following examples use no cloud calls or LLM tokens.

**Recommended for an existing Phase 8 STL.** Select Inspect and supply the
original drawing. Keep the model upright with its front facing −Y. The
workflow writes a new STL and preserves the original file.

~~~powershell
python pipeline.py jobs\qwen\phase8-jointed.stl --mode inspect --reference-image models\mariotest.png --printer saturn --neural --blender mcp --compare
~~~

**Rebuild from the drawing and a saved guide.** Use the first command with
an existing rear guide. The second uses the saved pose directly. For a new
character, replace `--parts jobs\qwen\phase4-rear.parts.json` in the first
command with `--llm qwen --vision --rear` to generate a local guide.

~~~powershell
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\phase4-rear.parts.json --pose --neural --blender mcp --compare
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --parts jobs\qwen\phase8-jointed-pose.parts.json --neural --compare
~~~

**Direct prediction.** Omit the guide to extract the neural surface alone.
Blender is only needed here for optional comparison renders.

~~~powershell
python pipeline.py models\mariotest.png --mode figurine --printer saturn --width 60 --neural --compare
~~~

TripoSR processes the image encoder, transformer and density decoder in
stages. CUDA uses half precision for encoding and full precision for density
queries in small slabs. The worker exits before Blender runs. CPU inference
is available if CUDA is missing or runs out of memory. The predicted grid is
cached by prepared pixels and resolution in `.photo-runtime\cache`. On cache
hits the report shows memory statistics from the original prediction.

With a guide, Phase 9 checks silhouette compatibility and aligns the neural
mesh to the guide's dimensions. It uses nearby surfaces with compatible
normals to estimate corrections. Blender blends the corrections while
locking the front-facing triangles and bounding extrema. Travel is capped
at 2.4% of width or 1.5 mm, whichever is smaller. Export requires improved
mean distance to the registered prediction and a validated single shell.
Use `--fuse-views auto` for optional subsequent multiview fusion so the
references match the changed geometry.

**Mario test on the 4 GB NVIDIA T600 Laptop GPU.** At high quality (192³),
PyTorch peaked at 781.5 MiB allocated and 812 MiB reserved for inference.
These figures exclude the desktop, driver and other applications. The
rebuilt pose guide matched the saved Phase 8 STL byte for byte.

| Measure | Phase 8 | TripoSR alone | Phase 9 guided |
|---|---:|---:|---:|
| Front silhouette overlap | 99.29% | 90.49% | 99.29% |
| Internal edge match | 83.77% | 77.74% | 83.78% |
| Depth at 60 mm width | 50.97 mm | 25.91 mm | 50.97 mm |

The guided build preserved 175,581 locked vertices and moved 120,081
vertices by more than 0.001 mm. Mean distance at matched surface samples
fell from 3.789 to 3.510 mm. This measures agreement with the prediction.
The drawing alone cannot verify the hidden shape. The final STL passed
the Saturn fit check with 657,506 triangles, one watertight shell and no
degenerate faces. Review supports before slicing.

Open `jobs\qwen\phase9-vs-phase8.html` for four matched Blender views.
The tested output is `jobs\qwen\phase9-guided.stl`. Run `python smoke_neural.py`
and `python smoke.py` after geometry changes.

### Phase 10 — multiview depth and surface normals

Choose **--optimize-geometry** in **Flags** or add it to the CLI. For a new
figurine, the workflow generates local Zero123++ references automatically.

~~~powershell
python pipeline.py models\Mario-Bros.webp --mode figurine --printer saturn --width 100 --llm qwen --vision --rear --pose --neural --optimize-geometry --blender mcp --compare
~~~

**Fast replay on the tested Phase 9 STL.** Select Inspect, choose the upright
STL, set **Fuse views** to its `references.json`, and supply the original
drawing for **--compare**. Reusing the matching manifest skips neural
prediction, LLM calls and diffusion. If the STL changes, regenerate the views.

~~~powershell
python pipeline.py jobs\Mario-Bros-resumed-base.stl --mode inspect --printer saturn --reference-image models\Mario-Bros.webp --fuse-views jobs\Mario-Bros-resumed-base-views\references.json --optimize-geometry --blender mcp --compare
~~~

Phase 10 replaces the depth-only fusion step. It unprojects registered depth
samples at 90°, 150°, 210° and 270° using each camera's focal length and
elevation. It derives surface normals from neighboring 3D points, excluding
depth jumps, occlusions and low-confidence pixels. The solver adjusts vertex
offsets to reduce depth error and align mesh edges with the observed tangent
planes. Front triangles and the outline stay locked. Blender checks for
folded triangles. Travel is limited to 1.2% of width or 0.75 mm, whichever
is smaller. If neither a full step nor a smaller step improves both averages,
the stage stops without replacing the input. Optional `--refine-360` runs
after this fit.

For the 4 GB GPU, the solve uses sparse CPU operations and processes the
320 × 320 depth maps one at a time. It loads no additional GPU model.
The report's `fusion.geometry` section lists per-view and mean errors on
the same registered vertices before and after the fit.

**Mario-Bros.webp at 100 mm.** The baseline is the neural STL before
fusion. The second check casts fresh Blender rays from the original cameras
and compares common valid pixels against the same generated references.

| Measure | Phase 9 | Phase 10 |
|---|---:|---:|
| Registered depth error | 3.320 mm | 3.030 mm |
| Registered normal error | 21.34° | 19.46° |
| Fresh camera depth error | 3.384 mm | 3.139 mm |
| Fresh camera normal error | 17.78° | 16.83° |
| Front silhouette overlap | 98.14% | 98.14% |

Both camera errors fell at each tested angle. The front depth map was
unchanged. These measurements quantify agreement with the inferred views.
The true back is unknown. The result has one watertight shell, 422,664
triangles and no degenerate faces. It fits the Saturn. Check supports
separately. See `jobs\Mario-Bros-phase10-vs-phase9.html` and
`jobs\Mario-Bros-geometry-report.json`. Regression checks are
`python smoke_geometry.py`, `python smoke_pose.py` and `python smoke.py`.

### Phase 11 — crease-preserving Blender sculpt

Select **--sculpt** under **Flags** or append `--sculpt` to the Phase 10
figurine command above. Keep `--pose` for joint corrections. The pipeline
saves the upright input as `*-presculpt.stl` when building both stages
together. Sculpting runs after fusion and 360° refinement, before orientation
or supports.

To reuse the existing Phase 10 STL and pose without running inference again,
connect the Blender MCP add-on and run this from the project directory.

```powershell
python pipeline.py jobs\Mario-Bros-geometry.stl --mode inspect --printer saturn --reference-image models\Mario-Bros.webp --parts jobs\Mario-Bros-resumed-base-guide-pose.parts.json --sculpt --blender mcp --compare
```

Use the matching isolated front image and an upright mesh facing −Y with Z
up. The command creates a new job and leaves the input untouched. Omit
`--parts` to polish and trace contours without the pose brushes. A pose guide
must use the original image canvas. Check the pose visually, especially
on crossed limbs. A silhouette check can miss a mirrored or reversed figure.

The local CPU worker aligns the drawing and pins both faces of every edge
with a dihedral angle of at least 35°. Blender MCP runs `blender_sculpt.py`
on a temporary mesh. It smooths along surface normals, ray-tests front
details, rounds knees and elbows, and tapers wrists and ankles. Brush
movement is capped at 2.5% of model width and reduced near folding
triangles. No subdivision, GPU inference or cloud calls are needed for this
pass. Only paths and a small JSON response cross MCP.

**Mario-Bros.webp, 100 mm wide, Blender 5.3.1 via MCP**

| Measure | Phase 10 | Phase 11 |
|---|---:|---:|
| Front silhouette overlap | 98.14% | 98.14% |
| Internal edge match, higher is better | 0.7209 | 0.7416 |
| Registered normal error | 19.46° | 19.35° |
| Registered depth error | 3.030 mm | 3.038 mm |
| Triangles | 422,664 | 422,664 |

The buttons and overall straps are clearer. The eyes and moustache remain
rough. All 2,987 original sharp edges kept their angles, and the largest
vertex movement was 1.553 mm. Eight joints received pose corrections.
The depth error rose slightly against the same inferred views used in
Phase 10. The internal score compares drawing edges with shaded render
edges and cannot establish anatomical accuracy.

The exported STL has one watertight shell, consistent winding, no degenerate
faces and fits the Saturn. Check supports separately. Open the returned
`comparison` for the source and four matched camera angles. This run used
`jobs\Mario-Bros-phase11.stl` and `jobs\Mario-Bros-phase11-comparison\comparison.html`.
Run `python smoke_sculpt.py` and `python smoke.py` for local regression checks.

### Phase 12 — eyes and moustache

Connect the Blender MCP add-on. Choose **--refine-face** under **Flags** or
run the following from the project folder to refine the saved Phase 11 STL.
The command creates a new job without rerunning the earlier models.

```powershell
python pipeline.py jobs\Mario-Bros-phase11.stl --mode inspect --printer saturn --reference-image models\Mario-Bros.webp --refine-face --blender mcp --compare
```

For a new figurine, add `--refine-face` to the Phase 11 build command.
With both passes enabled, `*-preface.stl` holds the sculpted input to
Phase 12. Use an upright, single-shell STL facing −Y with Z up, before
orientation and supports. The matching reference should show a single
frontal character with two distinct dark pupils and light eye surrounds.

The local detector finds the eyes, measures iris and pupil boundaries and
traces a broad dark moustache if present. Blender MCP fits the forms to
the actual surface using ray casts. Eye whites are rounded, iris rims and
pupils recessed, and visible catchlights raised. The local Manifold library
joins the forms and fills enclosed pockets. The workflow reloads the STL
and checks shell count, topology, size and printer fit. The pass requires
no new model or cloud calls.

**Mario-Bros.webp at 100 mm, Blender 5.3.1 via MCP**

| Measure | Phase 11 | Phase 12 |
|---|---:|---:|
| Eye edge match | 0.8722 | 0.9076 |
| Moustache edge match | 0.8230 | 0.8829 |
| Whole-figure internal edge match | 0.7416 | 0.7584 |
| Front silhouette overlap | 98.14% | 98.14% |
| Triangles | 422,664 | 455,200 |

`--compare` reports `face_edges` as before/after pairs. These scores compare
the drawing's contours to shading edges in matched front renders, using the
same padded feature boxes in both images. Higher is closer. Depth is inferred.
The detector rejects ambiguous eye pairs and can mistake a broad dark mouth
for facial hair. Check the three-quarter and side views before printing.

The test produced one watertight shell with no degenerate faces. It fits
the Saturn and still needs support planning. See `jobs\Mario-Bros-phase12.stl`
and `jobs\Mario-Bros-phase12-comparison\comparison.html`. Run
`python smoke_face.py` and `python smoke.py` for regression checks.

### Vector badge lettering

Install `python -m pip install -r requirements-resin.txt` for local solid operations.
The default `--qwen` run tries one final vector candidate if it finds badge
strokes. To reuse an earlier Qwen guide with restored lettering and avoid
any new model calls, substitute your guide path in this example.

    python pipeline.py models\mariotest.png --mode figurine --parts jobs\qwen\targeted-qwen\regional-9.parts.json --vector-details --printer saturn --width 60 --validate --compare

The tracer estimates stroke boundaries from source colors, including holes and
detached marks. It simplifies closed contours at 0.28 source pixels and saves
the same paths in an SVG and a reusable `.parts.json`. After Blender smooths
the figurine, a solid cutter engraves those paths into the curved front.
At 60 mm width the recess is 1.35 mm deep with a 0.32 mm raised rim.
Both scale down for smaller models. The SVG previews the paths. Edit
`vector_paths` in the guide to change the geometry on replay.

The workflow reloads the STL and samples the paths at most 0.05 mm apart.
`vector.max_sample_error_mm` measures their distance to projected STL
sidewalls. A gap above 0.005 mm fails the cut. This checks the digital
mesh only. Small features still depend on source resolution and printer detail.

With `--qwen`, the vector candidate must improve badge and overall visual
scores and pass the existing quality checks. Otherwise the earlier STL wins.
See `qwen.vector` in the report. Explicit conversion with `--parts` builds
the traced version directly and fails if there are no lettering strokes.

Review the side and back manually. A front render cannot verify hidden
geometry. This correction changes surface depth along detected ink lines.
It does not reposition limbs, recover color or invent unseen features.

`refinement` in the JSON summary opens the original and candidate front renders.
`chosen` identifies the selected candidate. `guide` points to its reusable
JSON. Pass it to `--parts` instead of `--qwen` to rebuild without Ollama.
Add `--compare` for all four views of the winner or `--blender mcp` for
modeling in the connected add-on. Only the winner proceeds to optional
`--optimize` or `--supports auto`.

Find `plan.json`, `review.json`, candidate guides, STLs and front renders in the
`<stem>-qwen` folder beside the output. The selected candidate is copied to
`final.stl`, so the other candidates stay behind for comparison only. See
`qwen.detail_check` in the job report
for per-pass coverage and acceptance decisions. The summary includes `passes`,
`stop` and `remaining`. Coverage measures nearby edges, not readability.
Low contrast, disconnected lettering or a misidentified region can prevent
recovery. Set `--detail 0` to disable surface marks and restoration.
The two local model calls use `127.0.0.1:11434` only. Thinking is off.
Each response is capped at 190 or 64 tokens respectively. Identical requests
reuse compact JSON in `jobs\.qwen-cache`. A fresh render can change that
request. The workflow keeps the images, geometry and comparisons on disk.

Run `python smoke_qwen.py` for an offline test of response handling, caching
and revision selection. Run `python smoke.py` for the geometry tests.

On `mariotest.png` at high quality and width 60 mm, the earlier Qwen test
generated a guide without using the hand-authored file. The review softened
the torso and sharpened engraved lines. Internal edge alignment increased
from 0.7510 to 0.8231 with front overlap unchanged at 0.9846. The selected
STL measured 60 × 34.03 × 79.55 mm. The cap lettering was lost and the
moustache was less distinct than in the drawing.

With the automatic detail pass on the same input, the cap letter's
perimeter coverage rose from 15.6% to 87.5% and the moustache's from
34.2% to 68.5% in pass one. Pass two preserved the lettering at 87.5%,
raised moustache coverage to 96.6% and stopped at the target. The front
silhouette stayed at 98.46%. Each pass
uses the existing Qwen region assignments and local image measurements.
It adds no model calls. Inspect the final render for small gaps or
soft strokes, particularly where the brim and nose overlap the details.

### Comparing the 60 mm Mario models

| Reconstruction | Front silhouette overlap | Depth | Visual result |
|---|---:|---:|---|
| Previous diffusion | 93.11% | 26.26 mm | Compressed side profile and doubled lines |
| Automatic figurine | 99.31% | 41.41 mm | Closest outline, some merged facial and limb details |
| Hand-guided figurine | 98.49% | 43.55 mm | Distinct brim, nose, boots, gloves and modeled back |

The score compares the centered front silhouette of the exported STL against
the drawing mask, scaled to the same width without stretching. It measures
intersection divided by union. It cannot verify hidden geometry or likeness.
The comparison page includes front, angled, side and back views. Render an
existing model without rebuilding it using a new destination directory.

    python figurine_compare.py models\mariotest.png jobs\phase3\illustration.stl jobs\new-comparison

Add `--front-only` to that command for a faster check. These comparison STLs
are unrotated and unsupported. Review the shape before running resin preparation.

## Direct workflow commands

    python workflow.py "portrait.jpg" --printer saturn --width 100
    python workflow.py "logo.png" --mode logo --printer kobra --width 120
    python workflow.py "part.stl" --mode inspect --printer saturn
    python smoke.py

## workflow.py flags

The general command is

    python workflow.py SOURCE --printer PRINTER [options]

SOURCE is an image, a JSON multiview manifest, or an STL when using
--mode inspect. Existing output files are never overwritten.

| Flag | Values | Meaning |
|---|---|---|
| --printer | saturn, kobra | Required printer build volume. Saturn is 218.88 x 122.88 x 260 mm. Kobra is 250 x 250 x 260 mm. |
| --mode | photo, logo, single, reconstruct, inspect | photo creates a grayscale relief. logo thresholds the image. single infers a full object from one image. reconstruct fuses multiple views. inspect reads an STL without writing. |
| --out PATH | STL path | Destination STL. The default is beside the source. |
| --width MM | positive number | Full object X width or relief canvas width. Cropped reliefs retain their scale and can be narrower than the canvas. Default 100 mm. |
| --base MM | positive number | Relief backing thickness. Default is 2 mm. |
| --platform-height MM | positive number | Alias for --base, useful with --platform separate. |
| --depth MM | positive number | Maximum relief height. Default 2 mm. |
| --platform | fused, separate, none | Relief default fused. Separate writes a foreground STL plus NAME-platform.stl. None writes only the foreground. Full objects accept only none or omission. |
| --samples N | relief 2–1024, learned and Blender 48–384, other reconstructions 16–384 | Longest grid dimension. Defaults are 384 for reliefs and 192 for objects. |
| --threshold N | 1–255 | Default 128 for silhouettes and logos. Default 245 for opaque photo cutouts. Fused grayscale photos use all brightness levels. |
| --shape | auto, revolve, inflate, learned | single mode shape prior. auto selects a symmetric revolution when possible. inflate rounds an outline. learned uses TripoSR. |
| --detail N | 0-1 | Surface displacement strength for shape learned. Zero keeps the inferred shape without color displacement. |
| --thickness MM | positive number | Overall depth for single mode. |
| --right PATH | image path | Right silhouette for reconstruct mode. |
| --top PATH | image path | Optional top silhouette for reconstruct mode. |

Examples

    python workflow.py portrait.jpg --printer saturn --width 100
    python workflow.py logo.png --mode logo --printer kobra --width 120 --depth 3
    python workflow.py models\mariotest.png --mode photo --platform separate --platform-height 2 --out mario-cut.stl --printer saturn
    python workflow.py figure.jpg --mode single --shape learned --detail 0.3 --width 60 --printer saturn
    python workflow.py views.json --mode reconstruct --width 60 --printer saturn
    python workflow.py front.png --mode reconstruct --right right.png --top top.png --width 60 --printer saturn
    python workflow.py part.stl --mode inspect --printer saturn

## One reference image

### End-to-end example from one photo to a slicer-ready resin STL

GPT coordinates local diffusion, Blender MCP and `resin_stl` MCP. This example
reconstructs a figure at 60 mm wide, then optimizes its orientation for a
Saturn 3 Ultra. The final file to open in VoxelDance Tango is `oriented.stl`.

Open Blender with its MCP add-on connected. Use a chat session with access
to PowerShell and both MCP servers. The example assumes the local models are
installed in `C:\Projects\3DPrintingWorkflow` and the resin server's configured
models folder is `C:\3DResin\resin-stl-mcp\models`. Adjust paths for your setup.

**Paste this request into GPT.** Give it the local path to one tightly framed
photo. The commands below explain what GPT runs. You only need to send the prompt.

> In `C:\Projects\3DPrintingWorkflow`, reconstruct `C:\Projects\3DPrintingWorkflow\models\figure.jpg` at 60 mm
> wide for a Saturn 3 Ultra. Run `python diffusion_views.py "C:\Projects\3DPrintingWorkflow\models\figure.jpg" --prepare`.
> Use Blender MCP `execute_blender_code` to call `blender_single.py`'s `build`
> with `shape="diffusion"`, printer `saturn` and width 60. Save the STL as
> `C:\3DResin\resin-stl-mcp\models\out\figure.stl`. Use `resin_stl` to call
> `inspect_stl` on `out/figure.stl`, then `optimize_orientation` on the same path with `top=1`,
> `export=true`, balanced profile, 218.88 × 122.88 × 260 mm and 0.05 mm layers.
> Inspect the exported STL using its relative path. Stop on failed checks.
> Reuse caches, keep images and logs local, and return only the final path,
> XYZ angles, final dimensions and check status, or the first failure.

#### How the request runs

**1. PowerShell prepares the views.** TripoSR predicts the shape, Zero123++
generates six color views and Depth Anything estimates their depths. The first
run can take several minutes. Later runs reuse cached predictions.

~~~powershell
Set-Location -LiteralPath 'C:\Projects\3DPrintingWorkflow'
New-Item -ItemType Directory -Force -Path 'C:\3DResin\resin-stl-mcp\models\out' | Out-Null
python diffusion_views.py "C:\Projects\3DPrintingWorkflow\models\figure.jpg" --prepare
~~~

**2. Blender fuses the views.** GPT passes the Python below as the `code`
argument to Blender MCP's `execute_blender_code`. The server forwards it to
the add-on in the open Blender session. Blender keeps an editable object and
exports the original STL directly into the resin server's models folder.

~~~python
import json
import runpy

build = runpy.run_path(r"C:\Projects\3DPrintingWorkflow\blender_single.py")["build"]
report = build(r"C:\Projects\3DPrintingWorkflow\models\figure.jpg", "saturn", width=60, shape="diffusion",
               out=r"C:\3DResin\resin-stl-mcp\models\out\figure.stl")
if not report.get("output"):
    raise RuntimeError("STL export failed. Check printer fit and mesh volume.")
print(json.dumps({k: report.get(k) for k in ("output", "method", "novel_fused", "warning", "fits_xyz", "volume_ok")}))
~~~

To run the Blender step manually, run step 1 in PowerShell. Then in Blender
choose **Scripting → Text Editor → New**, paste only the Python block and
click **Run Script**. On Windows, **Window → Toggle System Console** shows
the printed report. This also works if the chat client lacks the MCP tool.

**3. Inspect the original.** GPT calls `resin_stl.inspect_stl` with the JSON
arguments below. Resin MCP paths are relative to its models folder.

~~~json
{"path":"out/figure.stl"}
~~~

For this single solid, require one shell, watertight geometry, consistent
winding and zero degenerate faces. Check that the original X extent is 60 mm.
If a check fails, report it before optimizing.

**4. Optimize and export.** GPT calls `resin_stl.optimize_orientation`.
`top: 1` limits the returned ranking. `export: true` writes a separate rotated
STL, layer CSV and report while preserving `figure.stl`.

~~~json
{
  "path": "out/figure.stl",
  "settings": {
    "build_mm": ["218.88", "122.88", "260"],
    "layer_mm": 0.05,
    "profile": "balanced"
  },
  "top": 1,
  "export": true
}
~~~

**5. Verify and open the result.** Require `selected.fits_build` and
`verified.watertight` to be true. Take the actual absolute path in `files.stl`,
make it relative to the models folder and call `resin_stl.inspect_stl` again.
For example, replace the folder ID below with the one the server returned.

~~~json
{"path":"resin_results/0123456789abcdef/oriented.stl"}
~~~

Repeat the mesh checks and compare `extents_mm` with `verified.extents_mm`.
Rotation changes the XYZ extents. Report only `files.stl`, `selected.angles_xyz_deg`,
the final extents and pass/fail. Keep the ranking, images and layer data on disk.

The returned `oriented.stl` contains the part only. Preserve its orientation
and use [automatic resin supports](#automatic-resin-supports) below or add
supports in VoxelDance Tango.

If an earlier run stopped with “Too few consistent diffusion views”, rerun
step 2 with the same photo, seed and steps. The helper reuses cached predictions
and chooses a new numbered reference folder if needed. When fewer than two
generated views pass, it uses the 14 Blender depth maps alone. The report shows
`novel_fused: 0` and a warning. Check `views.json` for per-view rejection reasons.
To try new diffusion views, change the seed in both steps.

For a new reconstruction, use a fresh filename such as `figure_v2.stl` in
steps 2–4. To try another orientation profile, reuse the inspected original
and start at step 4. This skips diffusion and Blender entirely.

### Automatic resin supports

Use the lifted `oriented.stl` from step 5. A short GPT request for this step is

> Follow the README automatic resin supports workflow on the optimized STL.
> Use Blender MCP and resin_stl MCP, 0.05 mm layers and the Saturn profile.
> Return only the verified supported STL path, before/after island counts,
> blocked contacts and mesh status. Keep the original.

1. Use `resin_stl.inspect_stl`, then `resin_stl.estimate_supports`, with the
   same relative path. The latter estimates contacts and volume. Match the
   settings to the optimizer, with no extra rotation. This example assumes
   5 mm lift, 45° overhang, 2.5 mm spacing and 0.8 mm minimum post diameter.
2. From the project directory in PowerShell, run the planner. Replace the
   sample ID with the actual result ID. Each job needs a new folder.

~~~powershell
python -m pip install -r requirements-resin.txt  # fresh environment only
$part = 'C:\3DResin\resin-stl-mcp\models\resin_results\0123456789abcdef\oriented.stl'
python resin_supports.py plan $part resin-job --layer .05 --spacing 2.5 --diameter .8 --overhang 45
~~~

The pipeline applies the same three settings. `--supports auto` plans with
2.5 mm spacing, a 0.8 mm post and a 45° overhang unless `--supports-spacing`,
`--supports-diameter` or `--supports-overhang` say otherwise.

3. Pass this Python block to Blender MCP `execute_blender_code`. It checks
   post paths against the part, routes angled arms around obstructions
   and adds feet, tapered tips and diagonal braces.

~~~python
import json, runpy
from pathlib import Path
root = Path(r"C:\Projects\3DPrintingWorkflow")
resin = runpy.run_path(str(root / "blender_resin.py"))
print(json.dumps(resin["generate"](root / "resin-job")))
~~~

4. In PowerShell, join the supports to the part, check the bed fit, reload
   the binary STL and scan its cross-sections. Only use `supported.stl` after
   a successful finish. Copy it next to the original for MCP inspection.

~~~powershell
python resin_supports.py finish resin-job --printer saturn
if ($LASTEXITCODE -eq 0) {
    $dest = Join-Path (Split-Path -Parent $part) 'supported.stl'
    [System.IO.File]::Copy((Resolve-Path 'resin-job\supported.stl').Path, $dest, $false)
}
~~~

5. Call `resin_stl.inspect_stl` on the relative `resin_results/<id>/supported.stl`.
   Confirm one watertight shell, consistent winding and zero degenerate faces.
   To see the part and posts separately, run `resin["preview"](root / "resin-job")`
   at the end of the Blender block after replacing the generate call.

For detection alone, run `python resin_supports.py scan $part --layer .05 --report islands.json`.
The detector checks every layer midpoint from Z=0 and follows each region
through the layers. A region that shares too little with the layer below
starts a new fragment, and a fragment needs a post once it reaches 0.2 mm²,
about 0.5 mm across. Anything smaller is debris the printer cannot hold.
Layer 1 is on the plate and needs no post. Every fragment is listed once, at
the first layer large enough to print.
`plan.json` lists island starts, `routes.json` identifies blocked
contacts and any posts anchored to the model, and `inspection.json` reports
the final scan. A blocked optional contact needs review even when no islands
remain. A blocked island contact stops generation.

In Tango, keep the supported model on the plate at its exported orientation
and layer height. Skip automatic support generation. Preview the actual
sliced layers, contact strength, clearance, suction and drainage. A geometric
overlap check cannot establish peel strength or detect every rasterized island.

### Local diffusion and Blender fusion

The helper also generates missing predictions, which can block Blender during
the first run. Keep the same seed (42) and steps (28) to reuse them. Change
--seed and the matching seed= to try a new inference. Width, thickness, detail
and output paths can change without regenerating images.

The new output folder contains novel_*.png color views, anchor_*.npy Blender
depths, corrected depths for registered views, and the original 14 reference
pairs. views.json stores the six perspective cameras under novel, including
rejection reasons. Only the final JSON summary needs to cross MCP.

[Zero123++ v1.2](https://github.com/SUDO-AI-3D/zero123plus#updates-v12)
predicts six viewpoints with a 30° field of view.
[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
estimates relative depth for each. Blender casts rays from those cameras.
The workflow aligns silhouettes, fits inverse depth to Blender's coordinate
frame and adds weighted depth residuals to the existing fusion. At least two
views must agree with the reference geometry. Set detail=0 to disable color
displacement. Corrections are bounded near the original surface. Hidden
features are inferred and major missing parts may remain missing.

For a fresh install, complete the photo setup below, including a matching
torchvision build for the installed PyTorch version, then run

    python setup_diffusion.py

The project stores pinned model files under .photo-runtime/zero123plus.
Inference is local. No photographs are sent to a hosted model.

### Multiview fusion in Blender

From the project directory, cache the photograph and its mirrored prediction
once. This keeps model loading outside Blender. Skip this command if both
predictions are cached at the same resolution.

    python learned_photo.py "C:\Projects\3DPrintingWorkflow\models\figure.jpg" --multiview

Use the [Blender Python step](#how-the-request-runs) with this block.

    import json, runpy
    build = runpy.run_path(r"C:\Projects\3DPrintingWorkflow\blender_single.py")["build"]
    print(json.dumps(build(r"C:\Projects\3DPrintingWorkflow\models\figure.jpg", "saturn", width=60, shape="multiview", detail=.45)))

The default outputs are figure.stl, an editable Blender object, and a new
figure_views folder. Use out= and references= for new output paths and
keep=False to skip the scene object. Each view has an RGBA grayscale PNG
and a first-hit depth array. views.json records their orthographic cameras.
Keep images on disk and return just the JSON report. For faster drafts use
--samples 128 and samples=128 in both steps.

The workflow aligns two predictions by foreground overlap, favors the original
on the front, then samples the combined surface on a finer grid. Blender
captures six axis views and eight oblique views in one coordinate frame.
Fusion weights depth by viewing angle and surface distance. Occluded areas
retain the learned shape. The detail setting controls how much predicted
color contrast affects geometry. Set it to zero for shape alone.

These are synthetic viewpoints of one estimate. The reported prediction_iou
measures agreement between the two predictions. It cannot measure accuracy
against the real back. Use measured multiview references below when available.

### Real photographs

For complex objects, use shape="learned". The local model is installed on this
machine. Start a new photo in PowerShell before opening the Blender job so the
first prediction can run without blocking the Blender window.

    python learned_photo.py "C:\Projects\3DPrintingWorkflow\models\figure.jpg"

Use the [Blender Python step](#how-the-request-runs) with this block.

    import json, runpy
    build = runpy.run_path(r"C:\Projects\3DPrintingWorkflow\blender_single.py")["build"]
    print(json.dumps(build(r"C:\Projects\3DPrintingWorkflow\models\figure.jpg", "saturn", width=60, shape="learned", detail=.45)))

The helper also runs prediction itself if needed. For a local draft use

    python workflow.py "figure.jpg" --mode single --shape learned --printer saturn --width 60

Choose one clear subject. U²-Net isolates it, or use a transparent cutout
to control the outline. TripoSR predicts a 3D density and color field that
can include undercuts, asymmetric backs and overlapping parts. Extraction
keeps the largest connected solid, fills sealed cavities and retains open
passages. Check the discarded component count and inspect all sides.
The unseen geometry is a prediction. Small parts and openings may be lost.

Detail ranges from 0 to 1. Set detail=0 (CLI --detail 0) for learned geometry
alone. Higher values use local variations in the predicted 3D color to accent
surface features. Painted patterns or shadows can become bumps. Use a new
output path for each version. STL carries geometry only.

Inputs stay local. The prediction cache in .photo-runtime/cache is keyed by
photo content and sample count (48–384, default 192). Keep the same samples
when adjusting width, thickness or detail to skip inference. A 192 sample
cache takes about 54 MiB and can be removed to reclaim space.

For a fresh installation use Python 3.11–3.13 and Git. Install the appropriate
PyTorch build first for CUDA. CPU inference is supported. Use one ONNX Runtime
package, omitting onnxruntime if onnxruntime-gpu is already installed.

    python -m pip install -r requirements-photo.txt
    python setup_photo.py

Setup downloads the [TripoSR source](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871),
[weights](https://huggingface.co/stabilityai/TripoSR), DINO configuration,
and segmentation weights if needed. Model packages stay under .photo-runtime.

### Silhouettes

Use the [Blender Python step](#how-the-request-runs) with absolute paths.

    import json, runpy
    build = runpy.run_path(r"C:\Projects\3DPrintingWorkflow\blender_single.py")["build"]
    print(json.dumps(build(r"C:\Projects\3DPrintingWorkflow\models\jug.png", "saturn", width=60)))

This creates an editable object and a checked STL beside the image. Blender
refines the surface, recalculates normals and restores dimensions. The helper
calls local Python for inference and preflight. Pass python= with the path to
your Python executable if Blender uses a different PATH. Set keep=False for STL
only, out= for a new STL path, or thickness= for a known overall depth in mm.
The image and mesh stay local. Only the compact report comes back through MCP.

For a draft without the Blender refinement step, run in PowerShell.

    python workflow.py jug.png --mode single --printer saturn --width 60
    python workflow.py jug.png --mode single --shape inflate --thickness 35 --printer saturn --out fitted.stl

Use a straight-on image of one upright object with clear margins and an
uncluttered background. Transparency gives the most control. Otherwise the
largest connected subject is identified by contrast with the border color.
The threshold sets minimum alpha or four times minimum RGB channel contrast.
Lower it for faint edges. Use 16-384 samples (default 192).

The default shape="auto" revolves a nearly symmetric continuous profile about
its vertical axis. Other outlines use "inflate", fitting overlapping balls
inside the silhouette to give narrow features less depth and preserve visible
holes. Override with shape="revolve" or shape="inflate" in Blender or --shape
on the CLI. Both infer a solid, including the back and underside. A photograph
cannot establish hidden cavities, surface markings or true depth. Check the
assumed shape before printing. Use additional views for better constraints.

## Multiview reconstruction

    python workflow.py front.png --mode reconstruct --right right.png --top top.png --width 60 --printer saturn --out part.stl

Use orthographic silhouettes of the same object upright. Front looks along +Y
with +X to the right. Right looks along -X with +Y to the right. Optional top
looks down with +Y up and +X to the right. Use transparent backgrounds or dark
objects on white. With transparency, alpha >= 128 is solid. Otherwise grayscale
< 128 is solid. Adjust with --threshold. Margins are cropped independently.
Front sets width and height proportions, right sets depth relative to height,
and top is fitted to those bounds. Width sets the final X dimension in mm.

The visual hull is the intersection of all silhouettes. It preserves visible
openings but fills recesses hidden in every outline. For more angles, supply a
JSON manifest with paths relative to it. These images keep their margins.

    python workflow.py views.json --mode reconstruct --printer kobra --width 80

    {"views":[{"file":"front.png","azimuth":0},
              {"file":"diagonal.png","azimuth":45},
              {"file":"right.png","azimuth":90},
              {"file":"top.png","azimuth":0,"elevation":90}]}

Frame all square orthographic views at the same scale and center. The image
spans one world unit, with the subject inside [-0.5,0.5] on XYZ. Leave clearance
on all sides. Angles are degrees. For calibrated photos, replace angles with
"projection", a 3x4 array mapping [x,y,z,1] to [u*w,v*w,w] with positive w.
Pixel centers start at (0,0) at top left. Use undistorted, segmented images.
Camera poses are supplied by the caller. Uncalibrated snapshots need preparation.

Reconstruction uses 192 samples by default (16-384). Doubling resolution
requires roughly eight times the grid memory. Check thin features in the slicer.

## Blender and resin_stl MCP

For recesses, use the [Blender Python step](#how-the-request-runs) with the intended meshes
selected and a new destination folder. Only the manifest path returns to chat.

    import runpy
    capture = runpy.run_path(r"C:\Projects\3DPrintingWorkflow\blender_views.py")["capture"]
    print(capture(r"C:\Projects\3DPrintingWorkflow\part_views"))

Run in PowerShell from the project folder using the desired physical width.

    python workflow.py part_views\views.json --mode reconstruct --printer saturn --width 60 --out part.stl

Capture raycasts six axis views of evaluated geometry without changing the scene.
Each square .npy map records first-hit distance from the near face of the unit
cube (NaN for misses). Fusion removes space in front of visible surfaces.
Occluded interiors are inferred solid.

For resin orientation write the STL under the existing server's authorized models
folder. Pass its relative path to inspect_stl, then optimize_orientation with
the printer build limits. Inspect the returned orientation and supports in the slicer.

## Reliefs and checks

Photo mode maps darkness to height. Logo mode produces flat raised regions.
`--depth 2 --base 2` gives up to 2 mm relief above 2 mm of backing.

| Backing | Files | Geometry |
|---|---|---|
| `--platform fused` | `name.stl` | One solid with a rectangular base. Transparent pixels are composited on white. |
| `--platform separate` | `name.stl` and `name-platform.stl` | Only foreground in the first file. Its underside is at Z=base, aligned to the top of the second file. Both must pass preflight before either is written. |
| `--platform none` | `name.stl` | The same foreground with its underside at Z=0. No backing file. |

For separate or none, use a transparent PNG for an exact outline with holes.
Alpha values of 128 or higher select the foreground. For an opaque photo,
use a white background. The default mask removes exterior pixels with brightness
245 or higher while preserving white details enclosed by the outline. Adjust
`--threshold` for off-white backgrounds. Inside this mask the thinnest photo
areas are 0.6 mm or the requested depth if smaller. An opaque logo selects
pixels darker than `--threshold` (default 128) and retains holes. Multiple
disconnected regions produce multiple shells.

`--width` scales the original canvas. At width 60 and 384 samples, the
`mariotest.png` cutout measures about 49.33 × 64.79 × 2 mm and the separate
backing measures 60 × 73.18 × 2 mm. Regenerate from the image to remove the
thin rectangular sheet in exports from older versions. Choose a fresh
`--out` or use the pipeline's automatic job folder.

The JSON report checks current XYZ extents in mm against nominal build volumes.
Saturn 3 Ultra 218.88 x 122.88 x 260. Kobra 3 250 x 250 x 260.
Exit 1 indicates a failed size or volume check. Check stderr for other errors.
Volume checks cover closure, winding and positive volume. They cannot rule out
self-intersections, thin features, suction cups or unsupported islands.
Inspect final orientation, supports and clearance including raft or brim in
VoxelDance Tango for Saturn or PrusaSlicer for Kobra before printing.
No slicing or printer control is performed.
