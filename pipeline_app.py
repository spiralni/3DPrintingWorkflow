"""Desktop front end for the one-command pipeline in pipeline.py."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT / "pipeline.py"

RELIEF_MODES = ("photo", "logo")
BLENDER_MODES = ("figurine", "diffusion", "multiview")
MODES = ("photo", "logo", "single", "reconstruct", "inspect") + BLENDER_MODES
BEDS = {"saturn": "218.88 x 122.88 x 260 mm", "kobra": "250 x 250 x 260 mm"}

# Controls each mode accepts. Anything else is disabled and left out of the command.
FIELDS = {
    "photo": ("width", "base", "depth", "samples", "threshold", "platform", "quality",
              "validate", "optimize", "supports", "layer"),
    "logo": ("width", "base", "depth", "samples", "threshold", "platform", "quality",
             "validate", "optimize", "supports", "layer"),
    "single": ("width", "samples", "threshold", "shape", "thickness", "detail", "quality",
               "validate", "optimize", "supports", "layer"),
    "reconstruct": ("width", "samples", "threshold", "right", "top", "quality",
                    "validate", "optimize", "supports", "layer"),
    "inspect": ("quality", "validate", "optimize", "supports", "layer"),
    "figurine": ("width", "thickness", "detail", "samples", "quality",
                  "parts", "qwen", "qwen_refresh", "vision", "vision_passes", "rear",
                  "vector_details", "compare", "blender", "validate",
                  "optimize", "supports", "layer"),
    "diffusion": ("width", "thickness", "detail", "samples", "quality", "seed", "steps",
                  "compare", "blender", "validate", "optimize", "supports", "layer"),
    "multiview": ("width", "thickness", "detail", "samples", "quality", "compare",
                  "blender", "validate", "optimize", "supports", "layer"),
}

# Longest grid dimension each mode accepts.
SAMPLE_LIMITS = {"photo": (2, 1024), "logo": (2, 1024), "single": (16, 384),
                 "reconstruct": (16, 384), "figurine": (48, 384),
                 "diffusion": (48, 384), "multiview": (48, 384)}

QUALITY_SAMPLES = {"draft": 64, "standard": 128, "high": 192}
FIGURINE_SAMPLES = {"draft": 112, "standard": 208, "high": 320}

# Field names as the user sees them, for error messages.
LABELS = {"width": "Width", "base": "Base", "depth": "Relief depth", "thickness": "Overall depth",
          "detail": "Detail", "layer": "Layer height", "threshold": "Threshold",
          "samples": "Samples", "seed": "Seed", "steps": "Steps",
          "vision_passes": "Vision passes", "refine_passes": "Refine passes",
          "supports_spacing": "Post spacing", "supports_diameter": "Post diameter",
          "supports_overhang": "Overhang angle"}

# Numeric fields checked on blur.
NUMERIC_FIELDS = ("width", "base", "depth", "thickness", "detail", "layer",
                   "threshold", "samples", "seed", "steps", "vision_passes",
                   "refine_passes", "supports_spacing", "supports_diameter",
                   "supports_overhang")

# Colour tokens. Every pair below clears 4.5:1 against its background.
BG = "#eef0f4"
SURFACE = "#ffffff"
TEXT = "#16191d"
MUTED = "#5c6370"
BORDER = "#c9ced6"
PRIMARY = "#1f6feb"
PRIMARY_ACTIVE = "#1a5fd0"
DANGER = "#c0392b"
DANGER_ACTIVE = "#96271b"
ERROR = "#b3261e"
OK = "#1a7f37"


class FieldError(ValueError):
    """A problem with one field of the form."""

    def __init__(self, message, field=None):
        super().__init__(message)
        self.field = field


class Problem(str):
    """A message about the command that remembers the field it belongs to."""

    def __new__(cls, message, field=None):
        obj = super().__new__(cls, message)
        obj.field = field
        return obj


def default_samples(mode, quality):
    if mode == "figurine":
        return FIGURINE_SAMPLES[quality]
    return QUALITY_SAMPLES[quality] * (2 if mode in RELIEF_MODES else 1)


def reveal(path):
    """Open a file or folder in the desktop file manager."""
    path = Path(path)
    if not path.exists():
        return
    if os.name == "nt":
        if path.is_dir():
            os.startfile(str(path))
        else:
            subprocess.run(["explorer", "/select,", str(path)], check=False)
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.run([opener, str(path)], check=False)


class App(tk.Tk):
    """Runs one pipeline job at a time and shows its JSON summary."""

    def __init__(self):
        super().__init__()
        self.title("3D printing pipeline")
        self.minsize(940, 660)
        self.vars = {}
        self.rows = {}
        self.errors = {}
        self.tab_of = {}
        self.pages = []
        self.allowed = set()
        self.mode = None
        self.process = None
        self.messages = queue.Queue()
        self.summary = None
        self.started_at = 0.0
        self.ticks = 0
        self._theme()
        self._build()
        self._sync()
        self._preview()
        self._fit()

    # ----------------------------------------------------------------- theme

    def _theme(self):
        """One place for every colour, size and state of the interface."""
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BG, foreground=TEXT)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("TLabelframe", background=BG, borderwidth=1, relief="solid")
        style.configure("TLabelframe.Label", background=BG, foreground=TEXT,
                        font=("Segoe UI", 10, "bold"))
        style.configure("TButton", background=SURFACE, foreground=TEXT, padding=(12, 6),
                        borderwidth=1, relief="solid")
        style.map("TButton",
                  background=[("disabled", "#e3e6ea"), ("pressed", "#d6dbe3")],
                  foreground=[("disabled", "#9aa1a9")])
        style.configure("Primary.TButton", background=PRIMARY, foreground=SURFACE,
                        font=("Segoe UI", 10, "bold"), padding=(20, 7))
        style.map("Primary.TButton",
                  background=[("disabled", "#a9c4ec"), ("pressed", PRIMARY_ACTIVE)],
                  foreground=[("disabled", "#eef3fb")])
        style.configure("Danger.TButton", foreground=DANGER, padding=(12, 6))
        style.map("Danger.TButton",
                  foreground=[("disabled", "#b9bec6"), ("pressed", DANGER_ACTIVE)])
        style.configure("TEntry", fieldbackground=SURFACE, foreground=TEXT,
                        insertcolor=TEXT, padding=4)
        style.map("TEntry", foreground=[("disabled", "#8f959d")],
                  fieldbackground=[("disabled", "#e9ebef")])
        style.configure("TCombobox", fieldbackground=SURFACE, foreground=TEXT,
                        arrowcolor=TEXT, padding=4)
        style.map("TCombobox", foreground=[("disabled", "#8f959d")],
                  fieldbackground=[("disabled", "#e9ebef")],
                  arrowcolor=[("disabled", "#9aa1a9")])
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        style.map("TCheckbutton", foreground=[("disabled", "#9aa1a9")])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 7), background="#e3e6ec",
                        foreground=MUTED, borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected", SURFACE)],
                  foreground=[("selected", TEXT), ("active", TEXT)],
                  expand=[("selected", (0, 0, 0, 0))])
        style.configure("TProgressbar", background=PRIMARY, troughcolor="#dfe3ea",
                        borderwidth=0, thickness=6)
        style.configure("TPanedwindow", background=BG)
        style.configure("Status.TLabel", background=BG, foreground=MUTED)
        style.configure("StatusOk.TLabel", background=BG, foreground=OK)
        style.configure("StatusError.TLabel", background=BG, foreground=ERROR)
        style.configure("Error.TLabel", background=BG, foreground=ERROR)
        style.configure("Link.TLabel", background=BG, foreground=PRIMARY)

    # ---------------------------------------------------------------- layout

    def _next(self, parent):
        row = getattr(parent, "_row", 0)
        parent._row = row + 1
        return row

    def _tab(self, book, text, height=180):
        """A notebook tab whose content scrolls when the page is too short."""
        tab = ttk.Frame(book)
        book.add(tab, text=text)
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)
        view = ttk.Frame(tab)
        view.grid(row=0, column=0, sticky="nsew")
        view.rowconfigure(0, weight=1)
        view.columnconfigure(0, weight=1)
        canvas = tk.Canvas(view, highlightthickness=0, borderwidth=0,
                           background=BG, height=height)
        bar = ttk.Scrollbar(view, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        inner = ttk.Frame(canvas, padding=10)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")

        def fit(_event=None):
            canvas.itemconfigure(window, width=canvas.winfo_width())
            box = canvas.bbox("all")
            canvas.configure(scrollregion=box)
            if box and box[3] > canvas.winfo_height():
                bar.grid()
            else:
                bar.grid_remove()

        def wheel(event):
            return self._scroll(canvas, event)

        inner.bind("<Configure>", fit)
        canvas.bind("<Configure>", fit)
        inner.bind("<MouseWheel>", wheel)
        canvas.bind("<MouseWheel>", wheel)
        bar.bind("<MouseWheel>", wheel)
        self.pages.append((canvas, inner))
        return inner

    def _scroll(self, canvas, event):
        """Scroll the page under the pointer. Deltas below one notch accumulate."""
        total = getattr(canvas, "_wheel", 0) + getattr(event, "delta", 0)
        steps = int(total / 120)
        canvas._wheel = total - steps * 120
        if steps:
            canvas.yview_scroll(-steps, "units")
        return "break"

    def _bind_wheel(self):
        """The wheel reaches the widget under the pointer, so every page child needs it."""
        for canvas, inner in self.pages:
            stack = [inner]
            while stack:
                widget = stack.pop()
                widget.bind("<MouseWheel>", lambda event, c=canvas: self._scroll(c, event))
                stack.extend(widget.winfo_children())

    def _field(self, parent, key, label, value, kind="entry", choices=(), hint="",
               horizontal=False, label_width=24, browse=None, tab=None):
        frame = ttk.Frame(parent)
        if horizontal:
            frame.pack(side="left", padx=(0, 16), pady=4)
        else:
            frame.grid(row=self._next(parent), column=0, sticky="ew", pady=4)
        frame.columnconfigure(2, weight=1)
        width = getattr(parent, "_label_width", label_width)
        ttk.Label(frame, text=label, width=width, anchor="w").grid(row=0, column=0, sticky="w")
        var = tk.StringVar(value=value)
        self.vars[key] = var
        if kind == "combo":
            widget = ttk.Combobox(frame, textvariable=var, values=list(choices),
                                  state="readonly", width=20)
            base = "readonly"
        else:
            widget = ttk.Entry(frame, textvariable=var, width=22)
            base = "normal"
        widget.grid(row=0, column=1, sticky="w")
        note = ttk.Label(frame, text=hint, foreground=MUTED)
        note.grid(row=0, column=2, sticky="w", padx=(12, 0))
        if browse:
            ttk.Button(frame, text="Browse", command=browse).grid(row=0, column=3, padx=(12, 0))
        self.rows[key] = (frame, widget, base, note)
        self.tab_of[key] = tab
        self._add_error_label(frame, key)
        if key in NUMERIC_FIELDS:
            widget.bind("<FocusOut>", lambda _e, k=key: self._validate_field(k))
        return widget

    def _check(self, parent, key, label, value=False, hint="", tab=None):
        frame = ttk.Frame(parent)
        frame.grid(row=self._next(parent), column=0, sticky="ew", pady=4)
        frame.columnconfigure(1, weight=1)
        var = tk.BooleanVar(value=value)
        self.vars[key] = var
        widget = ttk.Checkbutton(frame, text=label, variable=var)
        widget.grid(row=0, column=0, sticky="w")
        note = ttk.Label(frame, text=hint, foreground=MUTED)
        note.grid(row=0, column=1, sticky="w", padx=(12, 0))
        self.rows[key] = (frame, widget, "normal", note)
        self.tab_of[key] = tab
        self._add_error_label(frame, key)
        return widget

    def _add_error_label(self, frame, key):
        """Room for a message under the field, collapsed until something is wrong."""
        label = ttk.Label(frame, text="", style="Error.TLabel", justify="left",
                          wraplength=460)
        self.errors[key] = label
        label.grid_remove()

    def _build(self):
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        # The form takes most of the spare height; the log panes keep a smaller share.
        outer.rowconfigure(3, weight=3)
        outer.rowconfigure(6, weight=2)

        self.error_box = ttk.LabelFrame(outer, text="Fix before running", padding=8)
        self.error_box.columnconfigure(0, weight=1)
        self.error_list = ttk.Frame(self.error_box)
        self.error_list.grid(row=0, column=0, sticky="ew")
        self.error_box.grid_remove()

        source = ttk.LabelFrame(outer, text="Source", padding=8)
        source.grid(row=1, column=0, sticky="ew")
        source.columnconfigure(0, weight=1)
        self._field(source, "source", "Source image or STL", "",
                    hint="PNG, JPG, JSON manifest or STL", browse=self.choose_source)
        self._field(source, "out", "Output STL (optional)", "",
                    hint="Blank writes final.stl in a fresh jobs folder",
                    browse=self.choose_out)

        row = ttk.Frame(outer)
        row.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self._field(row, "mode", "Mode", "photo", kind="combo", choices=MODES,
                    horizontal=True, label_width=8)
        self._field(row, "printer", "Printer", "saturn", kind="combo", choices=tuple(BEDS),
                    horizontal=True, label_width=8)
        self._field(row, "blender", "Blender", "background", kind="combo",
                    choices=("background", "mcp"), horizontal=True, label_width=8)

        book = ttk.Notebook(outer)
        book.grid(row=3, column=0, sticky="nsew", pady=(8, 0))
        self.book = book

        model = self._tab(book, "Model")
        model.columnconfigure(0, weight=1, uniform="model")
        model.columnconfigure(1, weight=1, uniform="model")
        left = ttk.Frame(model)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        left._label_width = 19
        left.columnconfigure(0, weight=1)
        right = ttk.Frame(model)
        right.grid(row=0, column=1, sticky="nsew")
        right._label_width = 19
        right.columnconfigure(0, weight=1)
        self._field(left, "width", "Width (mm)", "100", hint="Full X size", tab="model")
        self._field(left, "base", "Base (mm)", "2", hint="--base, relief", tab="model")
        self._field(left, "depth", "Relief depth (mm)", "2", hint="--depth, relief",
                    tab="model")
        self._field(left, "thickness", "Overall depth (mm)", "", hint="--thickness",
                    tab="model")
        self._field(left, "detail", "Detail (0-1)", "", hint="--detail", tab="model")
        self._field(left, "threshold", "Threshold (1-255)", "", hint="Blank uses the default",
                    tab="model")
        self._field(right, "samples", "Samples", "", hint="Blank uses the quality",
                    tab="model")
        self._field(right, "shape", "Shape prior", "auto",
                    kind="combo", choices=("auto", "revolve", "inflate", "learned"),
                    tab="model")
        self._field(right, "platform", "Platform", "fused",
                    kind="combo", choices=("fused", "separate", "none"), tab="model")
        self._field(right, "right", "Right silhouette", "", hint="--right", tab="model")
        self._field(right, "top", "Top silhouette", "", hint="--top", tab="model")

        stage = self._tab(book, "Pipeline")
        stage.columnconfigure(0, weight=1)
        self._field(stage, "quality", "Quality", "high",
                    kind="combo", choices=("draft", "standard", "high"),
                    hint="Sets the sample count", tab="stage")
        self._field(stage, "seed", "Seed", "42", hint="Diffusion or novel views", tab="stage")
        self._field(stage, "steps", "Steps", "28", hint="Diffusion or novel views",
                    tab="stage")
        self._field(stage, "layer", "Layer height (mm)", "0.05", hint="0.005 to 0.25",
                    tab="stage")
        self._field(stage, "parts", "Parts guide (JSON)", "", hint="--parts, figurine or saved pose for sculpt",
                    tab="stage")
        self._field(stage, "fuse_views", "Fuse views", "",
                    hint="--fuse-views, Phase 5 references.json path or auto",
                    tab="stage")
        self._field(stage, "reference_image", "Original drawing", "",
                    hint="--reference-image, matching front drawing for Inspect",
                    tab="stage")

        flags = self._tab(book, "Flags")
        flags.columnconfigure(0, weight=1)
        self._check(flags, "validate", "--validate", True,
                    "Reload each STL and check the shell", tab="flags")
        self._check(flags, "compare", "--compare", False,
                    "Render the STL beside the drawing", tab="flags")
        self._check(flags, "optimize", "--optimize", False,
                    "Orient with resin_stl, Saturn only", tab="flags")
        self._field(flags, "supports", "Supports", "none", kind="combo",
                    choices=("none", "auto"), hint="auto implies --optimize", tab="flags")
        self._field(flags, "supports_spacing", "Post spacing (mm)", "2.5",
                    hint="--supports-spacing, 1 to 10", tab="flags")
        self._field(flags, "supports_diameter", "Post diameter (mm)", "0.8",
                    hint="--supports-diameter, 0.6 to 2", tab="flags")
        self._field(flags, "supports_overhang", "Overhang angle (deg)", "45",
                    hint="--supports-overhang, below 90", tab="flags")
        self._check(flags, "qwen", "Automatic guide", False, "--qwen, figurine only",
                    tab="flags")
        self._field(flags, "llm", "Vision LLM", "qwen", kind="combo",
                    choices=("qwen","minimax","hybrid"),
                    hint="MiniMax and hybrid can send images to api.minimax.io", tab="flags")
        self._field(flags, "llm_model", "MiniMax model", "MiniMax-M3.1-Flash", kind="combo",
                    choices=("MiniMax-M3.1-Flash","MiniMax-M4"),
                    hint="Version used by minimax and hybrid", tab="flags")
        self._check(flags, "qwen_refresh", "--qwen-refresh", False,
                    "Bypass cached model choices", tab="flags")
        self._check(flags, "vision", "--vision", False,
                    "MobileSAM, VTracer and DINOv2 with a guide", tab="flags")
        self._field(flags, "vision_passes", "Vision passes", "", hint="1 to 5, blank uses 3",
                    tab="flags")
        self._check(flags, "rear", "--rear", False,
                    "Infer rear character volumes with the LLM and MobileSAM", tab="flags")
        self._check(flags, "pose", "--pose", False,
                    "Build jointed arms and legs from a biped guide", tab="flags")
        self._check(flags, "neural", "--neural", False,
                    "Local TripoSR on the drawing, optionally fitted to a guide or inspected STL", tab="flags")
        self._check(flags, "optimize_geometry", "--optimize-geometry", False,
                    "Fit depth and normals from Fuse views or generate views automatically", tab="flags")
        self._check(flags, "sculpt", "--sculpt", False,
                    "Polish surfaces, preserve creases and shape joints with a pose guide", tab="flags")
        self._check(flags, "refine_face", "--refine-face", False,
                    "Fit rounded eyes and a detected moustache from a frontal drawing", tab="flags")
        self._check(flags, "novel_views", "--novel-views", False,
                    "Zero123++ references for figurines or inspected STLs", tab="flags")
        self._check(flags, "refine_360", "--refine-360", False,
                    "LLM and DINOv2 refinement until progress stops", tab="flags")
        self._field(flags, "refine_passes", "Refine passes", "",
                    hint="1 or more, blank runs until progress stops", tab="flags")
        self._field(flags, "vector_details", "Vector details", "auto", kind="combo",
                    choices=("auto", "on", "off"),
                    hint="Traced badge lettering: auto, on or off", tab="flags")
        self._bind_wheel()

        command = ttk.LabelFrame(outer, text="Command", padding=8)
        command.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        command.columnconfigure(0, weight=1)
        self.command = tk.Text(command, height=2, wrap="word", font=("Consolas", 10),
                               relief="flat", background=SURFACE, foreground=TEXT,
                               highlightthickness=1, highlightbackground=BORDER,
                               padx=8, pady=6)
        self.command.grid(row=0, column=0, sticky="ew")
        self.command.configure(state="disabled")
        ttk.Button(command, text="Copy", command=self.copy_command).grid(row=0, column=1,
                                                                        padx=(8, 0), sticky="n")

        bar = ttk.Frame(outer)
        bar.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.run_button = ttk.Button(bar, text="Run", command=self.start,
                                     style="Primary.TButton")
        self.run_button.pack(side="left")
        self.stop_button = ttk.Button(bar, text="Stop", command=self.stop,
                                      state="disabled", style="Danger.TButton")
        self.stop_button.pack(side="left", padx=(8, 0))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=12)
        self.output_button = ttk.Button(bar, text="Open output", command=self.open_output,
                                        state="disabled")
        self.output_button.pack(side="left")
        self.report_button = ttk.Button(bar, text="Open report", command=self.open_report,
                                        state="disabled")
        self.report_button.pack(side="left", padx=6)
        self.compare_button = ttk.Button(bar, text="Open comparison",
                                          command=self.open_comparison, state="disabled")
        self.compare_button.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=110)
        self.progress.pack_forget()
        self.state = tk.StringVar(value="Ready")
        self.state_label = ttk.Label(bar, textvariable=self.state, style="Status.TLabel")
        self.state_label.pack(side="right", padx=12)
        ttk.Label(bar, text="Ctrl+Enter runs", foreground=MUTED, width=15, anchor="e",
                  style="Status.TLabel").pack(side="right", padx=(0, 12))

        panes = ttk.PanedWindow(outer, orient="horizontal")
        panes.grid(row=6, column=0, sticky="nsew", pady=(8, 0))
        log_box = ttk.LabelFrame(panes, text="Log", padding=4)
        sum_box = ttk.LabelFrame(panes, text="Summary", padding=4)
        panes.add(log_box, weight=3)
        panes.add(sum_box, weight=2)
        self.log = self._console(log_box, 70)
        self.summary_text = self._console(sum_box, 50)
        self._set_text(self.log, "No job yet. Run the pipeline to see its output here.")
        self._set_text(self.summary_text, "No job yet. Run the pipeline to see its result here.")

        for key in ("mode", "printer", "blender", "shape", "platform", "quality", "supports", "llm"):
            self.vars[key].trace_add("write", lambda *_: self._sync())
        for key in ("qwen", "qwen_refresh", "optimize", "novel_views", "vision", "rear", "refine_360"):
            self.vars[key].trace_add("write", lambda *_: self._sync())
        self.vars["fuse_views"].trace_add("write", lambda *_: self._follow_blender())
        self.vars["pose"].trace_add("write", lambda *_: self._follow_blender())
        self.vars["neural"].trace_add("write", lambda *_: self._follow_blender())
        self.vars["sculpt"].trace_add("write", lambda *_: self._follow_blender())
        self.vars["refine_face"].trace_add("write", lambda *_: self._follow_blender())
        self.vars["optimize_geometry"].trace_add("write", lambda *_: self._follow_blender())
        for var in self.vars.values():
            var.trace_add("write", lambda *_: self._preview())
        self.bind("<Control-Return>", lambda _e: self.start())
        self.bind("<Escape>", lambda _e: self.stop())
        self.bind("<Control-o>", lambda _e: self.choose_source())
        self.after(120, self._poll)

    # ----------------------------------------------------------------- text

    def _console(self, parent, width):
        """A read-only pane that scrolls both ways."""
        frame = ttk.Frame(parent)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        text = tk.Text(frame, wrap="none", height=6, width=width, font=("Consolas", 10),
                       relief="flat", background=SURFACE, foreground=TEXT,
                       highlightthickness=1, highlightbackground=BORDER, padx=6, pady=4)
        scroll = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(xscrollcommand=scroll.set)
        text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=1, column=0, sticky="ew")
        frame.pack(fill="both", expand=True)
        return text

    def _set_text(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        if text:
            widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _append_text(self, widget, text):
        widget.configure(state="normal")
        widget.insert("end", text)
        widget.see("end")
        widget.configure(state="disabled")

    # ------------------------------------------------------------- behaviour

    def _fit(self):
        """Open at the size the layout needs, centred on the screen."""
        self.update_idletasks()
        width = max(940, min(self.winfo_reqwidth() + 24, self.winfo_screenwidth() - 60))
        height = max(660, min(self.winfo_reqheight() + 24, self.winfo_screenheight() - 90))
        x = max(0, (self.winfo_screenwidth() - width) // 2)
        y = max(0, (self.winfo_screenheight() - height) // 3)
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _follow_blender(self):
        """Use the live add-on for a fusion and a clean process otherwise."""
        fusion = self.vars["fuse_views"].get().strip()
        self.vars["blender"].set("mcp" if fusion or any(self.vars[k].get() for k in
                                 ("pose","neural","optimize_geometry","sculpt","refine_face")) else "background")
        self._sync()

    def _sync(self):
        """Enable only the controls that the current mode and printer accept."""
        mode = self.vars["mode"].get()
        printer = self.vars["printer"].get()
        if mode != self.mode:
            self.mode = mode
            # A new mode starts from the flags it accepts.
            self.vars["compare"].set(mode in BLENDER_MODES)
        allowed = set(FIELDS[mode])
        if mode=="figurine":
            allowed.add("pose")
        elif self.vars["pose"].get():
            self.vars["pose"].set(False)
        if mode in ("figurine","inspect"):
            allowed.update(("novel_views","fuse_views","refine_360","neural","optimize_geometry","sculpt","refine_face"))
            if mode=="inspect" and self.vars["sculpt"].get():
                allowed.add("parts")
            if mode=="inspect" and any(self.vars[k].get() for k in ("neural","optimize_geometry","sculpt","refine_face")):
                allowed.update(("out","blender","reference_image","compare"))
            if self.vars["refine_360"].get():
                allowed.add("refine_passes")
                if mode=="inspect":
                    allowed.update(("out","blender","reference_image"))
            fusion = self.vars["fuse_views"].get().strip()
            if self.vars["optimize_geometry"].get():
                fusion = fusion or "auto"
                if not self.vars["validate"].get():
                    self.vars["validate"].set(True)
            if fusion:
                allowed.update(("out","blender"))
            if self.vars["novel_views"].get() or fusion=="auto":
                allowed.update(("seed","steps"))
        allowed |= {"source", "mode", "printer"}
        if mode != "inspect":
            allowed.add("out")
        if printer != "saturn":
            allowed -= {"optimize", "supports", "supports_spacing", "supports_diameter",
                        "supports_overhang"}
            if self.vars["supports"].get() != "none":
                self.vars["supports"].set("none")
            if self.vars["optimize"].get():
                self.vars["optimize"].set(False)
        if self.vars["supports"].get() == "auto":
            allowed.update(("supports_spacing", "supports_diameter", "supports_overhang"))
        if mode != "figurine":
            if self.vars["vision"].get():
                self.vars["vision"].set(False)
            if self.vars["rear"].get():
                self.vars["rear"].set(False)
            if self.vars["qwen"].get():
                self.vars["qwen"].set(False)
            if self.vars["qwen_refresh"].get() and not (mode=="inspect" and self.vars["refine_360"].get()):
                self.vars["qwen_refresh"].set(False)
        if mode not in ("figurine", "inspect"):
            if self.vars["refine_face"].get():
                self.vars["refine_face"].set(False)
            if self.vars["sculpt"].get():
                self.vars["sculpt"].set(False)
            if self.vars["optimize_geometry"].get():
                self.vars["optimize_geometry"].set(False)
            if self.vars["neural"].get():
                self.vars["neural"].set(False)
            if self.vars["refine_360"].get():
                self.vars["refine_360"].set(False)
            if self.vars["novel_views"].get():
                self.vars["novel_views"].set(False)
        if (self.vars["neural"].get() or self.vars["vision"].get() or self.vars["rear"].get() or self.vars["refine_360"].get()
                or self.vars["novel_views"].get() or self.vars["qwen"].get() or self.vars["pose"].get()
                or self.vars["sculpt"].get() or self.vars["refine_face"].get() or self.vars["fuse_views"].get().strip()):
            if not self.vars["validate"].get():
                self.vars["validate"].set(True)
        if mode == "single" and self.vars["shape"].get() != "learned":
            allowed.discard("detail")
        if self.vars["qwen"].get():
            allowed.discard("parts")
        if any(self.vars[k].get() for k in ("qwen","rear","refine_360")):
            allowed.update(("llm","qwen_refresh"))
            if self.vars["llm"].get() in ("minimax","hybrid"):
                allowed.add("llm_model")
        if not self.vars["vision"].get():
            allowed.discard("vision_passes")
        self.allowed = allowed
        for key, (frame, widget, base, note) in self.rows.items():
            widget.configure(state=base if key in allowed else "disabled")
            if key not in allowed:
                self._clear_error(key)
        self.rows["source"][3].configure(
            text="STL only" if mode == "inspect" else "PNG, JPG, JSON manifest or STL")
        self.rows["printer"][3].configure(text=BEDS.get(printer, ""))
        quality = self.vars["quality"].get()
        count = default_samples(mode, quality) if mode != "inspect" else 0
        self.rows["samples"][3].configure(
            text=f"Blank uses {count}" if mode != "inspect" else "")

    def _set_command(self, text):
        self._set_text(self.command, text)

    def _preview(self):
        """Keep the command line under the form in step with every change."""
        try:
            command = self.build_command(strict=False)
        except ValueError as exc:
            self._set_command(str(exc))
            return
        self._set_command(subprocess.list2cmdline(command))

    def copy_command(self):
        text = self.command.get("1.0", "end").strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.state.set("Command copied")

    def choose_source(self):
        mode = self.vars["mode"].get()
        if mode == "inspect":
            kinds = [("STL files", "*.stl")]
        elif mode == "reconstruct":
            kinds = [("Images and manifests", "*.png *.jpg *.jpeg *.bmp *.webp *.json"),
                     ("All files", "*.*")]
        else:
            kinds = [("Images", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")]
        path = filedialog.askopenfilename(title="Choose source", initialdir=str(ROOT),
                                          filetypes=kinds)
        if path:
            self.vars["source"].set(path)

    def choose_out(self):
        path = filedialog.asksaveasfilename(title="Choose output STL", initialdir=str(ROOT),
                                            defaultextension=".stl",
                                            filetypes=[("STL files", "*.stl")])
        if path:
            self.vars["out"].set(path)

    # ----------------------------------------------------------- validation

    def _field_problem(self, key):
        """Return the problem with one field, or None when it is fine."""
        if key not in NUMERIC_FIELDS:
            return None
        if key not in self.vars or key not in self.allowed:
            return None
        text = self.vars[key].get().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return f"{LABELS.get(key, key)} must be a number, not {text!r}"
        if key == "width":
            if not 0 < value <= 10000:
                return "Width must be a positive number up to 10000 mm"
        elif key == "layer":
            if not 0.005 <= value <= 0.25:
                return "Use a layer height between 0.005 and 0.25 mm"
        elif key == "detail":
            if not 0 <= value <= 1:
                return "Detail must be between 0 and 1"
        elif key == "threshold":
            if not 1 <= value <= 255:
                return "Use a threshold between 1 and 255"
        elif key == "samples":
            limits = SAMPLE_LIMITS.get(self.vars["mode"].get())
            if limits and not limits[0] <= value <= limits[1]:
                return f"Use {limits[0]} to {limits[1]} samples for {self.vars['mode'].get()} mode"
        elif key == "vision_passes":
            if not 1 <= value <= 5:
                return "Use 1 to 5 vision passes"
        elif key == "seed":
            if not 0 <= value < 2**32:
                return "Use an unsigned 32-bit seed"
        elif key == "steps":
            if not 1 <= value <= 100:
                return "Use 1 to 100 steps"
        elif key == "refine_passes":
            if value < 1 or value != int(value):
                return "Use 1 or more refine passes"
        elif key == "supports_spacing":
            if not 1 <= value <= 10:
                return "Use 1 to 10 mm post spacing"
        elif key == "supports_diameter":
            if not .6 <= value <= 2:
                return "Use a 0.6 to 2 mm post diameter"
        elif key == "supports_overhang":
            if not 0 < value < 90:
                return "Use an overhang angle below 90 degrees"
        return None

    def _validate_field(self, key):
        """Check one field when it loses focus and show the result next to it."""
        problem = self._field_problem(key)
        if problem:
            self._set_error(key, problem)
        else:
            self._clear_error(key)

    def _set_error(self, key, message):
        label = self.errors.get(key)
        if label is None:
            return
        label.configure(text=message)
        label.grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 0))

    def _clear_error(self, key):
        label = self.errors.get(key)
        if label is not None:
            label.configure(text="")
            label.grid_remove()

    def _show_errors(self, problems):
        """Show every problem at the top, each one a link to its field."""
        for child in self.error_list.winfo_children():
            child.destroy()
        if not problems:
            self.error_box.grid_remove()
            return
        for index, (key, message) in enumerate(problems):
            link = ttk.Label(self.error_list, text=f"- {message}", style="Link.TLabel",
                             cursor="hand2", justify="left", takefocus=1)
            link.grid(row=index, column=0, sticky="w", pady=2)
            link.bind("<Button-1>", lambda _e, k=key: self._focus_field(k))
            link.bind("<Return>", lambda _e, k=key: self._focus_field(k))
            link.bind("<space>", lambda _e, k=key: self._focus_field(k))
        self.error_box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.error_list.winfo_children()[0].focus_set()

    def _focus_field(self, key):
        row = self.rows.get(key)
        if row is None:
            return
        tab = self.tab_of.get(key)
        if tab:
            for index in range(self.book.index("end")):
                if self.book.tab(index, "text") == tab:
                    self.book.select(index)
                    break
        widget = row[1]
        widget.focus_set()
        if isinstance(widget, ttk.Entry):
            widget.selection_range(0, "end")

    # -------------------------------------------------------------- command

    def _number(self, key, kind=float):
        """Return the parsed value of a numeric field, or None when it is blank."""
        text = self.vars[key].get().strip()
        if not text:
            return None
        try:
            return kind(text)
        except ValueError:
            raise FieldError(f"{LABELS[key]} must be a number, not {text!r}", key)

    def build_command(self, strict=True):
        """Turn the form into a pipeline.py argument list, or report the first problem."""
        mode = self.vars["mode"].get()
        source = self.vars["source"].get().strip()
        if not source:
            if strict:
                raise FieldError("Choose a source file", "source")
            source_text = "SOURCE"
        else:
            path = Path(source)
            if strict:
                if not path.exists():
                    raise FieldError(f"Source not found: {path}", "source")
                if mode == "inspect" and path.suffix.lower() != ".stl":
                    raise FieldError("Inspect mode needs an STL", "source")
            source_text = str(path.resolve())
        printer = self.vars["printer"].get()
        command = [sys.executable, str(PIPELINE), source_text,
                   "--mode", mode, "--printer", printer]
        for key in ("width", "base", "depth", "thickness", "detail", "layer"):
            value = self._number(key) if key in self.allowed else None
            if value is not None:
                command += [f"--{key}", str(value)]
        for key in ("threshold", "samples", "seed", "steps", "vision_passes", "refine_passes"):
            value = self._number(key, int) if key in self.allowed else None
            if value is not None:
                command += [f"--{key.replace('_', '-')}", str(value)]
        for key in ("supports_spacing", "supports_diameter", "supports_overhang"):
            value = self._number(key) if key in self.allowed else None
            if value is not None:
                command += [f"--{key.replace('_', '-')}", str(value)]
        for key in ("shape", "quality", "blender", "supports","llm"):
            if key in self.allowed:
                command += [f"--{key}", self.vars[key].get()]
        if "llm_model" in self.allowed:
            command += ["--llm-model", self.vars["llm_model"].get()]
        if mode in RELIEF_MODES:
            command += ["--platform", self.vars["platform"].get()]
        for key in ("right", "top", "parts","fuse_views","reference_image"):
            text = self.vars[key].get().strip() if key in self.allowed else ""
            if text:
                if key=="fuse_views" and text=="auto":
                    command += ["--fuse-views","auto"]
                    continue
                path = Path(text)
                if strict and not path.exists():
                    raise FieldError(f"{key} file not found: {path}", key)
                command += [f"--{key.replace('_','-')}", str(path.resolve())]
        out = self.vars["out"].get().strip() if "out" in self.allowed else ""
        if out:
            path = Path(out)
            if path.suffix.lower() != ".stl":
                raise FieldError("The output path must end in .stl", "out")
            if strict and path.exists():
                raise FieldError(f"The output already exists: {path}", "out")
            command += ["--out", str(path.resolve())]
        if "optimize_geometry" in self.allowed and self.vars["optimize_geometry"].get():
            command.append("--optimize-geometry")
            if "--fuse-views" not in command:
                command += ["--fuse-views","auto"]
        for key in ("validate", "compare", "optimize", "qwen", "qwen_refresh", "vision", "rear", "pose", "neural","novel_views","refine_360","sculpt","refine_face"):
            if key in self.allowed and self.vars[key].get():
                command += [f"--{key.replace('_', '-')}"]
        if "vector_details" in self.allowed:
            choice = self.vars["vector_details"].get()
            if choice == "on":
                command += ["--vector-details"]
            elif choice == "off":
                command += ["--no-vector-details"]
        return command

    def check_command(self, command):
        """Return a message when the combination would be rejected by pipeline.py."""
        mode = self.vars["mode"].get()
        printer = self.vars["printer"].get()
        options = {}
        index = 3
        while index < len(command):
            item = command[index]
            following = command[index + 1] if index + 1 < len(command) else ""
            if item.startswith("--") and following and not following.startswith("--"):
                options[item] = following
                index += 2
            else:
                options[item] = True
                index += 1
        if printer != "saturn" and ("--optimize" in options or options.get("--supports") == "auto"):
            return Problem("Resin orientation and supports need the Saturn printer", "optimize")
        if options.get("--supports") != "auto" and any(
                key in options for key in ("--supports-spacing", "--supports-diameter",
                                          "--supports-overhang")):
            return Problem("Support settings need --supports auto", "supports_spacing")
        if "--reference-image" in options and not (mode=="inspect" and any(k in options for k in
                ("--refine-360","--neural","--optimize-geometry","--sculpt","--refine-face"))):
            return Problem("--reference-image needs Inspect with refinement, neural, geometry optimization, sculpt or face refinement", "reference_image")
        if mode=="inspect" and "--refine-face" in options and not options.get("--reference-image"):
            return Problem("Choose the original drawing for facial refinement","reference_image")
        if mode=="inspect" and "--sculpt" in options and not options.get("--reference-image"):
            return Problem("Choose the original drawing for sculpting","reference_image")
        if mode=="inspect" and "--optimize-geometry" in options and "--compare" in options and not options.get("--reference-image"):
            return Problem("Choose the original drawing for comparison","reference_image")
        if "--neural" in options:
            if mode=="inspect" and not options.get("--reference-image"):
                return Problem("Choose the original drawing for neural registration", "reference_image")
            if ("--refine-360" in options or "--fuse-views" in options) and options.get("--fuse-views")!="auto":
                return Problem("Set Fuse views to auto for a neural mesh", "fuse_views")
        if "--refine-passes" in options:
            if "--refine-360" not in options:
                return Problem("--refine-passes needs --refine-360", "refine_passes")
            try:
                limit = int(options["--refine-passes"])
            except (TypeError, ValueError):
                limit = 0
            if limit < 1:
                return Problem("--refine-passes needs a positive limit", "refine_passes")
        if "--refine-360" in options and "--fuse-views" not in options and (mode!="inspect" or "--novel-views" in options):
            return Problem("Set Fuse views to auto or inspect a Phase 6 STL", "refine_360")
        if "--novel-views" in options and options.get("--fuse-views","auto")!="auto":
            return Problem("Choose a manifest or --novel-views with auto", "fuse_views")
        if "--fuse-views" in options and mode not in ("figurine", "inspect"):
            return Problem("--fuse-views works with figurine or inspect mode", "fuse_views")
        if "--vision" in options and not ("--qwen" in options or options.get("--parts")):
            return Problem("--vision needs Qwen or a parts guide", "vision")
        if "--rear" in options and not ("--qwen" in options or options.get("--parts")):
            return Problem("--rear needs Qwen or a parts guide", "rear")
        if "--pose" in options and not ("--qwen" in options or options.get("--parts")):
            return Problem("--pose needs an automatic or saved parts guide", "pose")
        if "--vision-passes" in options and "--vision" not in options:
            return Problem("--vision-passes needs --vision", "vision_passes")
        vector = "--vector-details" in options or "--no-vector-details" in options
        if vector and not ("--qwen" in options or options.get("--parts")):
            return Problem("--vector-details needs Qwen or a parts guide", "vector_details")
        if "--vector-details" in options:
            detail = self._number("detail")
            if detail is not None and detail == 0:
                return Problem("--vector-details needs a nonzero detail", "vector_details")
        if "--qwen" in options and mode != "figurine":
            return Problem("--qwen works with --mode figurine only", "qwen")
        if "--rear" in options and mode != "figurine":
            return Problem("--rear works with --mode figurine only", "rear")
        if "--novel-views" in options and mode not in ("figurine", "inspect"):
            return Problem("--novel-views works with figurine or inspect mode", "novel_views")
        if "--qwen-refresh" in options and not any(k in options for k in ("--qwen","--rear","--refine-360")):
            return Problem("--qwen-refresh needs --qwen, --rear or --refine-360", "qwen_refresh")
        if "--llm-model" in options and options.get("--llm") not in ("minimax","hybrid"):
            return Problem("--llm-model needs --llm minimax or hybrid", "llm_model")
        if "--qwen" in options and options.get("--parts"):
            return Problem("--qwen cannot be combined with a parts guide", "qwen")
        layer = self._number("layer")
        if layer is not None and not 0.005 <= layer <= 0.25:
            return Problem("Use a layer height between 0.005 and 0.25 mm", "layer")
        samples = self._number("samples", int)
        if samples is not None and mode in SAMPLE_LIMITS:
            low, high = SAMPLE_LIMITS[mode]
            if not low <= samples <= high:
                return Problem(f"Use {low} to {high} samples for {mode} mode", "samples")
        width = self._number("width")
        if width is not None and not 0 < width <= 10000:
            return Problem("Width must be a positive number up to 10000 mm", "width")
        detail = self._number("detail")
        if detail is not None and not 0 <= detail <= 1:
            return Problem("Detail must be between 0 and 1", "detail")
        return None

    # ------------------------------------------------------------------ run

    def start(self):
        if self.process and self.process.poll() is None:
            return
        problems = []
        for key in NUMERIC_FIELDS:
            problem = self._field_problem(key)
            if problem:
                problems.append((key, problem))
        try:
            command = self.build_command()
        except FieldError as exc:
            problems.append((exc.field, str(exc)))
            command = None
        if command is not None:
            problem = self.check_command(command)
            if problem:
                problems.append((problem.field, str(problem)))
        unique = []
        for item in problems:
            if item not in unique:
                unique.append(item)
        if unique:
            for key, message in unique:
                self._set_error(key, message)
            self._show_errors(unique)
            self._focus_field(unique[0][0])
            self.state.set("Fix the highlighted fields")
            return
        self._show_errors([])
        for key in NUMERIC_FIELDS:
            self._clear_error(key)
        self._set_text(self.log, "Starting the pipeline...\n")
        self._set_text(self.summary_text, "Waiting for the pipeline to finish...")
        self.summary = None
        self._set_command(subprocess.list2cmdline(command))
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        self.process = subprocess.Popen(command, cwd=str(ROOT), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace",
                                        bufsize=1, creationflags=flags)
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.output_button.configure(state="disabled")
        self.report_button.configure(state="disabled")
        self.compare_button.configure(state="disabled")
        self.progress.pack(side="right")
        self.progress.start(12)
        self.started_at = time.monotonic()
        self.ticks = 0
        self.state.set("Running")
        self.state_label.configure(style="Status.TLabel")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        process = self.process
        try:
            for line in process.stdout:
                self.messages.put(("line", line))
        finally:
            self.messages.put(("done", process.wait()))

    def stop(self):
        if not self.process or self.process.poll() is not None:
            return
        self.state.set("Stopping")
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], check=False)
        else:
            self.process.terminate()

    def _poll(self):
        done = None
        while True:
            try:
                kind, payload = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                self._append_text(self.log, payload)
            else:
                done = payload
        if done is not None:
            self._end_run(done)
        elif self.process is not None and self.process.poll() is None:
            self._tick()
        self.after(120, self._poll)

    def _tick(self):
        """Keep the elapsed time on screen so a long run still feels alive."""
        self.ticks += 1
        if self.ticks % 4:
            return
        seconds = int(time.monotonic() - self.started_at)
        self.state.set(f"Running - {seconds}s")

    def _end_run(self, code):
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.progress.stop()
        self.progress.pack_forget()
        self._finish(code)

    def _finish(self, code):
        text = self.log.get("1.0", "end")
        payload = None
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            break
        if payload is None:
            payload = dict(ok=False, stage="unknown", error=f"Exited with code {code}")
        self.summary = payload
        if payload.get("ok"):
            output = str(payload.get("output", ""))
            lines = [f"OK - print {Path(output).name}" if output else "OK"]
            if output:
                lines.append(output)
        else:
            lines = ["FAILED", str(payload.get("error", ""))]
        if payload.get("chosen"):
            lines.append(f"chosen: {payload['chosen']}")
        if payload.get("stage"):
            lines.append(f"stage: {payload['stage']}")
        self._set_text(self.summary_text,
                       "\n".join(lines) + "\n\n" + json.dumps(payload, indent=2))
        if payload.get("ok"):
            output = payload.get("output", "")
            folder = Path(output).parent.name if output else ""
            self.state.set(f"Done - {folder}" if folder else "Done")
            self.state_label.configure(style="StatusOk.TLabel")
        else:
            self.state.set(f"Failed at {payload.get('stage')} - {payload.get('error', '')}")
            self.state_label.configure(style="StatusError.TLabel")
        self._update_actions()

    def _update_actions(self):
        """Only offer the actions the finished job actually supports."""
        payload = self.summary or {}
        output = payload.get("output")
        report = payload.get("report")
        comparison = payload.get("comparison")
        self.output_button.configure(
            state="normal" if output else "disabled")
        self.report_button.configure(
            state="normal" if report and Path(report).exists() else "disabled")
        self.compare_button.configure(
            state="normal" if comparison and Path(comparison).exists() else "disabled")

    def open_output(self):
        target = (self.summary or {}).get("output")
        if not target:
            messagebox.showinfo("No output", "Run a job first")
            return
        path = Path(target)
        reveal(path if path.is_dir() else path.parent)

    def open_report(self):
        target = (self.summary or {}).get("report")
        if not target or not Path(target).exists():
            messagebox.showinfo("No report", "Run a job first")
            return
        reveal(Path(target))

    def open_comparison(self):
        target = (self.summary or {}).get("comparison")
        if not target or not Path(target).exists():
            messagebox.showinfo("No comparison", "Run with --compare first")
            return
        reveal(Path(target))


if __name__ == "__main__":
    App().mainloop()
