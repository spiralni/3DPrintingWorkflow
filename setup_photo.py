"""One-time project-local setup of the optional learned reconstruction backend."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".photo-runtime"
REVISION = "107cefdc244c39106fa830359024f6a2f1c78871"
WEIGHTS = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"


def fetch(dest, url, sha=None):
    if not dest.exists():
        part = dest.with_suffix(".part")
        with urlopen(url, timeout=120) as response, part.open("wb") as output:
            shutil.copyfileobj(response, output)
        part.replace(dest)
    if sha:
        with dest.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected checksum for {dest}")


def prepare_code(repo):
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
    if actual.strip() != REVISION:
        raise ValueError("Incorrect TripoSR revision")
    # Keep upstream intact. Use our local segmentation, marching cubes and ViT config.
    shutil.copytree(repo / "tsr", RUNTIME / "tsr", dirs_exist_ok=True)
    shutil.copy2(repo / "LICENSE", RUNTIME / "LICENSE")
    for name, old, new in [
        ("system.py", "from .models.isosurface import MarchingCubeHelper", ""),
        ("utils.py", "import rembg", ""),
        ("models/tokenizers/image.py", "from huggingface_hub import hf_hub_download",
         "from pathlib import Path"),
    ]:
        path = RUNTIME / "tsr" / name
        code = path.read_text(encoding="utf-8").replace(old, new)
        if name == "system.py":
            code = code.replace("        self.isosurface_helper = MarchingCubeHelper",
                                "        from .models.isosurface import MarchingCubeHelper\n"
                                "        self.isosurface_helper = MarchingCubeHelper")
            code = code.replace('map_location="cpu")', 'map_location="cpu", weights_only=True)')
        if name == "utils.py":
            code = code.replace("        image = rembg.remove", "        import rembg\n        image = rembg.remove")
        if name.endswith("image.py"):
            start = code.index("hf_hub_download(")
            end = code.index(")", start) + 1
            code = code[:start] + 'Path(__file__).resolve().parents[3] / "dino.json"' + code[end:]
        path.write_text(code, encoding="utf-8")


def main():
    RUNTIME.mkdir(exist_ok=True)
    repo = RUNTIME / "upstream"
    if not (RUNTIME / "tsr" / "system.py").exists():
        if not repo.exists():
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "fetch", "--depth=1",
                        "https://github.com/VAST-AI-Research/TripoSR.git", REVISION], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
        prepare_code(repo)
    if not (RUNTIME / "packages" / "transformers").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(RUNTIME / "packages"),
                        "--no-deps", "omegaconf==2.3.0", "antlr4-python3-runtime==4.9.3",
                        "transformers==4.49.0", "tokenizers==0.21.4", "huggingface-hub==0.36.0"],
                       check=True)
    url = "https://huggingface.co/"
    fetch(RUNTIME / "config.yaml", url + "stabilityai/TripoSR/resolve/main/config.yaml")
    fetch(RUNTIME / "dino.json", url + "facebook/dino-vitb16/resolve/main/config.json")
    fetch(RUNTIME / "model.ckpt", url + "stabilityai/TripoSR/resolve/main/model.ckpt", WEIGHTS)
    mask = Path.home() / ".u2net" / "u2net.onnx"
    if not mask.exists():
        fetch(RUNTIME / "u2net.onnx", "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx")


if __name__ == "__main__":
    main()
