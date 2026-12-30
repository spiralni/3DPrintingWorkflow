"""Install the optional CPU-friendly figurine tools inside this project."""
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from setup_photo import fetch

RUNTIME = Path(__file__).resolve().parent / ".vision-runtime"
SAM = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"
DINO = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def main():
    RUNTIME.mkdir(exist_ok=True)
    packages = RUNTIME/"packages"
    if not all((packages/name).exists() for name in ("vtracer", "cv2", "svg")):
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(packages),
                        "--only-binary=:all:", "--no-deps", "vtracer==1.1.0",
                        "svg.path==7.0", "opencv-python-headless==4.13.0.92"], check=True)
    archive = RUNTIME/"sam.zip"
    fetch(archive, f"https://codeload.github.com/ChaoningZhang/MobileSAM/zip/{SAM}",
          "bdcd4f3fa3b906d502439f6694a5e29b3faaf3f3a768d1c2f4633e0c7e71c4e9")
    with ZipFile(archive) as z:
        for name in z.namelist():
            rel = name.split("/", 1)[-1]
            if rel in ("weights/mobile_sam.pt", "LICENSE") or (
                    rel.startswith("mobile_sam/") and rel.endswith(".py")):
                dest = RUNTIME/rel
                if not dest.resolve().is_relative_to(RUNTIME):
                    raise ValueError("Unexpected archive path")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    (RUNTIME/"dino").mkdir(exist_ok=True)
    url = f"https://huggingface.co/facebook/dinov2-small/resolve/{DINO}/"
    fetch(RUNTIME/"dino/config.json", url+"config.json")
    fetch(RUNTIME/"dino/model.safetensors", url+"model.safetensors",
          "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1")
    print('{"vision_runtime":"ready"}')


if __name__ == "__main__":
    main()
