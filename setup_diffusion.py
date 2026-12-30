"""Install pinned Zero123++ v1.2 assets alongside the offline TripoSR runtime."""
from pathlib import Path
import hashlib
import importlib.util
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / ".photo-runtime" / "zero123plus"
MODEL = "sudo-ai/zero123plus-v1.2/resolve/2da07e89919e1a130c9b5add1584c70c7aa065fd"
PIPELINE = "sudo-ai/zero123plus-pipeline/resolve/983e66d28a3637ddd8e3e2fd8165cdff32230872"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99"
HASHES = {
    "pipeline.py": "d33babc5d138b832294da9e18496c52d0ea7006b47464d4e5b1bd60cd7e37acd",
    "unet/diffusion_pytorch_model.safetensors": "481a8c8d268810095c6bc85ea71b44a0bb9a5ea6457d6c8792275f43989442a3",
    "text_encoder/model.safetensors": "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f",
    "vae/diffusion_pytorch_model.safetensors": "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a",
    "vision_encoder/model.safetensors": "ae616c24393dd1854372b0639e5541666f7521cbe219669255e865cb7f89466a",
    "depth/model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
}
FILES = """model_index.json scheduler/scheduler_config.json
feature_extractor_clip/preprocessor_config.json feature_extractor_vae/preprocessor_config.json
tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json
unet/config.json vae/config.json text_encoder/config.json vision_encoder/config.json
unet/diffusion_pytorch_model.safetensors vae/diffusion_pytorch_model.safetensors
text_encoder/model.safetensors vision_encoder/model.safetensors""".split()


def download(repo, name):
    dest = ROOT / "depth" / name if repo == DEPTH else ROOT / name
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                    "--retry", "3", "--continue-at", "-", "--output", str(part),
                    f"https://huggingface.co/{repo}/{name}"], check=True)
    part.replace(dest)


def install_depth():
    for file in ("config.json", "preprocessor_config.json", "model.safetensors"):
        download(DEPTH, file)


def verify():
    for name, digest in HASHES.items():
        with (ROOT/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {name}")


if __name__ == "__main__":
    if importlib.util.find_spec("torchvision") is None:
        raise SystemExit("Install torchvision matching your PyTorch version first")
    download(PIPELINE, "pipeline.py")
    for file in FILES:
        download(MODEL, file)
    install_depth()
    verify()
    if not (ROOT / "packages" / "diffusers").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                        "--target", str(ROOT / "packages"), "diffusers==0.30.3", "accelerate==1.3.0",
                        "importlib-metadata", "zipp", "psutil"], check=True)
