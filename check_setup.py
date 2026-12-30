"""Check a standard NVWA installation without running inference."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "pretrained"
BASE = ASSETS / "TRELLIS.2-4B"
SPARSE = "microsoft/TRELLIS-image-large"
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
RMBG = "briaai/RMBG-2.0"
REVISIONS = {
    "microsoft/TRELLIS.2-4B": "af44b45f2e35a493886929c6d786e563ec68364d",
    SPARSE: "25e0d31ffbebe4b5a97464dd851910efc3002d96",
    RMBG: "5df4c9c76d8170882c34f6986e848ee07fd0ba43",
}
BASE_FILES = [
    "pipeline.json",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16.*",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.*",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.*",
    "ckpts/shape_dec_next_dc_f16c32_fp16.*",
    "ckpts/tex_dec_next_dc_f16c32_fp16.*",
]
SOURCES = [
    ("microsoft/TRELLIS.2-4B", BASE, BASE_FILES),
    (SPARSE, BASE / SPARSE, ["ckpts/ss_dec_conv3d_16l8_fp16.*"]),
    (DINO, ASSETS / DINO, ["config.json", "model.safetensors"]),
    (RMBG, ASSETS / RMBG, ["config.json", "model.safetensors", "*.py"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-base", action="store_true",
                        help="Fetch TRELLIS.2, the sparse decoder, DINOv3 and RMBG using your Hugging Face account.")
    parser.add_argument("--animation", action="store_true", help="Also check SMPL-X, VPoser and animation libraries.")
    parser.add_argument("--verify", action="store_true", help="Recompute SHA-256 for all six NVWA files.")
    parser.add_argument("--files-only", action="store_true", help="Skip Python imports and CUDA tests.")
    args = parser.parse_args()
    issues = []
    if args.download_base:
        from huggingface_hub import snapshot_download
        for repo, dest, patterns in SOURCES:
            print("Downloading", repo, flush=True)
            snapshot_download(repo, revision=REVISIONS.get(repo), local_dir=str(dest),
                              allow_patterns=patterns, max_workers=3)

    def check(path):
        if not path.is_file() or path.stat().st_size == 0:
            issues.append(f"Missing or empty file: {path}")
            return False
        with path.open("rb") as stream:
            if stream.read(40).startswith(b"version https://git-lfs.github.com"):
                issues.append(f"Git LFS pointer instead of weights: {path}")
                return False
        return True

    for name in ("example_lora.py", "assets/hdri/forest.exr"):
        check(ROOT / name)
    if args.animation:
        for name in ("example_nvwa.py", "data_toolkit/smplx_estimate/semantic_uv.py",
                     "data_toolkit/smplx_estimate/optimize_smplx_v11.py",
                     "data_toolkit/smplx_estimate/optimize_smplx_v10.py",
                     "data_toolkit/smplx_estimate/optimize_smplx_v5.py",
                     "data_toolkit/RobustSkinWeightsTransferCode/animate_double.py",
                     "data_toolkit/RobustSkinWeightsTransferCode/new_animate_double.py",
                     "data_toolkit/smplx_estimate/utils/glb_to_obj.py",
                     "data_toolkit/RobustSkinWeightsTransferCode/animate_uv.py"):
            check(ROOT / name)

    config = ROOT / "configs/inference_weights.json"
    if not config.exists():
        config = ROOT / "configs/inference_weights.example.json"
    print("Configuration:", config)
    settings = json.loads(config.read_text())
    weights = {}
    for group, names in (
        ("lora_paths", ["shape_slat_flow_model_1024", "tex_slat_flow_model_1024",
                        "uv_slat_flow_model_1024", "sparse_structure_flow_model"]),
        ("full_paths", ["shape_slat_decoder", "tex_slat_decoder", "uv_slat_decoder"]),
    ):
        for name in names:
            path = settings.get(group, {}).get(name)
            if not path:
                issues.append(f"Missing {name} in {config}")
                continue
            path = (config.parent / Path(path).expanduser()).absolute()
            if check(path) and name != "uv_slat_decoder":
                weights[path.resolve()] = name
    if args.verify:
        manifest = ASSETS / "NVWA/SHA256SUMS"
        if check(manifest):
            entries = {}
            for line in manifest.read_text().splitlines():
                digest, name = line.split(maxsplit=1)
                entries[(ROOT / name).resolve()] = digest
            if len(weights) != 6 or set(entries) != set(weights):
                issues.append("The six configured NVWA paths must match the supplied SHA256SUMS.")
            else:
                for path, name in weights.items():
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(chunk)
                    if digest.hexdigest() != entries[path]:
                        issues.append(f"SHA-256 mismatch: {name} ({path})")
                    else:
                        print("Verified", path.name, flush=True)

    if check(BASE / "pipeline.json"):
        spec = json.loads((BASE / "pipeline.json").read_text())["args"]
        for key, stem in spec["models"].items():
            if not key.endswith("_512"):
                for extension in (".json", ".safetensors"):
                    check(BASE / (stem + extension))
    for model in (DINO, RMBG):
        for filename in ("config.json", "model.safetensors"):
            check(ASSETS / model / filename)
    if not list((ASSETS / RMBG).glob("*.py")):
        issues.append(f"Missing model implementation in {ASSETS / RMBG}")
    if args.animation:
        smpl = ASSETS / "SMPLX-Params"
        check(smpl / "models/smplx/SMPLX_NEUTRAL.npz")
        check(smpl / "models/smplx_uv.obj")
        for pattern in ("*.yaml", "snapshots/*.ckpt"):
            if not any((smpl / "V02_05").glob(pattern)):
                issues.append(f"Missing VPoser asset: {smpl}/V02_05/{pattern}")
    if not args.files_only:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        modules = ["torch", "torchvision", "peft", "flash_attn", "nvdiffrast.torch",
                   "nvdiffrec_render.light", "cumesh", "flex_gemm.ops.grid_sample",
                   "o_voxel", "utils3d", "trellis2.pipelines.lora_trellis2_image_to_3d"]
        if args.animation:
            modules += ["smplx", "pymeshlab", "igl", "pygltflib", "pyrender",
                        "human_body_prior.tools.model_loader", "human_body_prior.models.vposer_model"]
        for name in modules:
            try:
                mod = importlib.import_module(name)
                if name == "torch":
                    if mod.cuda.is_available():
                        print("PyTorch", mod.__version__, "CUDA", mod.version.cuda, mod.cuda.get_device_name(0))
                    else:
                        issues.append("PyTorch cannot see a CUDA GPU.")
            except Exception as exc:
                issues.append(f"Failed to import {name}: {exc}")
    if issues:
        print("\n".join(issues), file=sys.stderr)
        print("See pretrained/README.md for the expected local layout.", file=sys.stderr)
        return 1
    print("NVWA setup checks passed for the local model layout.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
