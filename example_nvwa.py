#!/usr/bin/env python3
"""End-to-end NVWA inference, SMPL-X fitting, and optional animation.

The three expensive stages run in separate Python processes.  Besides making
failures easier to diagnose, this guarantees that CUDA memory owned by the
generation process is released before fitting and animation start.

Examples
--------
Prepare person_apose.png with the A-pose prompt in docs/apose_prompt.txt, then
reconstruct and fit the edited image::

    python example_nvwa.py \
        --input-image person_apose.png \
        --output-dir outputs \
        --gpu-id 0

Also animate it with an AMASS motion::

    python example_nvwa.py \
        --input-image person_apose.png \
        --output-dir outputs \
        --gpu-id 0 \
        --animate \
        --motion motions/example_stageii.npz

``--motion`` also accepts a common video file.  In that case animate_uv.py
uses its configured LHM installation to estimate the target motion.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


@dataclass
class StageRecord:
    name: str
    status: str
    command: list[str]
    log: str
    seconds: float


def path_argument(value: str) -> Path:
    return Path(value).expanduser()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an NVWA avatar from one image, fit SMPL-X, and "
            "optionally drive it with AMASS or video motion."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    core = parser.add_argument_group("pipeline")
    core.add_argument("--input-image", type=path_argument, required=True)
    core.add_argument(
        "--output-dir", type=path_argument, default=Path("outputs"),
        help="Output root, relative to the working directory unless absolute.",
    )
    core.add_argument("--gpu-id", type=int, default=0)
    core.add_argument(
        "--model-dir",
        type=path_argument,
        default=None,
        help="Base TRELLIS.2 model directory used by generation.",
    )
    core.add_argument(
        "--weights-config",
        type=path_argument,
        default=None,
        help="NVWA inference weight JSON used by generation.",
    )
    core.add_argument(
        "--python",
        type=path_argument,
        default=Path(sys.executable),
        help="Python interpreter used by all three stages.",
    )
    core.add_argument(
        "--force",
        action="store_true",
        help="Rerun completed stages instead of resuming from their outputs.",
    )
    core.add_argument(
        "--skip-generation",
        action="store_true",
        help="Use existing <ID>_sample.glb and <ID>_uv.glb.",
    )
    core.add_argument(
        "--skip-fitting",
        action="store_true",
        help="Reuse optimized_smplx.obj and optimized_params.pkl in smplx/<ID>/.",
    )
    core.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print commands without executing them.",
    )

    fitting = parser.add_argument_group("SMPL-X fitting")
    fitting.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda")
    fitting.add_argument(
        "--gender", choices=("neutral", "male", "female"), default="neutral"
    )
    fitting.add_argument(
        "--smplx-assets",
        type=path_argument,
        default=None,
        help="Directory containing models/ and V02_05/ for SMPL-X fitting.",
    )
    fitting.add_argument(
        "--render-fit-views",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save the front/side/top fitting diagnostic.",
    )
    fitting.add_argument(
        "--fitter-arg",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "Additional optimize_smplx_v11.py argument; repeat for multiple "
            "tokens, e.g. --fitter-arg=--seed --fitter-arg=1."
        ),
    )

    animation = parser.add_argument_group("semantic UV rigging and animation")
    mode = animation.add_mutually_exclusive_group()
    mode.add_argument(
        "--animate",
        action="store_true",
        help="Run UV weight transfer and animation after fitting.",
    )
    mode.add_argument(
        "--repair-only", action="store_true",
        help="Bind and export the repaired T-pose rig after fitting, without motion.",
    )
    animation.add_argument(
        "--motion",
        type=path_argument,
        default=None,
        help="AMASS .npz or a target-motion video; required with --animate.",
    )
    animation.add_argument(
        "--animation-output-dir", type=path_argument,
        help="Override <sample>/results/<motion> or <sample>/rig for --repair-only.",
    )
    animation.add_argument(
        "--animation-device", choices=("cuda", "cpu"), default="cuda"
    )
    animation.add_argument("--start-frame", type=int, default=0)
    animation.add_argument("--end-frame", type=int, default=None)
    animation.add_argument("--frame-stride", type=int, default=1)
    animation.add_argument("--output-fps", type=float, default=None)
    animation.add_argument("--render-width", type=int, default=800)
    animation.add_argument("--render-height", type=int, default=800)
    animation.add_argument("--camera-distance", type=float, default=3.5)
    animation.add_argument("--camera-zoom", type=float, default=1.7)
    animation.add_argument(
        "--tpose-repair", choices=("none", "poisson"), default="poisson",
        help="Poisson uses fitted legs and corrects the hand rest pose. "
             "Use none to animate without either repair.",
    )
    animation.add_argument(
        "--legacy-tpose-repair", action="store_true",
        help="Use the original T-pose Poisson repair without hand correction.",
    )
    animation.add_argument("--save-driven-meshes", action="store_true")
    animation.add_argument("--render-frame-comparison", action="store_true")
    animation.add_argument("--comparison-sheet", action="store_true")
    animation.add_argument("--driven-mesh-interval", type=int, default=100)
    animation.add_argument("--lhm-root", type=path_argument, default=None)
    animation.add_argument("--lhm-model-path", type=path_argument, default=None)
    animation.add_argument(
        "--animator-arg",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "Additional animate_uv.py argument; repeat for multiple tokens, "
            "e.g. --animator-arg=--smooth-iters --animator-arg=8."
        ),
    )
    return parser


def validated_args() -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args()
    args.input_image = args.input_image.resolve()
    args.output_dir = args.output_dir.resolve()
    args.python = args.python.resolve()
    if args.model_dir is not None:
        args.model_dir = args.model_dir.resolve()
    if args.weights_config is not None:
        args.weights_config = args.weights_config.resolve()
    if args.smplx_assets is not None:
        args.smplx_assets = args.smplx_assets.resolve()
    if not args.input_image.is_file():
        parser.error(f"input image does not exist: {args.input_image}")
    if args.input_image.suffix.lower() not in IMAGE_SUFFIXES:
        parser.error(f"unsupported image extension: {args.input_image.suffix}")
    if not args.python.is_file():
        parser.error(f"Python interpreter does not exist: {args.python}")
    if args.gpu_id < 0:
        parser.error("--gpu-id must be non-negative")
    if args.animate and args.motion is None:
        parser.error("--motion is required when --animate is enabled")
    if args.motion is not None and not args.animate:
        parser.error("--motion has no effect without --animate")
    if args.repair_only and args.tpose_repair != "poisson":
        parser.error("--repair-only requires --tpose-repair poisson")
    # Keep the original pass-through syntax compatible with the public flag.
    if "--legacy-tpose-repair" in args.animator_arg:
        args.legacy_tpose_repair = True
        args.animator_arg = [a for a in args.animator_arg if a != "--legacy-tpose-repair"]
    if args.legacy_tpose_repair and (
        args.tpose_repair != "poisson" or not (args.animate or args.repair_only)
    ):
        parser.error("--legacy-tpose-repair requires Poisson rigging or animation")
    if "--repair-only" in args.animator_arg:
        parser.error("Use --repair-only directly instead of --animate --animator-arg=--repair-only")
    if args.motion is not None:
        args.motion = args.motion.resolve()
        if not args.motion.is_file():
            parser.error(f"motion file does not exist: {args.motion}")
        suffix = args.motion.suffix.lower()
        if suffix != ".npz" and suffix not in VIDEO_SUFFIXES:
            parser.error("--motion must be an AMASS .npz or a common video file")
        if suffix in VIDEO_SUFFIXES and args.lhm_root is None:
            parser.error("--lhm-root is required when --motion is a video")
    if args.start_frame < 0:
        parser.error("--start-frame must be non-negative")
    if args.end_frame is not None and args.end_frame <= args.start_frame:
        parser.error("--end-frame must be greater than --start-frame")
    if args.frame_stride < 1 or args.driven_mesh_interval < 1:
        parser.error("frame stride and driven-mesh interval must be positive")
    if args.output_fps is not None and args.output_fps <= 0:
        parser.error("--output-fps must be positive")
    if args.render_width < 1 or args.render_height < 1:
        parser.error("render dimensions must be positive")
    if args.camera_distance <= 0 or args.camera_zoom <= 0:
        parser.error("camera distance and zoom must be positive")

    args.sample_id = args.input_image.stem
    if args.animation_output_dir is not None:
        args.animation_output_dir = args.animation_output_dir.resolve()
    if args.lhm_root is not None:
        args.lhm_root = args.lhm_root.resolve()
    if args.lhm_model_path is not None:
        args.lhm_model_path = args.lhm_model_path.resolve()
    return args


def display_command(command: Sequence[str]) -> str:
    return shlex.join([str(token) for token in command])


def run_stage(
    name: str,
    command: Sequence[str],
    log_path: Path,
    environment: dict[str, str],
    dry_run: bool,
) -> StageRecord:
    normalized = [str(token) for token in command]
    print(f"\n{'=' * 72}\n[{name}]\n{display_command(normalized)}\n{'=' * 72}")
    if dry_run:
        return StageRecord(name, "dry-run", normalized, str(log_path), 0.0)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {display_command(normalized)}\n\n")
        log.flush()
        process = subprocess.Popen(
            normalized,
            cwd=Path(__file__).resolve().parent,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            raise
        return_code = process.wait()
    seconds = time.perf_counter() - started
    if return_code != 0:
        raise RuntimeError(
            f"{name} failed with exit code {return_code}; see {log_path}"
        )
    return StageRecord(name, "completed", normalized, str(log_path), seconds)


def skipped_stage(name: str, log_path: Path, reason: str) -> StageRecord:
    print(f"[{name}] skipped: {reason}")
    return StageRecord(name, "skipped", [], str(log_path), 0.0)


def require_outputs(stage: str, paths: Sequence[Path], dry_run: bool) -> None:
    if dry_run:
        return
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"{stage} did not produce the expected output(s):\n  "
            + "\n  ".join(missing)
        )


def write_manifest(path: Path, args: argparse.Namespace, records: list[StageRecord]) -> None:
    if args.dry_run:
        return
    payload = {
        "pipeline": "NVWA generation -> SMPL-X v11 fitting -> optional semantic UV rigging and animation",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_id": args.sample_id,
        "input_image": str(args.input_image),
        "output_dir": str(args.output_dir),
        "gpu_id": args.gpu_id,
        "animation_enabled": args.animate,
        "repair_only": args.repair_only,
        "tpose_repair": args.tpose_repair if args.animate or args.repair_only else None,
        "legacy_tpose_repair": args.legacy_tpose_repair,
        "motion": str(args.motion) if args.motion else None,
        "stages": [asdict(record) for record in records],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    args = validated_args()
    project_root = Path(__file__).resolve().parent
    generator = project_root / "example_lora.py"
    converter = project_root / "data_toolkit/smplx_estimate/utils/glb_to_obj.py"
    fitter = project_root / "data_toolkit/smplx_estimate/optimize_smplx_v11.py"
    animator = (
        project_root
        / "data_toolkit/RobustSkinWeightsTransferCode/animate_uv.py"
    )
    required_scripts = [generator, converter, fitter]
    if args.animate or args.repair_only:
        required_scripts.append(animator)
    missing_scripts = [str(path) for path in required_scripts if not path.is_file()]
    if missing_scripts:
        raise FileNotFoundError("Missing pipeline script(s): " + ", ".join(missing_scripts))

    output_root = args.output_dir
    smplx_assets = (
        args.smplx_assets
        if args.smplx_assets is not None
        else project_root / "pretrained/SMPLX-Params"
    )
    sample_dir = output_root / args.sample_id
    uv_obj = output_root / "obj" / args.sample_id / f"{args.sample_id}_uv.obj"
    fit_dir = output_root / "smplx" / args.sample_id
    color_glb = sample_dir / f"{args.sample_id}_sample.glb"
    uv_glb = sample_dir / f"{args.sample_id}_uv.glb"
    fitted_mesh = fit_dir / "optimized_smplx.obj"
    fitted_params = fit_dir / "optimized_params.pkl"
    manifest = sample_dir / "nvwa_pipeline.json"
    log_dir = sample_dir / "pipeline_logs"

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    environment["PYTHONUNBUFFERED"] = "1"
    python = str(args.python)
    records: list[StageRecord] = []

    generated_now = False
    generation_complete = color_glb.is_file() and uv_glb.is_file()
    if args.skip_generation:
        records.append(skipped_stage("generation", log_dir / "generation.log", "requested"))
        require_outputs("generation", [color_glb, uv_glb], args.dry_run)
    elif generation_complete and not args.force:
        records.append(skipped_stage("generation", log_dir / "generation.log", "outputs exist"))
    else:
        generation_command = [
            python,
            generator,
            "--input-image", args.input_image,
            "--output-dir", output_root,
            "--gpu-id", str(args.gpu_id),
        ]
        if args.model_dir is not None:
            generation_command.extend(["--model-dir", args.model_dir])
        if args.weights_config is not None:
            generation_command.extend(["--weights-config", args.weights_config])
        records.append(
            run_stage(
                "generation",
                generation_command,
                log_dir / "generation.log",
                environment,
                args.dry_run,
            )
        )
        generated_now = not args.dry_run
        require_outputs("generation", [color_glb, uv_glb], args.dry_run)

    fitting_complete = fitted_mesh.is_file() and fitted_params.is_file()
    if args.skip_fitting:
        records.append(skipped_stage("uv-conversion", log_dir / "uv_conversion.log", "fitting disabled"))
        records.append(skipped_stage("smplx-fitting", log_dir / "smplx_fitting.log", "requested"))
        require_outputs("SMPL-X fitting", [fitted_mesh, fitted_params], args.dry_run)
    elif fitting_complete and not args.force and not generated_now:
        records.append(skipped_stage("uv-conversion", log_dir / "uv_conversion.log", "fit outputs exist"))
        records.append(skipped_stage("smplx-fitting", log_dir / "smplx_fitting.log", "outputs exist"))
    else:
        records.append(
            run_stage(
                "uv-conversion",
                [python, converter, uv_glb, uv_obj],
                log_dir / "uv_conversion.log",
                environment,
                args.dry_run,
            )
        )
        require_outputs("UV conversion", [uv_obj], args.dry_run)
        fit_command = [
            python,
            fitter,
            "--human_mesh", uv_obj,
            "--output_dir", fit_dir,
            "--device", args.fit_device,
            "--gender", args.gender,
            "--enable_robust_fitting",
        ]
        if args.render_fit_views:
            fit_command.append("--render_three_views")
        fit_command.extend([
            "--smplx_model_dir", smplx_assets / "models",
            "--smplx_uv", smplx_assets / "models/smplx_uv.obj",
            "--vposer_path", smplx_assets / "V02_05",
        ])
        fit_command.extend(args.fitter_arg)
        records.append(
            run_stage(
                "smplx-fitting",
                fit_command,
                log_dir / "smplx_fitting.log",
                environment,
                args.dry_run,
            )
        )
        require_outputs("SMPL-X fitting", [fitted_mesh, fitted_params], args.dry_run)

    if args.animate or args.repair_only:
        if args.repair_only:
            stage = "rigging"
            animation_dir = args.animation_output_dir or sample_dir / "rig"
            expected = [
                animation_dir / f"uv_repaired_rigged_data_{args.sample_id}.npz",
                animation_dir / "uv_tpose_repaired.obj",
                animation_dir / "uv_tpose_repair_report.json",
            ]
        else:
            assert args.motion is not None
            stage = "animation"
            animation_dir = args.animation_output_dir or sample_dir / "results" / args.motion.stem
            expected = [animation_dir / f"{args.motion.stem}.mp4"]
        log_path = log_dir / f"{stage}.log"
        refitted = any(r.name == "smplx-fitting" and r.status == "completed" for r in records)
        if not (args.force or generated_now or refitted) and all(p.is_file() for p in expected):
            records.append(skipped_stage(stage, log_path, "outputs exist, use --force to change settings"))
        else:
            animation_command = [
                python,
                animator,
                sample_dir,
                *(["--repair-only"] if args.repair_only else [args.motion]),
                "--uv-mesh", uv_glb,
                "--color-mesh", color_glb,
                "--params-path", fitted_params,
                "--output-folder", animation_dir,
                "--device", args.animation_device,
                "--start-frame", str(args.start_frame),
                "--frame-stride", str(args.frame_stride),
                "--render-width", str(args.render_width),
                "--render-height", str(args.render_height),
                "--camera-distance", str(args.camera_distance),
                "--camera-zoom", str(args.camera_zoom),
                "--tpose-repair", args.tpose_repair,
                "--driven-mesh-interval", str(args.driven_mesh_interval),
            ]
            if args.legacy_tpose_repair:
                animation_command.append("--legacy-tpose-repair")
            if args.end_frame is not None:
                animation_command.extend(["--end-frame", str(args.end_frame)])
            if args.output_fps is not None:
                animation_command.extend(["--output-fps", str(args.output_fps)])
            if args.lhm_model_path is not None:
                animation_command.extend(["--lhm-model-path", args.lhm_model_path])
            if args.lhm_root is not None:
                animation_command.extend(["--lhm-root", args.lhm_root])
            animation_command.extend(["--model-path", smplx_assets / "models"])
            if args.save_driven_meshes:
                animation_command.append("--save-driven-meshes")
            if args.render_frame_comparison:
                animation_command.append("--render-frame-comparison")
            if args.comparison_sheet:
                animation_command.append("--comparison-sheet")
            animation_command.extend(args.animator_arg)
            records.append(
                run_stage(
                    stage,
                    animation_command,
                    log_path,
                    environment,
                    args.dry_run,
                )
            )
            require_outputs(stage, expected, args.dry_run)

    write_manifest(manifest, args, records)
    print("\nPipeline finished successfully.")
    print(f"Generated avatar : {color_glb}")
    print(f"Semantic UV mesh: {uv_glb}")
    print(f"SMPL-X fit       : {fitted_mesh}")
    if args.repair_only:
        print(f"Repaired UV rig  : {expected[0]}")
        print(f"Repair report    : {expected[2]}")
    elif args.animate:
        print(f"Animation video  : {expected[0]}")
    if not args.dry_run:
        print(f"Run manifest     : {manifest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"\n[error] {error}", file=sys.stderr)
        raise SystemExit(1)
