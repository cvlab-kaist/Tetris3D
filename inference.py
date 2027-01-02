"""Validate RGB-D scenes or run Late70 SS and Shape-SLat on one GPU."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "run"):
        p = actions.add_parser(name)
        p.add_argument(
            "--scene",
            type=Path,
            action="append",
            required=True,
            help="Scene JSON with aligned RGB-D and labels. Repeat to reuse models.",
        )
        p.add_argument(
            "--plan",
            action="append",
            type=Path,
            help="Explicit relations and generation_order JSON (default: scene file)",
        )
        p.add_argument("--output", type=Path, required=True, help="New output directory")
        # For reliable depth, add --no-reliable-depth --depth-ratio 1 to use all valid pixels.
        p.add_argument(
            "--reliable-depth",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Remove mask boundaries and discontinuities, prioritize interior pixels",
        )
        p.add_argument(
            "--depth-ratio",
            type=float,
            default=0.5,
            help="Fraction retained from eligible pixels (0,1]",
        )
        p.add_argument(
            "--adaptive-depth",
            action="store_true",
            help="Relax edge margins on small objects while retaining the depth ratio and 64-pixel minimum",
        )
        p.add_argument("--border-px", type=int, default=3, help="Erosion radius in reliable mode")
        p.add_argument(
            "--floor-estimation",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Estimate support from background. When disabled provide floor in scene JSON",
        )
        p.add_argument(
            "--floor-extent",
            choices=("infinite", "finite"),
            default="infinite",
            help="Extend the support across every object grid (default) or use the finite quad",
        )
        p.add_argument("--seed", type=int, default=0, help="Seed for pixel subsampling and generation")
        p.add_argument(
            "--models",
            type=Path,
            required=name == "run",
            help="Local assets JSON. Optional for an input-only check.",
        )
        if name == "run":
            p.add_argument(
                "--memory-mode",
                choices=("auto", "resident", "offload"),
                default="auto",
                help="Keep weights on CUDA, offload between stages, or choose by free VRAM",
            )
            p.add_argument(
                "--gpu", type=int, help="Physical index, or index into CUDA_VISIBLE_DEVICES when set"
            )
    args = parser.parse_args()
    if args.plan and len(args.plan) != len(args.scene):
        parser.error("Provide one --plan per --scene or include all plans in the scene files")
    if args.seed < 0 or not 0 < args.depth_ratio <= 1:
        parser.error("seed must be nonnegative and depth ratio must be in (0, 1]")
    if not __debug__:
        parser.error("Run Python without -O to keep geometry and model checks enabled")
    return args


def model_plan(path):
    from tetris3d.contract import read

    path = path.expanduser().resolve(strict=True)
    cfg = read(path)
    plan = {}
    for key in ("ss_checkpoint", "slat_checkpoint", "ss_decoder", "slat_decoder", "dino"):
        asset = (path.parent / Path(cfg[key]).expanduser()).resolve()
        if key.endswith("_decoder"):
            files = [Path(str(asset) + ext) for ext in (".json", ".safetensors")]
        elif key == "dino":
            files = [asset / "config.json"]
        else:
            if asset.suffix != ".safetensors" and not re.fullmatch(
                r"denoiser(?:_ema[0-9.]+)?_step[0-9]{7}\.pt", asset.name
            ):
                raise ValueError(f"Expected a .safetensors file or native .pt checkpoint for {key}")
            files = [asset]
        for file in files:
            if not file.is_file():
                raise FileNotFoundError(file)
        plan[key] = str(asset)
    for stage in ("ss", "slat"):
        plan[stage + "_config"] = str(Path(__file__).resolve().parent / "configs" / "inference" / (stage + ".json"))
    plan["ss_weights"] = "ema" if "_ema" in Path(plan["ss_checkpoint"]).name else "raw"
    plan["relation_source"] = "provided"
    return plan


def check_assets(plan, objects):
    """Fail early if an offline dependency would be missing at a later generation step."""
    import torch
    from pixal3d.inference.dino_features import validate_local_dino_snapshot

    validate_local_dino_snapshot(plan["dino"])
    hub = Path(torch.hub.get_dir())
    for path in [hub / "valeoai_NAF_main/hubconf.py", hub / "checkpoints/naf_release.pth"]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing local Torch Hub asset: {path}")
    if objects > 1:
        python = os.environ.get("TETRIS3D_QEM_PYTHON", sys.executable)
        subprocess.run(
            [python, "-B", "-c", "import fast_simplification, trimesh, numpy"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            check=True,
        )
    print("Model files found. DINO hashes and auxiliary dependencies checked.", flush=True)


def main():
    args = arguments()
    gpu = None
    if args.action == "check":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        index = args.gpu if args.gpu is not None else 0
        if index < 0 or (visible is not None and (not visible or index >= len(visible.split(",")))):
            raise ValueError("Requested GPU is outside the visible device list")
        gpu = str(index) if visible is None else visible.split(",")[index].strip()
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "ATTN_BACKEND": "flash_attn",
        "SPARSE_ATTN_BACKEND": "flash_attn",
        "SPARSE_CONV_BACKEND": "flex_gemm",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "2",
    }.items():
        os.environ.setdefault(key, value)

    from tetris3d.contract import write
    from tetris3d.prepare import check_geometry, prepare_scene

    plan = model_plan(args.models) if args.models is not None else None
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = []
    for index, scene in enumerate(args.scene):
        job = argparse.Namespace(**vars(args))
        job.scene = scene
        job.plan = args.plan[index] if args.plan else None
        if len(args.scene) > 1:
            job.output = args.output / f"{index:04d}"
            job.output.mkdir()
        task = prepare_scene(job)
        check_geometry(task)
        write(job.output / "task.json", task)
        tasks.append((job.output, task))
    if plan is not None:
        check_assets(plan, max(task["objects"] for _, task in tasks))
    if gpu is not None:
        from tetris3d.scene_runtime import Runtime
        from scripts.verify_output import verify

        runtime = Runtime(plan, gpu, memory_mode=args.memory_mode)
        for output, task in tasks:
            runtime.run(task)
            verify(output)
    print("Complete:", args.output)


if __name__ == "__main__":
    # Avoid synchronous huge-page compaction for large mesh buffers on Linux.
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    main()
