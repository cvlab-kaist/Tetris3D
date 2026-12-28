from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from .common import INTERACTIONS, Simulation


def parser():
    main = argparse.ArgumentParser(description="COMOB: prepare → tag → generate", allow_abbrev=False)
    sub = main.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Prepare a reusable pool from source meshes")
    prepare.add_argument("--config", type=Path, help="Toys4k models.json adapter configuration")
    prepare.add_argument("--manifest", type=Path, action="append", help="Generic source JSONL; repeat to combine datasets")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--limit", type=int)
    prepare.add_argument("--seed", type=int, default=20261125)
    tag = sub.add_parser("tag", help="Cache essential geometry role tags for object-only generation")
    tag.add_argument("--pool", type=Path, required=True)
    tag.add_argument("--tag-config", type=Path)
    for stage in (prepare, tag):
        stage.add_argument("--workers", type=int, default=4)
        stage.add_argument("--task-timeout", type=float, default=180, help="Hard wall-clock seconds per object")
    generate = sub.add_parser("generate", help="Generate scenes using a prepared pool")
    generate.add_argument("--mode", choices=("primitive", "object-only"), required=True)
    generate.add_argument("--pool", type=Path, action="append", required=True, help="Repeat to combine prepared pools")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--interaction", choices=INTERACTIONS, action="append")
    generate.add_argument("--scenes-per-interaction", type=int, default=2)
    generate.add_argument("--sim-seconds", type=float, default=30.0, help="Physical simulation horizon per proposal, for EVERY interaction")
    generate.add_argument("--timestep", type=float, default=0.002)
    generate.add_argument("--quiet-seconds", type=float, default=3.0)
    generate.add_argument("--placement-policy", choices=("regions-v4", "regions-v3", "legacy"), default="regions-v4")
    generate.add_argument('--object-size', type=float, default=.4, help='Target initial longest source-AABB dimension, in metres')
    generate.add_argument('--size-jitter', type=float, default=.1, help='Symmetric fractional variation around object-size')
    generate.add_argument('--max-size-ratio', type=float, default=1.5, help='Maximum final source-AABB size ratio in a scene')
    generate.add_argument('--balance-db', type=Path, help='Shared appearance ledger across datasets/modes; default is per run')
    generate.add_argument('--optimize-proposals', action='store_true', help='Object-only: align initial collider ground clearance and batch unchanged pre-quiet physics steps')
    generate.add_argument("--primitive-scale", type=float, default=0.40, help="Real object size in primitive mode; one of the normalized scale bins")
    generate.add_argument("--cell-timeout", type=float, default=180, help="Hard wall-clock limit for one requested scene, including retries")
    generate.add_argument("--max-attempts", type=int, default=256)
    generate.add_argument("--workers", type=int, default=4)
    generate.add_argument("--seed", type=int, default=20261125)
    generate.add_argument("--preview-count", type=int, default=1, help="Number of GLB previews per interaction")
    generate.add_argument("--retry-failed", action="store_true", help="Retry existing failed cells under the same identity")
    generate.add_argument("--dry-run", action="store_true", help="Validate and print the plan without creating an output")
    inspect = sub.add_parser("inspect", help="Show a pool or run summary")
    inspect.add_argument("path", type=Path)
    return main


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("prepare", "tag"):
            if args.workers <= 0 or not math.isfinite(args.task_timeout) or args.task_timeout <= 0:
                raise ValueError("workers and task-timeout must be finite and positive")
            from .pool import run_stage
            return run_stage(args, args.command)
        if args.command == "generate":
            from .generate import generate
            simulation = Simulation(args.sim_seconds, args.timestep, args.quiet_seconds)
            return generate(args, simulation)
        for name in ("summary.json", "tag-summary.json", "prepare-summary.json"):
            path = args.path / name
            if path.exists():
                print(path)
                print(json.dumps(json.loads(path.read_bytes()), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

