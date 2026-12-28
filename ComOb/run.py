#!/usr/bin/env python3
"""Run with the pinned comob-v2 Python; no editable install is required."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/comob-v2/src"), str(ROOT / "vendor/comob-v3/src")]

if __name__ == "__main__":
    from comob_generator.cli import main
    raise SystemExit(main())

