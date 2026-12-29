from pathlib import Path

from .config import atomic_json, read_json, scientific_identity


def publish(cfg, options):
    root = Path(cfg["output_dir"])
    current = dict(cfg)
    canonical = root / "config_resolved.json"
    if canonical.exists():
        if scientific_identity(read_json(canonical)) != scientific_identity(current):
            raise ValueError("existing run has different model/learning semantics; choose a new run name")
    else:
        atomic_json(canonical, current)
    actual = Path(options["attempt_dir"]) / "config_resolved.json"
    atomic_json(actual, current)
    print(f"[ICON3D] actual resolved config: {actual}", flush=True)
