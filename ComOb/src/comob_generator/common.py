from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
from decimal import Decimal
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TAG_CONFIG = ROOT / "configs/quality-v2.json"
INTERACTIONS = ("stacking", "leaning", "touching", "containing", "piled")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(path, json_bytes(value))


def atomic_jsonl(path, rows):
    atomic_bytes(path, b"".join(json_bytes(row) for row in rows))


@contextmanager
def exclusive_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another writer owns {root}") from exc
        yield


def producer_hash(stage):
    """Only the relevant stage and its engine dependencies invalidate its cache."""
    if stage == "generate":
        files = list((ROOT / "vendor/comob-v2/src").rglob("*.py"))
    else:
        engine = ROOT / "vendor/comob-v2/src/comob_v2"
        files = [*engine.joinpath("tags").rglob("*.py"), *engine.joinpath("contracts").rglob("*.py"),
                 engine / "pipeline/composition_cache.py", engine / "assets/importer.py",
                 engine / "assets/gltf_rest_pose.py", engine / "assets/gltf_skin_grid.py", engine / "__init__.py"]
    files += list((ROOT / "vendor/comob-v2/configs").rglob("*.json"))
    files += [ROOT / "run.py", Path(__file__), ROOT / "src/comob_generator/workers.py"]
    files += [DEFAULT_TAG_CONFIG]
    if stage == "generate":
        files += list((ROOT / "vendor/comob-v3/src").rglob("*.py"))
        files += [ROOT / "src/comob_generator/generate.py"]
        files += [ROOT / "src/comob_generator/collision.py"]
        files += [ROOT / "src/comob_generator/source_tags.py"]
    else:
        files += [ROOT / "src/comob_generator/pool.py"]
        files += [ROOT / "src/comob_generator/source_tags.py"]
    return digest({"stage": stage, "runtime": runtime_versions(),
                   "files": {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(set(files))}})


def runtime_versions():
    return {"python": sys.version.split()[0], **{name: metadata.version(name) for name in
            ("numpy", "scipy", "mujoco", "python-fcl", "coacd", "trimesh", "dracox")}}


def bind_identity(root, identity):
    path = Path(root) / "run-identity.json"
    if path.exists():
        old = read_json(path)
        if old != identity:
            changed = sorted(k for k in old.keys() | identity.keys() if old.get(k) != identity.get(k))
            raise ValueError(f"Resume identity mismatch ({', '.join(changed)}); use a new output directory")
    else:
        unexpected = [p.name for p in Path(root).iterdir() if p.name != ".lock"]
        if unexpected:
            raise ValueError(f"Output has files but no identity: {unexpected[:5]}")
        atomic_json(path, identity)


@dataclass(frozen=True)
class Simulation:
    seconds: float = 8.0
    timestep: float = 0.002
    quiet_seconds: float = 0.5

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.steps < 2 * self.quiet_steps:
            raise ValueError("sim-seconds must cover at least two quiet windows")

    def _steps(self, seconds):
        ratio = Decimal(str(seconds)) / Decimal(str(self.timestep))
        if ratio != ratio.to_integral_value():
            raise ValueError("Simulation and quiet durations must be exact multiples of timestep")
        return int(ratio)

    @property
    def steps(self):
        return self._steps(self.seconds)

    @property
    def quiet_steps(self):
        return self._steps(self.quiet_seconds)

    def record(self):
        return {**asdict(self), "steps": self.steps, "quiet_steps": self.quiet_steps}

    def v2_config(self):
        config = dict(read_json(DEFAULT_TAG_CONFIG)["composition"])
        config.update(settle_steps=self.steps, piled_settle_steps=self.steps,
                      quiet_steps=self.quiet_steps, timestep_seconds=self.timestep)
        return config

    def v3_arguments(self):
        return dict(settle_steps=self.steps, containing_settle_steps=self.steps,
                    piled_settle_steps=self.steps, quiet_steps=self.quiet_steps,
                    timestep_seconds=self.timestep)

