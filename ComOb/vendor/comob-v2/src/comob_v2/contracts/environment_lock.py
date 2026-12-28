"""Verified bootstrap for the mixed conda/pip COMOB-v2 environment lock.

The lock is a valid conda ``@EXPLICIT`` file.  Direct pip wheels are carried in
strict comment records so the same immutable file is the sole dependency input
for both installers.  Conda verifies each artifact MD5 and pip verifies each
wheel SHA-256 from its URL fragment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Final, Sequence
from urllib.parse import urlsplit

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import ContractError, IntegrityError

LOCK_CAP: Final[int] = 1 << 20
LOCK_PLATFORM: Final[str] = "linux-64"
PYTHON_VERSION: Final[str] = "3.11.15"
HEADER_LINES: Final[frozenset[str]] = frozenset(
    {
        "# COMOB-v2 reproducible environment lock v1",
        "# Standard @EXPLICIT conda artifacts carry MD5 fragments.",
        "# PIP-WHEEL comment records are mandatory direct wheel URLs with SHA-256.",
        "# Create only through: python -m comob_v2.contracts.environment_lock create --lock THIS --prefix PREFIX",
        "# platform: linux-64",
        "# created-by: conda 24.11.3 / pip 26.1.2",
    }
)
CONDA_URL = re.compile(r"^https://[^\s#]+#(?P<md5>[0-9a-f]{32})$")
PIP_WHEEL = re.compile(
    r"^# PIP-WHEEL (?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)=="
    r"(?P<version>[A-Za-z0-9][A-Za-z0-9.!+_-]*) "
    r"(?P<url>https://[^\s#]+\.whl)#sha256=(?P<sha256>[0-9a-f]{64})$"
)

EXPECTED_CONDA: Final[dict[str, str]] = {
    "networkx": "3.6.1",
    "pip": "26.1.2",
    "python": PYTHON_VERSION,
    "setuptools": "83.0.0",
    "wheel": "0.47.0",
}
EXPECTED_WHEELS: Final[dict[str, str]] = {
    "absl-py": "2.5.0",
    "attrs": "26.1.0",
    "coacd": "1.0.12",
    "cython": "3.2.9",
    "etils": "1.14.0",
    "fsspec": "2026.7.0",
    "glfw": "2.10.2",
    "iniconfig": "2.3.0",
    "jsonschema": "4.25.1",
    "jsonschema-specifications": "2025.9.1",
    "mujoco": "3.11.0",
    "numpy": "2.2.6",
    "pluggy": "1.6.0",
    "pygments": "2.20.0",
    "pyopengl": "3.1.10",
    "pytest": "8.4.2",
    "python-fcl": "0.7.0.11",
    "referencing": "0.37.0",
    "rpds-py": "2026.6.3",
    "scipy": "1.15.3",
    "trimesh": "4.12.2",
    "typing-extensions": "4.16.0",
    "zipp": "4.1.0",
}


def _normalized_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


@dataclass(frozen=True, slots=True)
class WheelArtifact:
    name: str
    version: str
    url: str
    sha256: str

    @property
    def verified_url(self) -> str:
        return f"{self.url}#sha256={self.sha256}"


@dataclass(frozen=True, slots=True)
class EnvironmentLock:
    conda_urls: tuple[str, ...]
    wheel_artifacts: tuple[WheelArtifact, ...]

    def summary(self) -> dict[str, object]:
        return {
            "conda_artifact_count": len(self.conda_urls),
            "platform": LOCK_PLATFORM,
            "python_version": PYTHON_VERSION,
            "schema": "environment-lock-verification-v1",
            "status": "PASS",
            "wheel_artifact_count": len(self.wheel_artifacts),
        }


def _conda_name_version(url: str) -> tuple[str, str]:
    path = urlsplit(url).path
    filename = Path(path).name
    if filename.endswith(".conda"):
        stem = filename[:-6]
    elif filename.endswith(".tar.bz2"):
        stem = filename[:-8]
    else:
        raise IntegrityError(f"unsupported conda artifact suffix: {filename}")
    try:
        name, version, _build = stem.rsplit("-", 2)
    except ValueError as exc:
        raise IntegrityError(f"invalid conda artifact filename: {filename}") from exc
    return _normalized_name(name), version


def parse_lock(data: bytes) -> EnvironmentLock:
    """Parse and validate every meaningful byte in a lock file."""

    if not isinstance(data, bytes) or len(data) > LOCK_CAP:
        raise ContractError("environment lock must be bytes no larger than 1 MiB")
    try:
        text = data.decode("ascii", "strict")
    except UnicodeError as exc:
        raise IntegrityError("environment lock must be strict ASCII") from exc
    if not text.endswith("\n") or "\r" in text:
        raise IntegrityError("environment lock must use LF lines and one final newline")
    lines = text[:-1].split("\n")
    if lines.count("@EXPLICIT") != 1:
        raise IntegrityError("environment lock must contain exactly one @EXPLICIT marker")
    marker = lines.index("@EXPLICIT")
    if frozenset(lines[:marker]) != HEADER_LINES or len(lines[:marker]) != len(HEADER_LINES):
        raise IntegrityError("environment lock header is missing, duplicated, or unknown")

    conda_urls: list[str] = []
    wheels: list[WheelArtifact] = []
    seen_conda_urls: set[str] = set()
    seen_wheels: set[str] = set()
    for line in lines[marker + 1 :]:
        conda_match = CONDA_URL.fullmatch(line)
        if conda_match is not None:
            if line in seen_conda_urls:
                raise IntegrityError("duplicate conda artifact URL")
            if "/linux-64/" not in line and "/noarch/" not in line:
                raise IntegrityError("conda artifact is not linux-64/noarch")
            seen_conda_urls.add(line)
            conda_urls.append(line)
            continue
        wheel_match = PIP_WHEEL.fullmatch(line)
        if wheel_match is not None:
            name = _normalized_name(wheel_match.group("name"))
            if name in seen_wheels:
                raise IntegrityError(f"duplicate wheel distribution: {name}")
            seen_wheels.add(name)
            wheels.append(
                WheelArtifact(
                    name=name,
                    version=wheel_match.group("version"),
                    url=wheel_match.group("url"),
                    sha256=wheel_match.group("sha256"),
                )
            )
            continue
        raise IntegrityError(f"unknown environment-lock row: {line!r}")
    if not conda_urls or not wheels:
        raise IntegrityError("environment lock has an empty conda or wheel section")

    conda_versions: dict[str, str] = {}
    for url in conda_urls:
        name, version = _conda_name_version(url)
        if name in conda_versions:
            raise IntegrityError(f"duplicate conda distribution: {name}")
        conda_versions[name] = version
    for name, expected in EXPECTED_CONDA.items():
        if conda_versions.get(name) != expected:
            raise IntegrityError(f"conda pin mismatch for {name}: expected {expected}")
    wheel_versions = {item.name: item.version for item in wheels}
    if wheel_versions != EXPECTED_WHEELS:
        missing = sorted(set(EXPECTED_WHEELS) - set(wheel_versions))
        extra = sorted(set(wheel_versions) - set(EXPECTED_WHEELS))
        mismatched = sorted(
            name
            for name in set(EXPECTED_WHEELS) & set(wheel_versions)
            if EXPECTED_WHEELS[name] != wheel_versions[name]
        )
        raise IntegrityError(
            f"wheel pin set mismatch: missing={missing}, extra={extra}, mismatched={mismatched}"
        )
    return EnvironmentLock(tuple(conda_urls), tuple(wheels))


def load_lock(path: str | Path) -> EnvironmentLock:
    return parse_lock(read_regular_nofollow(path, max_bytes=LOCK_CAP))


def _safe_new_prefix(value: str | Path) -> Path:
    supplied = Path(value)
    if not supplied.is_absolute():
        raise ContractError("environment prefix must be an explicit absolute path")
    prefix = supplied.absolute()
    forbidden = {Path("/"), Path.home().absolute(), Path(__file__).absolute().parents[3]}
    if prefix in forbidden or len(prefix.parts) < 3:
        raise ContractError("environment prefix is too broad")
    if os.path.lexists(prefix):
        raise ContractError("environment prefix already exists")
    parent = prefix.parent
    if not parent.is_dir() or parent.is_symlink():
        raise ContractError("environment prefix parent must be an existing real directory")
    return prefix


def _run_checked(command: Sequence[str], *, cwd: Path | None = None) -> None:
    try:
        subprocess.run(list(command), cwd=cwd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError(f"environment bootstrap command failed: {command[0]}") from exc


def _default_conda() -> str:
    configured = os.environ.get("CONDA_EXE")
    if configured and Path(configured).is_file():
        return configured
    discovered = shutil.which("conda")
    if discovered is not None:
        return discovered
    raise ContractError("no conda executable was found")


def verify_prefix(prefix: str | Path) -> dict[str, object]:
    root = Path(prefix).absolute()
    python = root / "bin" / "python"
    try:
        resolved_python = python.resolve(strict=True)
        resolved_python.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ContractError("prefix Python must resolve to a file inside the prefix") from exc
    if not resolved_python.is_file():
        raise ContractError("prefix has no regular Python executable")
    expected = {**EXPECTED_CONDA, **EXPECTED_WHEELS}
    expected.pop("python")
    probe = (
        "import importlib.metadata as m,json,sys;"
        "names=json.loads(sys.argv[1]);"
        "print(json.dumps({'python':'.'.join(map(str,sys.version_info[:3])),"
        "'versions':{n:m.version(n) for n in names}},sort_keys=True))"
    )
    try:
        completed = subprocess.run(
            [str(python), "-c", probe, json.dumps(sorted(expected))],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        observed = json.loads(completed.stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise ContractError("cannot inspect installed environment versions") from exc
    if observed.get("python") != PYTHON_VERSION:
        raise IntegrityError("installed Python version does not match the lock")
    mismatches = {
        name: [expected[name], observed.get("versions", {}).get(name)]
        for name in sorted(expected)
        if observed.get("versions", {}).get(name) != expected[name]
    }
    if mismatches:
        raise IntegrityError(f"installed distribution versions differ: {mismatches}")
    import_probe = "import coacd,fcl,jsonschema,mujoco,networkx,numpy,pytest,scipy,trimesh"
    _run_checked([str(python), "-c", import_probe])
    return {
        "distribution_count": len(expected),
        "prefix": str(root),
        "python_version": PYTHON_VERSION,
        "schema": "environment-prefix-verification-v1",
        "status": "PASS",
    }


def create_prefix(
    lock_path: str | Path,
    prefix: str | Path,
    *,
    conda_executable: str | None = None,
    project_root: str | Path | None = None,
) -> dict[str, object]:
    lock_file = Path(lock_path).absolute()
    parsed = load_lock(lock_file)
    destination = _safe_new_prefix(prefix)
    conda = conda_executable or _default_conda()
    _run_checked(
        [
            conda,
            "create",
            "--yes",
            "--no-default-packages",
            "--prefix",
            str(destination),
            "--file",
            str(lock_file),
        ]
    )
    python = destination / "bin" / "python"
    _run_checked(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "--no-deps",
            *(item.verified_url for item in parsed.wheel_artifacts),
        ]
    )
    if project_root is not None:
        source = Path(project_root).absolute()
        if not (source / "pyproject.toml").is_file():
            raise ContractError("project root has no pyproject.toml")
        _run_checked(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-deps",
                "--no-build-isolation",
                "--editable",
                str(source),
            ]
        )
    result = verify_prefix(destination)
    return {**result, "lock": str(lock_file), "project_installed": project_root is not None}


def _emit(value: object) -> None:
    sys.stdout.buffer.write(canonical_dumps(value) + b"\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m comob_v2.contracts.environment_lock", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", allow_abbrev=False)
    verify.add_argument("--lock", required=True)
    inspect_prefix = sub.add_parser("verify-prefix", allow_abbrev=False)
    inspect_prefix.add_argument("--prefix", required=True)
    create = sub.add_parser("create", allow_abbrev=False)
    create.add_argument("--lock", required=True)
    create.add_argument("--prefix", required=True)
    create.add_argument("--conda")
    create.add_argument("--project-root")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            _emit(load_lock(args.lock).summary())
        elif args.command == "verify-prefix":
            _emit(verify_prefix(args.prefix))
        else:
            _emit(
                create_prefix(
                    args.lock,
                    args.prefix,
                    conda_executable=args.conda,
                    project_root=args.project_root,
                )
            )
        return 0
    except ContractError as exc:
        sys.stderr.write(json.dumps({"error": str(exc), "status": "ERROR"}, sort_keys=True) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
