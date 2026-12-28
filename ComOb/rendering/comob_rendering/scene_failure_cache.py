"""One exact-input, deterministic scene-construction failure per worker.

Unsupported inputs always use the original constructor. Before reusing an
error, rehash every geometry/source dependency and verify the snapshot again.
"""
import hashlib
import json
from pathlib import Path
import re
import struct


NUMBER = r"(?:-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf)"
INNER = (r"appearance/cache coordinate alignment has no exact signed-axis "
         r"solution: vertex_overlap=" + NUMBER + r" bounds_error=" + NUMBER)
FAILURES = tuple(re.compile(pattern) for pattern in (
    r"appearance/cache alignment failed in default, static and evaluated GLB modes; "
    r"default=\(" + INNER + r"\); static=\(" + INNER + r"\); evaluated=\(" + INNER + r"\)",
    r"appearance/cache alignment failed in default, static, evaluated and source-loader static modes; "
    r"default=\(" + INNER + r"\); static=\(" + INNER + r"\); evaluated=\(" + INNER +
    r"\); source_loader=\(" + INNER + r"\)",
))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stat_identity(path):
    value = Path(path).stat()
    return (value.st_dev, value.st_ino, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def self_contained_glb(path):
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            return False
        magic, version, size, count, kind = struct.unpack("<4sIIII", header)
        if (magic != b"glTF" or version != 2 or size != path.stat().st_size
                or kind != 0x4E4F534A or not 0 < count <= min(size - 20, 16 * 1024**2)):
            return False
        document = json.loads(stream.read(count).decode("utf-8"))
    def closed(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "uri" and (not isinstance(item, str) or not item.startswith("data:")):
                    return False
                if not closed(item):
                    return False
        elif isinstance(value, list):
            return all(closed(item) for item in value)
        return True
    return isinstance(document, dict) and closed(document)


class SceneFailureCache:
    def __init__(self, namespace):
        self.namespace = namespace
        self.errors = {}
        self.hits = 0
        self.stores = 0

    def clear(self):
        self.errors.clear()

    def snapshot(self, contract_path, config):
        try:
            path = Path(contract_path).resolve()
            raw = path.read_bytes()
            contract = json.loads(raw)
            if contract.get("schema") != "comob-compact-render-scene-v1" or not contract.get("objects"):
                return None
            root = path.parents[3]
            dependencies = {str(path): hashlib.sha256(raw).hexdigest()}
            for row in contract["objects"]:
                geometry = row["geometry"]
                if geometry["kind"] != "comob-v2-composition-cache":
                    return None
                mesh = Path(geometry["path"])
                if not mesh.is_absolute():
                    mesh = root / mesh
                mesh = mesh.resolve()
                if mesh.suffix.lower() != ".npz":
                    return None
                dependencies[str(mesh)] = geometry["sha256"]
                source = row["appearance_source"]
                if (source.get("schema") != "comob-appearance-source-v1"
                        or source.get("kind") != "trellis"
                        or source.get("member_path") is not None):
                    return None
                appearance = Path(source["container_path"]).resolve()
                if (appearance.suffix.lower() != ".glb"
                        or appearance.stat().st_size != int(source["declared_payload_size"])
                        or not self_contained_glb(appearance)):
                    return None
                dependencies[str(appearance)] = source["declared_payload_sha256"]
            if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in dependencies.values()):
                return None
            identity = {"contract": str(path), "dependencies": dependencies,
                        "stats": {p: stat_identity(p) for p in dependencies},
                        "config": config, "code": self.namespace()}
            key = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
            return {"key": key, "contract": str(path), "dependencies": dependencies,
                    "config": json.loads(json.dumps(config))}
        except Exception:
            return None

    def verified(self, snapshot):
        if snapshot is None:
            return False
        try:
            if any(sha256(path) != expected
                   for path, expected in snapshot["dependencies"].items()):
                return False
            after = self.snapshot(snapshot["contract"], snapshot["config"])
            return after is not None and after["key"] == snapshot["key"]
        except Exception:
            return False

    def get(self, snapshot):
        if snapshot is None or snapshot["key"] not in self.errors:
            return None
        if not self.verified(snapshot):
            self.clear()
            return None
        self.hits += 1
        return dict(self.errors[snapshot["key"]], scene_failure_reused=True,
                    failure_input_sha256=snapshot["key"])

    def remember(self, snapshot, payload):
        if (payload.get("error_type") != "RuntimeError"
                or not any(pattern.fullmatch(str(payload.get("error", "")))
                           for pattern in FAILURES)
                or not self.verified(snapshot)):
            return False
        # One constructor only; never keep exception objects or Blender data.
        self.errors = {snapshot["key"]: {
            key: payload[key] for key in ("ok", "op", "error_type", "error", "traceback")
        }}
        self.stores += 1
        return True
