"""Read ComOb-compositions-v1 with the Python 3.10+ standard library."""

import argparse
import gzip
import hashlib
import json
from itertools import islice
from pathlib import Path

GROUPS = ("primitive-train", "toys-primitive", "toys-object-only")


def _shards(root, group):
    if group is not None and group not in GROUPS:
        raise ValueError("Unknown group")
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "ComOb-compositions-v1":
        raise ValueError("Expected a ComOb-compositions-v1 manifest")
    for name, dataset in manifest["datasets"].items():
        if group is None or group == dataset["group"]:
            for shard in dataset["shards"]:
                path = (root / shard["file"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Shard path outside the dataset directory")
                yield name, shard, path


def verify(root, group=None):
    """Verify compressed bytes against the manifest and return the scene count."""
    count = 0
    for _, shard, path in _shards(root, group):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != shard["bytes"] or digest.hexdigest() != shard["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        count += shard["scenes"]
    if not count:
        raise ValueError("No scenes found for the requested selection")
    return count


def iter_scenes(root, group, evaluated_only=False):
    """Stream records, adding the source dataset key from the manifest."""
    if group not in GROUPS:
        raise ValueError("Unknown group")
    if evaluated_only and group == "primitive-train":
        raise ValueError("The training split has no evaluation selection")
    for name, _, path in _shards(root, group):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                scene = json.loads(line)
                if evaluated_only and scene["evaluation"] is None:
                    continue
                yield {"dataset": name, **scene}


def local_to_world(obj):
    """4x4 transform for column vectors, with output in source metres."""
    w, x, y, z = obj["quaternion_wxyz"]
    a, b, c = obj["position_m"]
    s = obj["scale_m"] if obj["kind"] == "real_object" else 1.0
    k = 2.0 * s / (w*w + x*x + y*y + z*z)
    return [
        [s - k*(y*y + z*z), k*(x*y - w*z), k*(x*z + w*y), a],
        [k*(x*y + w*z), s - k*(x*x + z*z), k*(y*z - w*x), b],
        [k*(x*z - w*y), k*(y*z + w*x), s - k*(x*x + y*y), c],
        [0.0, 0.0, 0.0, 1.0],
    ]


def local_to_render(scene, obj):
    """Apply primitive-scene normalization after the source transform."""
    if "normalization" not in scene:
        raise ValueError("Object-only scenes use the source frame")
    norm = scene["normalization"]
    matrix = local_to_world(obj)
    for row, center in zip(matrix[:3], norm["center_m"], strict=True):
        row[3] -= center
        row[:] = [norm["scale"] * x for x in row]
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing manifest.json")
    parser.add_argument("group", choices=GROUPS, nargs="?")
    parser.add_argument("--verify", action="store_true", help="Check dataset shard hashes and exit")
    parser.add_argument("--evaluated-only", action="store_true", help="Select the Toys4K evaluation rows")
    parser.add_argument("--matrices", action="store_true", help="Include 4x4 matrices for each object")
    parser.add_argument("--limit", type=int, help="Maximum number of scenes to print")
    args = parser.parse_args()
    if args.verify:
        print(f"Verified data shards covering {verify(args.root, args.group):,} scenes.")
        return
    if not args.group:
        parser.error("Please choose a group or pass --verify")
    if args.evaluated_only and args.group == "primitive-train":
        parser.error("--evaluated-only requires a Toys4K group")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    scenes = iter_scenes(args.root, args.group, args.evaluated_only)
    for scene in islice(scenes, args.limit):
        if args.matrices:
            for obj in scene["objects"]:
                obj["local_to_world"] = local_to_world(obj)
                if "normalization" in scene:
                    obj["local_to_render"] = local_to_render(scene, obj)
        print(json.dumps(scene, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
