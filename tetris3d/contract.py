"""User-supplied object identities, physical relations and causal generation order."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

SUPPORT_INSTANCE = 1 << 20
SUPPORT_SOURCE = "depth_support_plane"
RELATIONS = {"none": 0, "onto": 1, "contact": 2, "contain": 3, "lean": 4}
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
RESERVED = {"floor", SUPPORT_SOURCE, "input", "output", "prepared", "inference"}


def read(path):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON field {k}")
            obj[k] = v
        return obj

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def write(path, value):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(dest)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def compile_plan(objects: list, plan: dict) -> dict:
    """Bind edges to past sources. Never infer or reorder the supplied list."""
    if not isinstance(objects, list) or not objects:
        raise ValueError("objects must be a nonempty array")
    inventory = {}
    seen = set()
    for obj in objects:
        name, label = obj["id"], obj["instance_id"]
        if not isinstance(name, str) or not ID.fullmatch(name) or name in RESERVED or name in inventory:
            raise ValueError(f"Unsafe, reserved or duplicate object id {name!r}")
        if type(label) is not int or not 1 <= label <= 65535 or label in seen:
            raise ValueError(f"Invalid or repeated instance_id for {name}")
        inventory[name] = label
        seen.add(label)
    order = plan.get("generation_order")
    if (
        not isinstance(order, list)
        or not all(isinstance(k, str) for k in order)
        or len(order) != len(inventory)
        or set(order) != set(inventory)
    ):
        raise ValueError("generation_order must list each object id exactly once")
    if not isinstance(plan.get("relations"), list):
        raise ValueError("Supply relations explicitly, including [] for no labeled edges")
    rank = {key: i for i, key in enumerate(order)}
    rank["floor"] = -1
    relations = {}
    for i, edge in enumerate(plan["relations"]):
        if not isinstance(edge, dict) or set(edge) != {"source", "target", "type"}:
            raise ValueError(f"relations[{i}] needs source, target and type")
        src, dst, kind = (edge[k] for k in ("source", "target", "type"))
        if (
            not all(isinstance(k, str) for k in (src, dst, kind))
            or src not in rank
            or dst not in inventory
        ):
            raise ValueError(f"Unknown source or target at relations[{i}]")
        if rank[src] >= rank[dst]:
            raise ValueError(f"relations[{i}] {src} must precede {dst} in generation_order")
        if kind not in RELATIONS or (src, dst) in relations:
            raise ValueError(f"Unknown type or duplicate edge at relations[{i}]")
        relations[src, dst] = kind
    steps = []
    for i, target in enumerate(order):
        contexts = []
        for src in ["floor", *order[:i]]:
            kind = relations.get((src, target), "none")
            floor = src == "floor"
            contexts.append(
                dict(
                    source_id=SUPPORT_SOURCE if floor else src,
                    instance_id=SUPPORT_INSTANCE if floor else inventory[src],
                    relation=kind,
                    relation_id=RELATIONS[kind],
                    geometry="support_plane" if floor else "previous_generated_mesh",
                )
            )
        steps.append(dict(rank=i, object_key=target, instance_id=inventory[target], contexts=contexts))
    return dict(generation_order=order, relations=plan["relations"], steps=steps)


def relation_bindings(step, sources):
    expected = step["contexts"]
    if sources != [row["source_id"] for row in expected]:
        raise ValueError("Generated sources differ from the supplied causal plan")
    return (
        {row["instance_id"]: row["relation_id"] for row in expected},
        {row["source_id"]: row["relation_id"] for row in expected},
    )


def select_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    *,
    reliable: bool,
    ratio: float,
    border: int = 3,
    seed: int = 0,
    adaptive: bool = False,
):
    """Return full support and the selected evidence on the native pixel lattice."""
    from pixal3d.inference.depth_filter import depth_discontinuity_keep_mask
    from scripts.support_plane import depth_visible_mask

    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("--depth-ratio must be in (0, 1]")
    if type(border) is not int or not 0 <= border <= 128:
        raise ValueError("--border-px must be in [0, 128]")
    if depth.ndim != 2 or depth.shape != mask.shape or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected matching depth and a nonempty visible mask")
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    y0, x0 = rows[0], columns[0]
    roi = np.s_[y0 : rows[-1] + 1, x0 : columns[-1] + 1]
    local, z = mask[roi], depth[roi]
    valid = depth_visible_mask(z, local, pixels=0)
    if reliable:
        # Relax mask erosion before shrinking the discontinuity band.
        margins = [(border, 3)]
        if adaptive:
            margins = [(b, radius) for radius in (3, 2, 1, 0) for b in range(border, -1, -1)]
        for b, radius in margins:
            interior = depth_visible_mask(z, local, pixels=b)
            pool, _, _ = depth_discontinuity_keep_mask(z, interior, radius=radius)
            if math.ceil(np.count_nonzero(pool) * ratio) >= 64:
                break
    else:
        interior = pool = valid
    y, x = np.nonzero(pool)
    ids = (y + y0) * mask.shape[1] + (x + x0)
    if reliable:
        dist = distance_transform_edt(np.pad(local, 1))[1:-1, 1:-1]
        ranked = ids[np.lexsort((ids, -dist[y, x]))]
    else:
        ranked = np.random.default_rng(seed).permutation(ids)
    if not len(ids):
        raise ValueError("No usable depth pixels. Check the mask, border and depth units.")
    retained = np.sort(ranked[: math.ceil(len(ids) * ratio)])
    audit = dict(
        valid=int(valid.sum()),
        interior=int(interior.sum()),
        full=len(ids),
        selected=len(retained),
        ratio=ratio,
        reliable=reliable,
        border_px=b if reliable else 0,
    )
    if reliable and (b, radius) != (border, 3):
        audit.update(jump_radius=radius, requested_border_px=border)
    return ids, retained, audit
