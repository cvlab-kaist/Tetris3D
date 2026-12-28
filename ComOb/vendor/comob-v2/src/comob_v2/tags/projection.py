"""Deterministic structural tag-pool projection and approved goldens."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path
from typing import Any

from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import H, Text, U64
from comob_v2.tags.contract import TagContract


def _u64(digest: bytes) -> int:
    return int.from_bytes(digest[:8], "big", signed=False)


def _roles(algorithm: dict[str, Any], category: str, arity: int) -> tuple[str, ...]:
    fixed = algorithm["fixed_role_slots"]
    if category in fixed:
        return tuple(fixed[category])
    if category not in algorithm["member_role_slots"]:
        raise ContractError("projection category has no role-slot rule")
    return ("member",) * arity


def _draw_row_bytes(
    asset_id: str,
    category: str,
    role: str,
    scale_bin_index: int,
    scene_ordinal: int,
    slot_index: int,
    target_scenes: int,
) -> bytes:
    """Encode the closed ASCII-only draw-row schema in canonical key order."""

    return (
        '{"asset_id":"'
        + asset_id
        + '","category":"'
        + category
        + '","role":"'
        + role
        + '","scale_bin_index":'
        + str(scale_bin_index)
        + ',"scene_ordinal":'
        + str(scene_ordinal)
        + ',"slot_index":'
        + str(slot_index)
        + ',"target_scenes":'
        + str(target_scenes)
        + "}\n"
    ).encode("ascii")


def generate_projection(contract: TagContract, target_scenes: int) -> dict[str, Any]:
    """Execute the frozen small-pool projection without placement reasoning."""

    projection = contract.record["projection"]
    target = next((item for item in projection["targets"] if item["target_scenes"] == target_scenes), None)
    if target is None:
        raise ContractError("target scene count is not approved by the tag contract")
    seed = target["seed"]
    quota = target["category_quota"]
    categories = tuple(contract.record["category_order"])
    fixture = projection["golden_fixture"]
    assets = tuple(sorted(fixture["assets"], key=lambda item: item["asset_id"].encode("utf-8")))
    asset_bins = {item["asset_id"]: tuple(item["eligible_scale_bins"]) for item in assets}
    asset_ids = tuple(item["asset_id"] for item in assets)
    algorithm = projection["algorithm"]

    role_pools: dict[tuple[str, str], tuple[str, ...]] = {}
    role_cursors: Counter[tuple[str, str]] = Counter()
    scale_cursors: dict[tuple[str, str, str], int] = {}
    for category in categories:
        possible_roles = (
            tuple(algorithm["fixed_role_slots"].get(category, ()))
            or ("member",)
        )
        for role in possible_roles:
            pool = tuple(
                sorted(
                    asset_ids,
                    key=lambda asset_id: (
                        H(
                            "c3-role-order-v1",
                            U64(seed),
                            Text(category),
                            Text(role),
                            Text(asset_id),
                        ),
                        asset_id.encode("utf-8"),
                    ),
                )
            )
            role_pools[(category, role)] = pool
            for asset_id in asset_ids:
                scale_cursors[(category, role, asset_id)] = _u64(
                    H(
                        "c3-scale-offset-v1",
                        U64(seed),
                        Text(category),
                        Text(role),
                        Text(asset_id),
                    )
                )

    draw_digest = hashlib.sha256()
    asset_counts: Counter[str] = Counter()
    role_scale_counts: Counter[tuple[str, str, str, int]] = Counter()
    category_arity_counts: dict[str, Counter[int]] = {}
    category_draw_counts: Counter[str] = Counter()
    for category in categories:
        arities: Counter[int] = Counter()
        if category in algorithm["arity"]["applicable_categories"]:
            offset = _u64(H("c3-arity-offset-v1", U64(seed), Text(category)))
        else:
            offset = 0
        for scene_ordinal in range(quota):
            arity = 2 + ((scene_ordinal + offset) % 4) if category in algorithm["arity"]["applicable_categories"] else 2
            arities[arity] += 1
            for slot_index, role in enumerate(_roles(algorithm, category, arity)):
                key = (category, role)
                pool = role_pools[key]
                asset_id = pool[role_cursors[key] % len(pool)]
                role_cursors[key] += 1
                scale_key = (category, role, asset_id)
                bins = asset_bins[asset_id]
                scale_bin_index = bins[scale_cursors[scale_key] % len(bins)]
                scale_cursors[scale_key] += 1
                draw_digest.update(
                    _draw_row_bytes(
                        asset_id,
                        category,
                        role,
                        scale_bin_index,
                        scene_ordinal,
                        slot_index,
                        target_scenes,
                    )
                )
                asset_counts[asset_id] += 1
                role_scale_counts[(category, role, asset_id, scale_bin_index)] += 1
                category_draw_counts[category] += 1
        category_arity_counts[category] = arities

    category_results = []
    for category in categories:
        category_results.append(
            {
                "arity_counts": [
                    {"arity": arity, "scene_count": count}
                    for arity, count in sorted(category_arity_counts[category].items())
                ],
                "category": category,
                "object_draw_count": category_draw_counts[category],
                "scene_count": quota,
            }
        )
    role_asset_scale_counts = []
    for category in categories:
        roles = tuple(algorithm["fixed_role_slots"].get(category, ())) or ("member",)
        for role in roles:
            for asset_id in asset_ids:
                for scale_bin_index in asset_bins[asset_id]:
                    role_asset_scale_counts.append(
                        {
                            "asset_id": asset_id,
                            "category": category,
                            "count": role_scale_counts[(category, role, asset_id, scale_bin_index)],
                            "role": role,
                            "scale_bin_index": scale_bin_index,
                        }
                    )
    return {
        "asset_draw_counts": [
            {"asset_id": asset_id, "count": asset_counts[asset_id]} for asset_id in asset_ids
        ],
        "category_results": category_results,
        "draw_stream_sha256": draw_digest.hexdigest(),
        "role_asset_scale_counts": role_asset_scale_counts,
        "schema": "tag-projection-golden-result-v1",
        "seed": seed,
        "target_scenes": target_scenes,
        "total_object_draws": sum(asset_counts.values()),
    }


def _nearest_rank(values: list[int], numerator: int, denominator: int) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    rank = (numerator * len(ordered) + denominator - 1) // denominator
    return ordered[max(0, rank - 1)]


def _reuse_metrics(counts: Counter[str], population: tuple[str, ...]) -> dict[str, Any]:
    if not population:
        raise ContractError("projection role pool is empty")
    values = [counts[asset_id] for asset_id in population]
    total = sum(values)
    mean = Fraction(total, len(values))
    positive = [value for value in values if value]
    ordered = sorted(values)
    gini_numerator = sum(
        (2 * index - len(ordered) - 1) * value
        for index, value in enumerate(ordered, start=1)
    )
    gini = Fraction(gini_numerator, len(ordered) * total) if total else Fraction()
    return {
        "eligible_asset_count": len(population),
        "maximum": max(values, default=0),
        "mean": {"den": mean.denominator, "num": mean.numerator},
        "p50": _nearest_rank(values, 1, 2),
        "p95": _nearest_rank(values, 95, 100),
        "positive_p99": _nearest_rank(positive, 99, 100),
        "gini": {"den": gini.denominator, "num": gini.numerator},
        "top_assets": [
            {"asset_id": asset_id, "count": count}
            for asset_id, count in sorted(
                ((asset_id, counts[asset_id]) for asset_id in population),
                key=lambda row: (-row[1], row[0].encode("utf-8")),
            )[:20]
        ],
        "total_draws": total,
        "zero_draw_asset_count": sum(value == 0 for value in values),
    }


def project_role_pools(
    contract: TagContract,
    target_scenes: int,
    role_asset_bins: dict[tuple[str, str], dict[str, tuple[int, ...]]],
) -> dict[str, Any]:
    """Run the frozen projection against observed unique-asset role pools."""

    projection = contract.record["projection"]
    target = next(
        (row for row in projection["targets"] if row["target_scenes"] == target_scenes),
        None,
    )
    if target is None:
        raise ContractError("target scene count is not approved by the tag contract")
    seed = target["seed"]
    quota = target["category_quota"]
    categories = tuple(contract.record["category_order"])
    algorithm = projection["algorithm"]
    ordered_pools: dict[tuple[str, str], tuple[str, ...]] = {}
    for category in categories:
        roles = tuple(algorithm["fixed_role_slots"].get(category, ())) or ("member",)
        for role in roles:
            mapping = role_asset_bins.get((category, role), {})
            if not mapping or any(not bins for bins in mapping.values()):
                raise ContractError(f"projection pool is empty for {category}:{role}")
            ordered_pools[(category, role)] = tuple(
                sorted(
                    mapping,
                    key=lambda asset_id: (
                        H(
                            "c3-role-order-v1",
                            U64(seed),
                            Text(category),
                            Text(role),
                            Text(asset_id),
                        ),
                        asset_id.encode("utf-8"),
                    ),
                )
            )

    role_cursors: Counter[tuple[str, str]] = Counter()
    scale_cursors = {
        (category, role, asset_id): _u64(
            H(
                "c3-scale-offset-v1",
                U64(seed),
                Text(category),
                Text(role),
                Text(asset_id),
            )
        )
        for (category, role), mapping in role_asset_bins.items()
        for asset_id in mapping
    }
    global_counts: Counter[str] = Counter()
    role_counts: dict[tuple[str, str], Counter[str]] = {
        key: Counter() for key in ordered_pools
    }
    category_draws: Counter[str] = Counter()
    category_arities: dict[str, Counter[int]] = {}
    draw_digest = hashlib.sha256()
    for category in categories:
        arities: Counter[int] = Counter()
        varying = category in algorithm["arity"]["applicable_categories"]
        offset = (
            _u64(H("c3-arity-offset-v1", U64(seed), Text(category)))
            if varying
            else 0
        )
        for scene_ordinal in range(quota):
            arity = 2 + ((scene_ordinal + offset) % 4) if varying else 2
            arities[arity] += 1
            for slot_index, role in enumerate(_roles(algorithm, category, arity)):
                key = (category, role)
                pool = ordered_pools[key]
                asset_id = pool[role_cursors[key] % len(pool)]
                role_cursors[key] += 1
                scale_key = (category, role, asset_id)
                bins = role_asset_bins[key][asset_id]
                scale_bin_index = bins[scale_cursors[scale_key] % len(bins)]
                scale_cursors[scale_key] += 1
                draw_digest.update(
                    _draw_row_bytes(
                        asset_id,
                        category,
                        role,
                        scale_bin_index,
                        scene_ordinal,
                        slot_index,
                        target_scenes,
                    )
                )
                global_counts[asset_id] += 1
                role_counts[key][asset_id] += 1
                category_draws[category] += 1
        category_arities[category] = arities

    global_population = tuple(sorted(
        {asset_id for pool in ordered_pools.values() for asset_id in pool},
        key=lambda value: value.encode("utf-8"),
    ))
    role_results = []
    for category in categories:
        roles = tuple(algorithm["fixed_role_slots"].get(category, ())) or ("member",)
        for role in roles:
            key = (category, role)
            role_results.append(
                {
                    "category": category,
                    "reuse": _reuse_metrics(role_counts[key], tuple(sorted(
                        role_asset_bins[key], key=lambda value: value.encode("utf-8")
                    ))),
                    "role": role,
                }
            )
    global_reuse = _reuse_metrics(global_counts, global_population)
    return {
        "category_results": [
            {
                "arity_counts": [
                    {"arity": arity, "scene_count": count}
                    for arity, count in sorted(category_arities[category].items())
                ],
                "category": category,
                "object_draw_count": category_draws[category],
                "scene_count": quota,
            }
            for category in categories
        ],
        "draw_stream_sha256": draw_digest.hexdigest(),
        "global_reuse": global_reuse,
        "maximum_reuse_cap": 60,
        "maximum_reuse_cap_passes": global_reuse["maximum"] <= 60,
        "role_results": role_results,
        "schema": "comob-v2-observed-tag-projection-v1",
        "seed": seed,
        "target_scenes": target_scenes,
        "total_object_draws": sum(global_counts.values()),
    }


def verify_projection_golden(contract: TagContract, path: str | Path, target_scenes: int) -> dict[str, Any]:
    expected_file = contract.record["projection"]["golden_fixture"]["result_files"][str(target_scenes)]
    data = read_regular_nofollow(path, max_bytes=1 << 20)
    if len(data) != expected_file["size_bytes"] or hashlib.sha256(data).hexdigest() != expected_file["sha256_including_one_lf"]:
        raise IntegrityError("tag projection golden file differs from approval")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise IntegrityError("tag projection golden has invalid LF framing")
    expected = strict_loads(data[:-1], require_canonical=True)
    actual = generate_projection(contract, target_scenes)
    if actual != expected or canonical_dumps(actual) + b"\n" != data:
        raise IntegrityError("tag projection implementation does not reproduce approved bytes")
    return actual
