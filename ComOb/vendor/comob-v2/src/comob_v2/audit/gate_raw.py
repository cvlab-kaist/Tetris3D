"""Canonical binary evidence from which every balance gate is recomputed."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import struct
from typing import Final

from comob_v2.audit.gate_authority import (
    POPULATION_SCOPES,
    SOURCE_ORDER,
    validate_eligibility_authority,
)
from comob_v2.contracts.balance_policy import evaluate_population
from comob_v2.contracts.errors import ContractError, IntegrityError


CATEGORY_ORDER: Final[tuple[str, ...]] = (
    "leaning", "stacking", "containing", "touching", "piled"
)
MAGIC: Final[bytes] = b"COMOBV2GATEV2".ljust(16, b"\0")
VERSION: Final[int] = 2
_PHASE_CODE: Final[dict[str, int]] = {"measured": 1, "projected": 2}
_CODE_PHASE: Final[dict[int, str]] = {value: key for key, value in _PHASE_CODE.items()}
_U32_MAX = (1 << 32) - 1


@dataclass(frozen=True, slots=True)
class GateScene:
    category: str
    asset_ordinals: tuple[int, ...]
    recipe_hash: str


@dataclass(frozen=True, slots=True)
class RawPopulation:
    eligible: int
    slots: int
    unique_used: int
    reuse_ratio: int
    p99_reuse: int
    maximum_reuse: int
    gini: Fraction
    counts_root: str
    source_eligible: tuple[int, int, int, int]
    source_slots: tuple[int, int, int, int]
    source_roots: tuple[str, str, str, str]
    passed: bool


@dataclass(frozen=True, slots=True)
class RawDuplicateMetrics:
    target_scenes: int
    unique_unordered_sets: int
    pair_occurrences: int
    unique_pair_keys: int
    maximum_pair_multiplicity: int
    identical_full_recipe_duplicates: int
    set_keys_root: str
    pair_keys_root: str
    recipe_keys_root: str


@dataclass(frozen=True, slots=True)
class RawGateMetrics:
    phase: str
    nominal_target: int
    definition_hash: str
    catalog_hash: str
    eligibility_authority_sha256: str
    catalog_asset_count: int
    category_counts: Mapping[str, int]
    arity_counts: Mapping[str, Mapping[str, int]]
    populations: Mapping[str, RawPopulation]
    duplicates: RawDuplicateMetrics
    scene_rows_root: str


def raw_evidence_sha256(data: bytes) -> str:
    if not isinstance(data, bytes):
        raise ContractError("raw gate evidence must be bytes")
    return hashlib.sha256(data).hexdigest()


def _framed_root(domain: str, rows: Iterable[bytes]) -> str:
    hasher = hashlib.sha256()
    domain_bytes = domain.encode("ascii", "strict")
    hasher.update(b"comob-v2-gate-root-v1\0")
    hasher.update(struct.pack(">I", len(domain_bytes)))
    hasher.update(domain_bytes)
    for row in rows:
        hasher.update(struct.pack(">Q", len(row)))
        hasher.update(row)
    return hasher.hexdigest()


def _role_scope(category: str, index: int) -> str:
    if category == "leaning":
        return "leaning:reference" if index == 0 else "leaning:subject"
    if category == "stacking":
        return "stacking:base" if index == 0 else "stacking:upper"
    if category == "containing":
        return "containing:container" if index == 0 else "containing:payload"
    if category == "touching":
        return "touching:member"
    return "piled:member"


def _validate_category_arity(category: str, arity: int) -> None:
    allowed = {
        "leaning": {2},
        "stacking": {2, 3, 4, 5},
        "containing": {2, 3, 4, 5},
        "touching": {2},
        "piled": {3, 4, 5},
    }[category]
    if arity not in allowed:
        raise ContractError("raw balance scene uses an impossible category/arity")


def _parse_hash(value: str, label: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise ContractError(f"{label} must be a SHA-256 hex digest")
    try:
        result = bytes.fromhex(value)
    except ValueError as exc:
        raise ContractError(f"{label} must be a SHA-256 hex digest") from exc
    if len(result) != 32:
        raise ContractError(f"{label} must be a SHA-256 hex digest")
    return result


def _scan_scenes(
    scene_factory: Callable[[], Iterable[GateScene]],
    *,
    catalog_asset_count: int,
) -> tuple[
    dict[str, int],
    dict[str, dict[str, int]],
    dict[str, dict[int, int]],
    int,
]:
    category_counts = {category: 0 for category in CATEGORY_ORDER}
    arity_counts = {
        category: {str(arity): 0 for arity in range(2, 6)}
        for category in CATEGORY_ORDER
    }
    observed = {scope: {} for scope in POPULATION_SCOPES}
    prior_key: tuple[int, bytes, tuple[int, ...]] | None = None
    scene_count = 0
    for scene in scene_factory():
        if scene.category not in category_counts:
            raise ContractError("raw balance scene has an unknown category")
        arity = len(scene.asset_ordinals)
        _validate_category_arity(scene.category, arity)
        if len(set(scene.asset_ordinals)) != arity:
            raise ContractError("raw balance scene reuses an asset within one scene")
        if any(
            isinstance(asset, bool)
            or not isinstance(asset, int)
            or not 0 <= asset < catalog_asset_count
            for asset in scene.asset_ordinals
        ):
            raise ContractError("raw balance scene asset ordinal is outside its catalog")
        recipe = _parse_hash(scene.recipe_hash, "recipe hash")
        key = (CATEGORY_ORDER.index(scene.category), recipe, scene.asset_ordinals)
        if prior_key is not None and key <= prior_key:
            raise ContractError("raw balance scenes are not in strict canonical order")
        prior_key = key
        category_counts[scene.category] += 1
        arity_counts[scene.category][str(arity)] += 1
        for index, asset in enumerate(scene.asset_ordinals):
            observed["global"][asset] = observed["global"].get(asset, 0) + 1
            scope = _role_scope(scene.category, index)
            observed[scope][asset] = observed[scope].get(asset, 0) + 1
        scene_count += 1
    return category_counts, arity_counts, observed, scene_count


def encode_gate_raw_evidence(
    *,
    phase: str,
    nominal_target: int,
    definition_hash: str,
    catalog_hash: str,
    catalog_asset_count: int,
    scene_factory: Callable[[], Iterable[GateScene]],
    eligibility_authority_data: bytes,
    eligibility_authority_hash: str,
    source_snapshot_hash: str,
) -> bytes:
    """Encode exact per-asset vectors and every accepted scene in canonical bytes."""

    if phase not in _PHASE_CODE:
        raise ContractError("unknown raw gate phase")
    if nominal_target not in (1_000, 5_000, 100_000, 1_000_000):
        raise ContractError("unknown raw gate target")
    if not 1 <= catalog_asset_count <= _U32_MAX - 1:
        raise ContractError("raw gate catalog asset count is outside uint32 authority")
    category_counts, arity_counts, observed, scene_count = _scan_scenes(
        scene_factory, catalog_asset_count=catalog_asset_count
    )
    authority = validate_eligibility_authority(
        eligibility_authority_data,
        expected_sha256=eligibility_authority_hash,
        expected_catalog_hash=catalog_hash,
        expected_source_snapshot_hash=source_snapshot_hash,
        expected_catalog_asset_count=catalog_asset_count,
    )
    population_entries: dict[str, list[tuple[int, int, int]]] = {}
    evaluation_entries = authority.entries_by_evaluation[(phase, nominal_target)]
    for scope in POPULATION_SCOPES:
        entries = [
            (asset, source_code, observed[scope].get(asset, 0))
            for asset, source_code in evaluation_entries[scope]
        ]
        if not entries:
            raise ContractError("eligibility authority has an empty required population")
        absent = set(observed[scope]) - {asset for asset, _, _ in entries}
        if absent:
            raise ContractError("accepted scene uses an asset outside its role eligibility authority")
        population_entries[scope] = entries

    output = bytearray()
    output.extend(MAGIC)
    output.extend(struct.pack(">IB3xQI", VERSION, _PHASE_CODE[phase], nominal_target, catalog_asset_count))
    output.extend(_parse_hash(definition_hash, "definition hash"))
    output.extend(_parse_hash(catalog_hash, "catalog hash"))
    output.extend(_parse_hash(eligibility_authority_hash, "eligibility authority hash"))
    output.extend(struct.pack(">5Q", *(category_counts[name] for name in CATEGORY_ORDER)))
    output.extend(struct.pack(">20Q", *(
        arity_counts[category][str(arity)]
        for category in CATEGORY_ORDER
        for arity in range(2, 6)
    )))
    output.extend(struct.pack(">I", len(POPULATION_SCOPES)))
    for scope_index, scope in enumerate(POPULATION_SCOPES):
        entries = population_entries[scope]
        output.extend(struct.pack(">B3xI", scope_index, len(entries)))
        for asset, source_code, count in entries:
            output.extend(struct.pack(">IB3xQ", asset, source_code, count))
    output.extend(struct.pack(">Q", scene_count))
    prior_key: tuple[int, bytes, tuple[int, ...]] | None = None
    for scene in scene_factory():
        category_index = CATEGORY_ORDER.index(scene.category)
        recipe = _parse_hash(scene.recipe_hash, "recipe hash")
        key = (category_index, recipe, scene.asset_ordinals)
        if prior_key is not None and key <= prior_key:
            raise ContractError("raw balance scenes changed between encoder passes")
        prior_key = key
        output.extend(struct.pack(">BBH", category_index, len(scene.asset_ordinals), 0))
        output.extend(recipe)
        output.extend(struct.pack(f">{len(scene.asset_ordinals)}I", *scene.asset_ordinals))
    return bytes(output)


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, size: int) -> bytes:
        end = self.offset + size
        if size < 0 or end > len(self.data):
            raise IntegrityError("truncated raw balance evidence")
        result = self.data[self.offset:end]
        self.offset = end
        return result

    def unpack(self, fmt: str) -> tuple[int, ...]:
        parser = struct.Struct(fmt)
        return parser.unpack(self.take(parser.size))


def _multiset_metrics(
    keys: list[int], *, key_bytes: int, domain: str
) -> tuple[int, int, int, str]:
    keys.sort()
    hasher = hashlib.sha256()
    prefix = b"comob-v2-gate-key-multiset-v1\0" + domain.encode("ascii") + b"\0"
    hasher.update(prefix)
    unique = 0
    maximum = 0
    index = 0
    while index < len(keys):
        end = index + 1
        while end < len(keys) and keys[end] == keys[index]:
            end += 1
        multiplicity = end - index
        maximum = max(maximum, multiplicity)
        unique += 1
        hasher.update(keys[index].to_bytes(key_bytes, "big"))
        hasher.update(struct.pack(">Q", multiplicity))
        index = end
    return len(keys), unique, maximum, hasher.hexdigest()


_RAW_METRICS_CACHE: dict[str, RawGateMetrics] = {}


def validate_gate_raw_evidence(
    data: bytes,
    *,
    expected_sha256: str,
    expected_phase: str,
    expected_target: int,
    expected_definition_hash: str,
    expected_catalog_hash: str,
    expected_catalog_asset_count: int,
    expected_eligibility_authority_hash: str,
    expected_source_snapshot_hash: str,
    eligibility_authority_data: bytes,
) -> RawGateMetrics:
    """Resolve, hash, parse, and recompute all balance/diversity raw metrics."""

    actual_hash = raw_evidence_sha256(data)
    if actual_hash != expected_sha256:
        raise IntegrityError("resolved raw gate bytes do not match their declared SHA-256")
    authority = validate_eligibility_authority(
        eligibility_authority_data,
        expected_sha256=expected_eligibility_authority_hash,
        expected_catalog_hash=expected_catalog_hash,
        expected_source_snapshot_hash=expected_source_snapshot_hash,
        expected_catalog_asset_count=expected_catalog_asset_count,
    )
    cached = _RAW_METRICS_CACHE.get(actual_hash)
    if cached is not None:
        result = cached
        if (
            result.phase,
            result.nominal_target,
            result.definition_hash,
            result.catalog_hash,
            result.eligibility_authority_sha256,
            result.catalog_asset_count,
        ) != (
            expected_phase,
            expected_target,
            expected_definition_hash,
            expected_catalog_hash,
            expected_eligibility_authority_hash,
            expected_catalog_asset_count,
        ):
            raise IntegrityError("cached raw gate evidence is bound to different prerequisites")
        return result

    reader = _Reader(data)
    if reader.take(16) != MAGIC:
        raise IntegrityError("raw balance evidence magic mismatch")
    version, phase_code, target, catalog_asset_count = reader.unpack(">IB3xQI")
    if version != VERSION or phase_code not in _CODE_PHASE:
        raise IntegrityError("raw balance evidence version/phase mismatch")
    phase = _CODE_PHASE[phase_code]
    definition_hash = reader.take(32).hex()
    catalog_hash = reader.take(32).hex()
    eligibility_hash = reader.take(32).hex()
    if (
        phase,
        target,
        definition_hash,
        catalog_hash,
        eligibility_hash,
        catalog_asset_count,
    ) != (
        expected_phase,
        expected_target,
        expected_definition_hash,
        expected_catalog_hash,
        expected_eligibility_authority_hash,
        expected_catalog_asset_count,
    ):
        raise IntegrityError("raw balance evidence prerequisite binding mismatch")
    category_values = reader.unpack(">5Q")
    category_counts = dict(zip(CATEGORY_ORDER, category_values, strict=True))
    arity_values = reader.unpack(">20Q")
    arity_counts: dict[str, dict[str, int]] = {}
    value_index = 0
    for category in CATEGORY_ORDER:
        arity_counts[category] = {}
        for arity in range(2, 6):
            arity_counts[category][str(arity)] = arity_values[value_index]
            value_index += 1
    if reader.unpack(">I")[0] != len(POPULATION_SCOPES):
        raise IntegrityError("raw balance evidence population count mismatch")

    parsed_entries: dict[str, list[tuple[int, int, int]]] = {}
    population_roots: dict[str, str] = {}
    source_roots: dict[str, tuple[str, str, str, str]] = {}
    global_sources: dict[int, int] = {}
    evaluation_entries = authority.entries_by_evaluation[(phase, target)]
    for expected_scope_index, scope in enumerate(POPULATION_SCOPES):
        section_start = reader.offset
        scope_index, entry_count = reader.unpack(">B3xI")
        if scope_index != expected_scope_index or entry_count == 0:
            raise IntegrityError("raw population section order/count mismatch")
        entries: list[tuple[int, int, int]] = []
        prior_asset = -1
        per_source_bytes: list[list[bytes]] = [[], [], [], []]
        for _ in range(entry_count):
            asset, source_code, count = reader.unpack(">IB3xQ")
            if asset <= prior_asset or asset >= catalog_asset_count or source_code >= len(SOURCE_ORDER):
                raise IntegrityError("raw population vector is not canonical")
            prior_asset = asset
            row_bytes = struct.pack(">IB3xQ", asset, source_code, count)
            entries.append((asset, source_code, count))
            per_source_bytes[source_code].append(row_bytes)
            if scope == "global":
                global_sources[asset] = source_code
            elif global_sources.get(asset) != source_code:
                raise IntegrityError("role population source/eligibility disagrees with global")
        authority_rows = evaluation_entries[scope]
        if tuple((asset, source) for asset, source, _ in entries) != authority_rows:
            raise IntegrityError(
                "raw population omits or relabels the resolved eligibility authority"
            )
        section = data[section_start:reader.offset]
        population_roots[scope] = _framed_root(
            f"balance-population-counts-v1:{scope}", (section,)
        )
        source_roots[scope] = tuple(
            _framed_root(
                f"balance-source-counts-v1:{scope}:{SOURCE_ORDER[index]}",
                rows,
            )
            for index, rows in enumerate(per_source_bytes)
        )
        parsed_entries[scope] = entries

    scene_section_start = reader.offset
    declared_scene_count = reader.unpack(">Q")[0]
    observed: dict[str, dict[int, int]] = {scope: {} for scope in POPULATION_SCOPES}
    actual_category = {category: 0 for category in CATEGORY_ORDER}
    actual_arity = {
        category: {str(arity): 0 for arity in range(2, 6)}
        for category in CATEGORY_ORDER
    }
    set_keys: list[int] = []
    pair_keys: list[int] = []
    recipe_keys: list[int] = []
    prior_scene_key: tuple[int, bytes, tuple[int, ...]] | None = None
    for _ in range(declared_scene_count):
        category_index, arity, reserved = reader.unpack(">BBH")
        if category_index >= len(CATEGORY_ORDER) or reserved != 0:
            raise IntegrityError("raw balance scene header is noncanonical")
        category = CATEGORY_ORDER[category_index]
        _validate_category_arity(category, arity)
        recipe = reader.take(32)
        assets = reader.unpack(f">{arity}I")
        if len(set(assets)) != arity or any(asset >= catalog_asset_count for asset in assets):
            raise IntegrityError("raw balance scene has invalid asset ordinals")
        scene_key = (category_index, recipe, assets)
        if prior_scene_key is not None and scene_key <= prior_scene_key:
            raise IntegrityError("raw balance scenes are not in strict canonical order")
        prior_scene_key = scene_key
        actual_category[category] += 1
        actual_arity[category][str(arity)] += 1
        for index, asset in enumerate(assets):
            observed["global"][asset] = observed["global"].get(asset, 0) + 1
            scope = _role_scope(category, index)
            observed[scope][asset] = observed[scope].get(asset, 0) + 1
        ordered_assets = tuple(sorted(assets))
        padded = ordered_assets + (_U32_MAX,) * (5 - arity)
        set_bytes = bytes((arity,)) + struct.pack(">5I", *padded)
        set_keys.append(int.from_bytes(set_bytes, "big"))
        for first_index, first in enumerate(ordered_assets):
            for second in ordered_assets[first_index + 1:]:
                pair_keys.append((first << 32) | second)
        recipe_keys.append(int.from_bytes(recipe, "big"))
    if reader.offset != len(data):
        raise IntegrityError("raw balance evidence has trailing bytes")
    scene_rows_root = _framed_root(
        "balance-accepted-scene-rows-v1", (data[scene_section_start:reader.offset],)
    )
    if actual_category != category_counts or actual_arity != arity_counts:
        raise IntegrityError("raw balance scene rows disagree with their header totals")

    populations: dict[str, RawPopulation] = {}
    for scope in POPULATION_SCOPES:
        entries = parsed_entries[scope]
        vector = [count for _, _, count in entries]
        expected_counts = observed[scope]
        if any(expected_counts.get(asset, 0) != count for asset, _, count in entries):
            raise IntegrityError("raw population vector disagrees with accepted scene occurrences")
        if set(expected_counts) - {asset for asset, _, _ in entries}:
            raise IntegrityError("accepted scene uses an asset absent from its eligible population")
        slots = sum(vector)
        source_eligible = tuple(
            sum(source_code == index for _, source_code, _ in entries)
            for index in range(len(SOURCE_ORDER))
        )
        source_slots = tuple(
            sum(count for _, source_code, count in entries if source_code == index)
            for index in range(len(SOURCE_ORDER))
        )
        if slots == 0:
            population = RawPopulation(
                eligible=len(vector), slots=0, unique_used=0, reuse_ratio=0,
                p99_reuse=0, maximum_reuse=0, gini=Fraction(0),
                counts_root=population_roots[scope],
                source_eligible=source_eligible, source_slots=source_slots,
                source_roots=source_roots[scope], passed=False,
            )
        else:
            evaluated = evaluate_population(vector, slots)
            population = RawPopulation(
                eligible=evaluated.eligible,
                slots=evaluated.slots,
                unique_used=evaluated.unique_used,
                reuse_ratio=evaluated.reuse_ratio,
                p99_reuse=evaluated.p99_reuse,
                maximum_reuse=evaluated.maximum_reuse,
                gini=evaluated.gini,
                counts_root=population_roots[scope],
                source_eligible=source_eligible,
                source_slots=source_slots,
                source_roots=source_roots[scope],
                passed=evaluated.passed,
            )
        populations[scope] = population

    set_occurrences, unique_sets, _, set_root = _multiset_metrics(
        set_keys, key_bytes=21, domain="unordered-set"
    )
    pair_occurrences, unique_pairs, max_pair, pair_root = _multiset_metrics(
        pair_keys, key_bytes=8, domain="unordered-pair"
    )
    recipe_occurrences, unique_recipes, _, recipe_root = _multiset_metrics(
        recipe_keys, key_bytes=32, domain="full-recipe"
    )
    if set_occurrences != declared_scene_count or recipe_occurrences != declared_scene_count:
        raise IntegrityError("raw key multisets do not cover every accepted scene")
    duplicates = RawDuplicateMetrics(
        target_scenes=declared_scene_count,
        unique_unordered_sets=unique_sets,
        pair_occurrences=pair_occurrences,
        unique_pair_keys=unique_pairs,
        maximum_pair_multiplicity=max_pair,
        identical_full_recipe_duplicates=recipe_occurrences - unique_recipes,
        set_keys_root=set_root,
        pair_keys_root=pair_root,
        recipe_keys_root=recipe_root,
    )
    result = RawGateMetrics(
        phase=phase,
        nominal_target=target,
        definition_hash=definition_hash,
        catalog_hash=catalog_hash,
        eligibility_authority_sha256=eligibility_hash,
        catalog_asset_count=catalog_asset_count,
        category_counts=category_counts,
        arity_counts=arity_counts,
        populations=populations,
        duplicates=duplicates,
        scene_rows_root=scene_rows_root,
    )
    _RAW_METRICS_CACHE[actual_hash] = result
    return result
