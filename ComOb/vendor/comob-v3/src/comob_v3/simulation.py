"""Static-scaffold proposal, MuJoCo rollout, v2 reduction, and quality gates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
from itertools import product
import math
import time
from typing import Any, Iterable

import numpy as np
import trimesh

from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.errors import ContractError
from comob_v2.interactions.classifier import classify_relations
from comob_v2.interactions.reducer import (
    CONTACT_FRACTION_MIN,
    GROUND_FRACTION_MIN,
    INCLINED_DEGREES_MIN,
    QUIET_ANGULAR_SPEED_MAX,
    QUIET_LINEAR_SPEED_MAX,
    CounterfactualObservation,
    ObjectObservation,
    PairObservation,
    reduce_relations,
)
from comob_v2.pipeline import composition as v2_composition

from .primitives import (
    CATALOG,
    CONTAINABLE_KINDS,
    ObjectBounds,
    PrimitiveInstance,
    generate_primitive,
    rescale_container_aperture_xy,
    rescale_piled_primitive,
    rescale_primitive,
)
from .v2_bridge import (
    PILOT_SCALE_INDEX,
    PILOT_SCALE_M,
    cavity_witness,
    hash_u64,
    provider_witness,
    quaternion_angle_degrees,
    quaternion_multiply,
    rotated_bounds,
    rotation_matrix,
    scene_seed,
    stable_quaternion,
    uniform_quaternion,
)


INTERACTIONS = ("stacking", "leaning", "touching", "containing", "piled")
COLORS = (
    (184, 79, 71, 255),
    (64, 133, 199, 255),
    (97, 173, 97, 255),
    (194, 156, 56, 255),
    (148, 94, 184, 255),
)
SCAFFOLD_COLOR = (75, 139, 224, 150)
REAL_OBJECT_COLOR = (235, 108, 55, 255)
_SOURCE_HULL_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
LEANING_KINDS = CATALOG
PILED_KINDS = ("cylinder", "tube", "cone", "wedge", "box", "sphere")
PILED_MIXED_KINDS = PILED_KINDS
_PILED_TAPERED_KINDS = frozenset({"cone", "wedge", "sphere"})
CELL_PRIMARY_KIND_ATTEMPTS = 20


def _build_piled_mixed_signatures() -> dict[tuple[int, str], tuple[tuple[str, ...], ...]]:
    """Precompute diverse rings whose adjacent 3-D support heights overlap."""

    result: dict[tuple[int, str], tuple[tuple[str, ...], ...]] = {}
    for primitive_count in (2, 3, 4):
        for primary in PILED_MIXED_KINDS:
            rows = []
            for tail in product(PILED_MIXED_KINDS, repeat=primitive_count - 1):
                kinds = (primary, *tail)
                if len(set(kinds)) == 1:
                    continue
                if any(
                    kinds[index] in _PILED_TAPERED_KINDS
                    and kinds[(index + 1) % primitive_count] in _PILED_TAPERED_KINDS
                    for index in range(primitive_count)
                ):
                    continue
                rows.append(kinds)
            result[(primitive_count, primary)] = tuple(rows)
    return result


_PILED_MIXED_SIGNATURES = _build_piled_mixed_signatures()
CONTAINMENT_RATIO_STRATA = (
    ("roomy", 0.65, 0.85),
    ("near_fit", 0.90, 1.10),
    ("oversize", 1.20, 1.65),
)
_REGISTERED_SOURCE_FACE_KEY: tuple[Any, ...] | None = None
_CACHED_SOURCE_BVH_SIGNATURE: tuple[Any, ...] | None = None
_CACHED_SOURCE_BVH: Any | None = None
_ORIGINAL_FCL_GEOMETRY_BUILDER = trimesh.collision.CollisionManager._get_fcl_obj


def _face_array_key(faces: np.ndarray) -> tuple[Any, ...]:
    array = np.asarray(faces)
    return (
        int(array.__array_interface__["data"][0]),
        tuple(int(value) for value in array.shape),
        tuple(int(value) for value in array.strides),
        array.dtype.str,
    )


def _register_real_source_bvh(faces: np.ndarray) -> None:
    """Keep exactly one real-source FCL BVH alive across proposals in a worker."""

    global _REGISTERED_SOURCE_FACE_KEY, _CACHED_SOURCE_BVH_SIGNATURE, _CACHED_SOURCE_BVH
    key = _face_array_key(faces)
    if key != _REGISTERED_SOURCE_FACE_KEY:
        _REGISTERED_SOURCE_FACE_KEY = key
        _CACHED_SOURCE_BVH_SIGNATURE = None
        _CACHED_SOURCE_BVH = None


def _clear_real_source_bvh_cache() -> None:
    global _REGISTERED_SOURCE_FACE_KEY, _CACHED_SOURCE_BVH_SIGNATURE, _CACHED_SOURCE_BVH
    _REGISTERED_SOURCE_FACE_KEY = None
    _CACHED_SOURCE_BVH_SIGNATURE = None
    _CACHED_SOURCE_BVH = None


def _cached_fcl_geometry(manager: Any, mesh: trimesh.Trimesh) -> Any:
    global _CACHED_SOURCE_BVH_SIGNATURE, _CACHED_SOURCE_BVH
    key = _face_array_key(mesh.faces)
    if key != _REGISTERED_SOURCE_FACE_KEY:
        return _ORIGINAL_FCL_GEOMETRY_BUILDER(manager, mesh)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    signature = (
        key,
        tuple(int(value) for value in vertices.shape),
        tuple(float(value) for value in vertices[0]),
        tuple(float(value) for value in vertices[-1]),
    )
    if signature != _CACHED_SOURCE_BVH_SIGNATURE or _CACHED_SOURCE_BVH is None:
        # Source triangles, rather than a semantic convex proxy, remain the
        # authority.  This skips Trimesh's expensive full-mesh convexity test
        # and preserves the resulting FCL BVH for all 15 cells of one object.
        _CACHED_SOURCE_BVH = trimesh.collision.mesh_to_BVH(mesh)
        _CACHED_SOURCE_BVH_SIGNATURE = signature
    return _CACHED_SOURCE_BVH


trimesh.collision.CollisionManager._get_fcl_obj = _cached_fcl_geometry


@dataclass(slots=True)
class SceneEntity:
    object_id: str
    role: str
    static: bool
    position: np.ndarray
    quaternion: tuple[float, float, float, float]
    stable_quaternion: tuple[float, float, float, float]
    surface_vertices: np.ndarray
    surface_faces: np.ndarray
    proxy_vertices: np.ndarray
    proxy_faces: np.ndarray
    collision_parts: tuple[tuple[np.ndarray, np.ndarray], ...]
    inventory: v2_composition.InventoryRow
    materialized: v2_composition.MaterializedAsset
    primitive: PrimitiveInstance | None = None
    stable_provenance: str = "static_analytic_identity"
    provider: dict[str, Any] | None = None
    cavity: dict[str, Any] | None = None
    scale_index: int = PILOT_SCALE_INDEX
    scale_m_override: float | None = None

    @property
    def scale(self) -> float:
        return self.scale_m_override if self.scale_m_override is not None else float(v2_composition.SCALE_BINS[self.scale_index])

    def source_world(self) -> np.ndarray:
        return (
            self.surface_vertices * self.scale @ rotation_matrix(self.quaternion).T
            + self.position
        )

    def proxy_world(self) -> np.ndarray:
        return (
            self.proxy_vertices * self.scale @ rotation_matrix(self.quaternion).T
            + self.position
        )

    def v2_scene_object(self) -> v2_composition.SceneObject:
        return v2_composition.SceneObject(
            object_id=self.object_id,
            role=self.role,
            inventory=self.inventory,
            materialized=self.materialized,
            scale_index=self.scale_index,
            scale_m_override=self.scale_m_override,
            position=self.position,
            quaternion=self.quaternion,
            stable_quaternion=self.stable_quaternion,
            stable_witness=None,
            provider_witness=self.provider,
            cavity_witness=self.cavity,
        )


@dataclass(slots=True)
class SceneProposal:
    interaction: str
    item_id: str
    sample_index: int
    attempt: int
    seed: int
    entities: list[SceneEntity]
    analytic_static_contacts: dict[tuple[int, int], str] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)


def _primitive_inventory(instance: PrimitiveInstance) -> v2_composition.InventoryRow:
    digest = hashlib.sha256(
        (instance.kind + repr(sorted(instance.parameters.items()))).encode("utf-8")
    ).hexdigest()
    return v2_composition.InventoryRow(
        item_id=f"primitive_{digest}",
        asset_id=f"primitive_asset_{digest}",
        surface_id=f"primitive_surface_{digest}",
        record={"source": "comob_v3_analytic_primitive_v1"},
    )


def _primitive_entity(
    object_id: str,
    role: str,
    primitive: PrimitiveInstance,
    *,
    position: Iterable[float] = (0.0, 0.0, 0.0),
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> SceneEntity:
    surface_vertices = np.ascontiguousarray(
        primitive.render_mesh.vertices / PILOT_SCALE_M, dtype=np.float64
    )
    surface_faces = np.ascontiguousarray(primitive.render_mesh.faces, dtype=np.int64)
    proxy = v2_composition.ProxyMesh(surface_vertices, surface_faces)
    materialized = v2_composition.MaterializedAsset(
        proxy,
        surface_vertices,
        surface_faces,
        v2_composition._exact_bounds_vertices(surface_vertices),
    )
    collision_parts = tuple(
        (
            np.ascontiguousarray(part.vertices / PILOT_SCALE_M, dtype=np.float64),
            np.ascontiguousarray(part.faces, dtype=np.int64),
        )
        for part in primitive.collision_parts
    )
    top_provider = (
        provider_witness(primitive.tag.top_patch.polygon_xyz)
        if primitive.tag.top_patch is not None
        else None
    )
    cavity = (
        cavity_witness(
            primitive.tag.aperture,
            source_bounds_physical=primitive.render_mesh.bounds,
        )
        if primitive.tag.aperture is not None
        else None
    )
    inventory = _primitive_inventory(primitive)
    return SceneEntity(
        object_id,
        role,
        True,
        np.asarray(tuple(position), dtype=np.float64),
        quaternion,
        quaternion,
        surface_vertices,
        surface_faces,
        surface_vertices,
        surface_faces,
        collision_parts,
        inventory,
        materialized,
        primitive,
        provider=top_provider,
        cavity=cavity,
    )


def _real_entity(
    object_id: str,
    role: str,
    row: v2_composition.InventoryRow,
    materialized: v2_composition.MaterializedAsset,
    *,
    quaternion: tuple[float, float, float, float],
    stable: tuple[float, float, float, float],
    stable_provenance: str,
) -> SceneEntity:
    _register_real_source_bvh(materialized.surface_faces)
    if materialized.collision_parts is None:
        raise ContractError("source_collision_decomposition_required")
    return SceneEntity(
        object_id,
        role,
        False,
        np.zeros(3, dtype=np.float64),
        quaternion,
        stable,
        materialized.surface_vertices,
        materialized.surface_faces,
        materialized.proxy.vertices,
        materialized.proxy.faces,
        materialized.collision_parts,
        row,
        materialized,
        None,
        stable_provenance,
    )


def _axis_quaternion(axis: int, angle: float) -> tuple[float, float, float, float]:
    result = [math.cos(angle / 2.0), 0.0, 0.0, 0.0]
    result[axis + 1] = math.sin(angle / 2.0)
    return tuple(result)  # type: ignore[return-value]


def _ground(entity: SceneEntity) -> None:
    minimum, _ = rotated_bounds(
        entity.materialized.bounds_vertices
        if entity.materialized.bounds_vertices is not None
        else entity.surface_vertices,
        entity.scale,
        entity.quaternion,
    )
    entity.position[2] = -float(minimum[2])


def _physical_rotated_bounds(entity: SceneEntity) -> tuple[np.ndarray, np.ndarray]:
    minimum, maximum = rotated_bounds(
        entity.materialized.bounds_vertices
        if entity.materialized.bounds_vertices is not None
        else entity.surface_vertices,
        entity.scale,
        entity.quaternion,
    )
    return entity.position + minimum, entity.position + maximum


def _object_condition_bounds(entity: SceneEntity) -> ObjectBounds:
    minimum, maximum = rotated_bounds(
        entity.materialized.bounds_vertices
        if entity.materialized.bounds_vertices is not None
        else entity.surface_vertices,
        entity.scale,
        entity.quaternion,
    )
    return ObjectBounds(tuple(minimum), tuple(maximum))


def _use_orientation_aligned_bounds_proxy(entity: SceneEntity) -> None:
    """Use the exact rotated source AABB as a low-chatter convex proxy.

    The eight proxy corners bind to the source extrema in the proposal's
    initial orientation.  This is used only where a stable flat contact is
    required (stack/touch); source triangles remain the final gate authority.
    """

    rotation = rotation_matrix(entity.quaternion)
    rotated = entity.surface_vertices * entity.scale @ rotation.T
    minimum = np.min(rotated, axis=0)
    maximum = np.max(rotated, axis=0)
    center = 0.5 * (minimum + maximum)
    extents = maximum - minimum
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center)
    local_vertices = np.ascontiguousarray(box.vertices @ rotation / entity.scale)
    entity.collision_parts = (
        (local_vertices, np.ascontiguousarray(box.faces, dtype=np.int64)),
    )


def _gravity_fall_direction_xy(entity: SceneEntity) -> np.ndarray:
    vertices, faces = entity.collision_parts[0]
    hull = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
        validate=False,
    )
    rotation = rotation_matrix(entity.quaternion)
    world_relative = vertices * entity.scale @ rotation.T
    minimum_z = float(np.min(world_relative[:, 2]))
    tolerance = max(1e-6, 0.002 * float(np.ptp(world_relative, axis=0).max()))
    support_center = np.mean(
        world_relative[world_relative[:, 2] <= minimum_z + tolerance, :2], axis=0
    )
    center_mass = hull.center_mass * entity.scale @ rotation.T
    direction = center_mass[:2] - support_center
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        # The imposed inclination is along world +X; exact symmetry can make
        # the finite support sample cancel even though removal still tips it.
        return np.asarray((1.0, 0.0))
    return direction / length


def _primitive_object_ratio(seed: int, interaction: str) -> float:
    """Sample a scale ratio symmetrically in log space inside the strict gate."""

    fraction = (hash_u64(seed, interaction, "primitive-object-ratio-v1") + 0.5) / 2**64
    limit = math.log(1.9)
    return float(math.exp((2.0 * fraction - 1.0) * limit))


def _containing_object_aperture_ratio(
    *,
    base_seed: int,
    item_id: str,
    sample_index: int,
    attempt: int,
) -> tuple[str, float]:
    """Stratify payload horizontal diameter / aperture diameter by cell."""

    stratum_index = int(
        hash_u64(
            base_seed,
            item_id,
            sample_index,
            "containing-aperture-ratio-stratum-v1",
        )
        % len(CONTAINMENT_RATIO_STRATA)
    )
    name, low, high = CONTAINMENT_RATIO_STRATA[stratum_index]
    fraction = (
        hash_u64(
            base_seed,
            item_id,
            sample_index,
            attempt,
            "containing-aperture-ratio-value-v1",
        )
        + 0.5
    ) / 2**64
    return name, float(low + (high - low) * fraction)


def _lean_angle_degrees(seed: int, reference_kind: str | None = None) -> float:
    """Choose a low-energy lean angle conditioned on the support profile."""

    fraction = hash_u64(seed, "lean-angle") / 2**64
    if reference_kind in {"cone", "cylinder", "cup", "open_bin", "torus"}:
        low, high = INCLINED_DEGREES_MIN + 1.5, 19.0
    elif reference_kind in {"box", "sphere"}:
        low, high = 26.0, 32.0
    elif reference_kind == "poly_bin":
        low, high = 20.0, 30.0
    elif reference_kind == "tube":
        low, high = 16.0, 28.0
    elif reference_kind is not None:
        # Plank, wedge, and bowl need the full excitation range: their useful
        # contact height varies more than the other analytic profiles.
        low, high = 12.5, 32.5
    else:
        # Compatibility for direct callers which do not have a reference kind.
        low, high = 12.5, 32.5
    return float(low + (high - low) * fraction)


def _leaning_gap_m(seed: int, reference_kind: str) -> float:
    """Pre-align curved references more closely to avoid a high-energy impact."""

    fraction = hash_u64(seed, reference_kind, "lean-gap-u7") / 2**64
    maximum = 0.00025 if reference_kind in {"cone", "sphere", "torus", "bowl"} else 0.00040
    return float(0.00005 + (maximum - 0.00005) * fraction)


def _cell_preferred_kind(
    kinds: tuple[str, ...],
    *,
    base_seed: int,
    item_id: str,
    interaction: str,
    sample_index: int,
    attempt: int,
    primary_attempts: int,
) -> str:
    """Keep a cell's deterministically sampled kind long enough to avoid yield bias."""

    preferred = int(
        hash_u64(
            base_seed,
            item_id,
            interaction,
            sample_index,
            "cell-preferred-primitive-kind-v1",
        )
        % len(kinds)
    )
    if attempt < primary_attempts:
        return kinds[preferred]
    fallback = 1 + (attempt - primary_attempts) // 4
    return kinds[(preferred + fallback) % len(kinds)]


def _condition_bidirectional_scale(
    primitive: PrimitiveInstance,
    bounds: ObjectBounds,
    *,
    seed: int,
    interaction: str,
) -> tuple[PrimitiveInstance, float]:
    target = _primitive_object_ratio(seed, interaction)
    factor = target * bounds.maximum_extent / primitive.bounds.maximum_extent
    result = rescale_primitive(primitive, factor, conditioned_ratio=target)
    actual = result.bounds.maximum_extent / bounds.maximum_extent
    if not 0.5 < actual < 2.0:
        raise ContractError(f"proposal/size_ratio:conditioned_ratio={actual:.9g}")
    return result, actual


def _primitive_ring_layout(
    primitive: PrimitiveInstance,
    primitive_count: int,
) -> tuple[float, tuple[float, ...]]:
    """Return a regular, source-mesh tangent ring for one repeated primitive."""

    angles = tuple(2.0 * math.pi * index / primitive_count for index in range(primitive_count))
    yaws = tuple(
        angle + math.pi / 2.0 if primitive.kind == "wedge" else angle
        for angle in angles
    )
    directions = tuple(np.asarray((math.cos(angle), math.sin(angle))) for angle in angles)
    world_xy: list[np.ndarray] = []
    for yaw in yaws:
        rotation = rotation_matrix(_axis_quaternion(2, yaw))
        world_xy.append(np.asarray(primitive.render_mesh.vertices)[:, :3] @ rotation.T[:, :2])
    chord = directions[1] - directions[0]
    chord_length = float(np.linalg.norm(chord))
    if chord_length <= 1e-12:
        raise ContractError("proposal/conditional_infeasible:pile_ring_degenerate")
    unit = chord / chord_length
    support_first = float(np.max(world_xy[0] @ unit))
    support_second = float(np.max(world_xy[1] @ -unit))
    source_gap = 0.00005
    radius = (support_first + support_second + source_gap) / chord_length
    if not math.isfinite(radius) or radius <= 0.0:
        raise ContractError("proposal/conditional_infeasible:pile_ring_radius")
    return float(radius), yaws


def _piled_member_kinds(
    *,
    base_seed: int,
    item_id: str,
    sample_index: int,
    attempt: int,
    primitive_count: int,
) -> tuple[str, ...]:
    """Choose a deterministic single- or mixed-kind pile ring."""

    primary = _cell_preferred_kind(
        PILED_KINDS,
        base_seed=base_seed,
        item_id=item_id,
        interaction="piled",
        sample_index=sample_index,
        attempt=attempt,
        primary_attempts=12,
    )
    mixed = (
        hash_u64(base_seed, item_id, sample_index, "piled-mixed-ring-v2") % 2
        == 0
    )
    if not mixed or primitive_count < 2:
        return (primary,) * primitive_count
    candidates = _PILED_MIXED_SIGNATURES[(primitive_count, primary)]
    if not candidates:
        raise ContractError("proposal/conditional_infeasible:pile_mixed_kind_pool")
    return candidates[
        hash_u64(
            base_seed,
            item_id,
            sample_index,
            attempt,
            "piled-mixed-kind-signature-v3-u10",
        )
        % len(candidates)
    ]


def _piled_effective_support_fraction(kind: str) -> float:
    """Height of the widest inward support, as a fraction of total height."""

    if kind in {"cylinder", "tube", "box"}:
        return 1.0
    if kind in _PILED_TAPERED_KINDS:
        return 0.5
    raise ContractError(
        f"proposal/conditional_infeasible:unknown_pile_support_profile:{kind}"
    )


def proposal_primitive_kinds(
    row: v2_composition.InventoryRow,
    *,
    interaction: str,
    sample_index: int,
    attempt: int,
    base_seed: int,
) -> tuple[str, ...]:
    """Return the deterministic primitive kind signature before geometry build."""

    if interaction == "stacking":
        kinds = ("box", "plank", "cylinder")
        return (
            _cell_preferred_kind(
                kinds,
                base_seed=base_seed,
                item_id=row.item_id,
                interaction=interaction,
                sample_index=sample_index,
                attempt=attempt,
                primary_attempts=CELL_PRIMARY_KIND_ATTEMPTS,
            ),
        )
    if interaction == "leaning":
        return (
            _cell_preferred_kind(
                LEANING_KINDS,
                base_seed=base_seed,
                item_id=row.item_id,
                interaction=interaction,
                sample_index=sample_index,
                attempt=attempt,
                primary_attempts=CELL_PRIMARY_KIND_ATTEMPTS,
            ),
        )
    if interaction == "touching":
        return (
            _cell_preferred_kind(
                CATALOG,
                base_seed=base_seed,
                item_id=row.item_id,
                interaction=interaction,
                sample_index=sample_index,
                attempt=attempt,
                primary_attempts=CELL_PRIMARY_KIND_ATTEMPTS,
            ),
        )
    if interaction == "containing":
        kinds = ("cup", "open_bin", "poly_bin", "tube", "bowl")
        return (
            _cell_preferred_kind(
                kinds,
                base_seed=base_seed,
                item_id=row.item_id,
                interaction=interaction,
                sample_index=sample_index,
                attempt=attempt,
                primary_attempts=CELL_PRIMARY_KIND_ATTEMPTS,
            ),
        )
    if interaction == "piled":
        return _piled_member_kinds(
            base_seed=base_seed,
            item_id=row.item_id,
            sample_index=sample_index,
            attempt=attempt,
            primitive_count=2 + sample_index,
        )
    raise ContractError("proposal/conditional_infeasible:unknown_interaction")


def _mixed_primitive_ring_layout(
    primitives: tuple[PrimitiveInstance, ...],
    *,
    minimum_height_m: float = 0.0,
) -> tuple[tuple[PrimitiveInstance, ...], tuple[float, ...], tuple[float, ...]]:
    """Place a heterogeneous ring using pairwise convex support distances."""

    primitive_count = len(primitives)
    if primitive_count < 2:
        raise ContractError("proposal/conditional_infeasible:pile_ring_degenerate")
    angles = tuple(
        2.0 * math.pi * index / primitive_count for index in range(primitive_count)
    )
    yaws = tuple(
        angle + math.pi / 2.0 if primitive.kind == "wedge" else angle
        for primitive, angle in zip(primitives, angles, strict=True)
    )
    directions = tuple(
        np.asarray((math.cos(angle), math.sin(angle)), dtype=np.float64)
        for angle in angles
    )

    if any(primitive.kind not in PILED_MIXED_KINDS for primitive in primitives):
        raise ContractError("proposal/conditional_infeasible:unsafe_mixed_ring_profile")
    if any(
        primitives[index].kind in _PILED_TAPERED_KINDS
        and primitives[(index + 1) % primitive_count].kind in _PILED_TAPERED_KINDS
        for index in range(primitive_count)
    ):
        raise ContractError(
            "proposal/conditional_infeasible:mixed_ring_support_height_disjoint"
        )

    supports: list[float] = []
    for index, (primitive, yaw) in enumerate(zip(primitives, yaws, strict=True)):
        rotation = rotation_matrix(_axis_quaternion(2, yaw))
        world_xy = np.asarray(primitive.render_mesh.vertices)[:, :3] @ rotation.T[:, :2]
        previous = (index - 1) % primitive_count
        following = (index + 1) % primitive_count
        toward_previous = directions[previous] - directions[index]
        toward_following = directions[following] - directions[index]
        toward_previous /= np.linalg.norm(toward_previous)
        toward_following /= np.linalg.norm(toward_following)
        left = float(np.max(world_xy @ toward_previous))
        right = float(np.max(world_xy @ toward_following))
        if min(left, right) <= 1e-12:
            raise ContractError("proposal/conditional_infeasible:pile_ring_support")
        if abs(left - right) > 1e-8 * max(left, right):
            raise ContractError("proposal/conditional_infeasible:pile_ring_asymmetric")
        supports.append(0.5 * (left + right))

    target_support = float(np.median(np.asarray(supports, dtype=np.float64)))
    neighbor_offset = math.pi / 2.0 - math.pi / primitive_count
    radial_normalized_rows: list[PrimitiveInstance] = []
    for primitive, support in zip(primitives, supports, strict=True):
        extents = np.ptp(primitive.render_mesh.bounds, axis=0)
        if primitive_count == 2:
            sx = sy = target_support / support
        elif primitive.kind in {"cylinder", "tube", "cone"}:
            sx = sy = target_support / support
        elif primitive.kind == "sphere":
            sx = target_support / (0.5 * float(extents[0]))
            sy = target_support / (0.5 * float(extents[1]))
        elif primitive.kind == "box":
            sx = (
                target_support * math.cos(neighbor_offset)
                / (0.5 * float(extents[0]))
            )
            sy = (
                target_support * math.sin(neighbor_offset)
                / (0.5 * float(extents[1]))
            )
        elif primitive.kind == "wedge":
            sx = (
                target_support * math.sin(neighbor_offset)
                / (0.5 * float(extents[0]))
            )
            sy = (
                target_support * math.cos(neighbor_offset)
                / (0.5 * float(extents[1]))
            )
        else:  # guarded above; keep failures explicit if the pool changes.
            raise ContractError(
                "proposal/conditional_infeasible:unsafe_mixed_ring_profile"
            )
        radial_normalized_rows.append(
            rescale_piled_primitive(
                primitive,
                scale_xyz=(float(sx), float(sy), 1.0),
            )
        )
    radial_normalized = tuple(radial_normalized_rows)

    # The local transforms above make each convex support point lie on the
    # neighbor chord at exactly target_support.  Verify that closed-form
    # contract against source vertices without constructing an FCL manager.
    for index, (primitive, yaw) in enumerate(
        zip(radial_normalized, yaws, strict=True)
    ):
        rotation = rotation_matrix(_axis_quaternion(2, yaw))
        world_xy = np.asarray(primitive.render_mesh.vertices)[:, :3] @ rotation.T[:, :2]
        following = (index + 1) % primitive_count
        direction = directions[following] - directions[index]
        direction /= np.linalg.norm(direction)
        actual = float(np.max(world_xy @ direction))
        if not math.isclose(actual, target_support, rel_tol=0.0, abs_tol=2e-9):
            raise ContractError(
                "proposal/conditional_infeasible:pile_ring_support_normalization"
            )

    heights = tuple(
        float(np.ptp(primitive.render_mesh.bounds[:, 2]))
        for primitive in radial_normalized
    )
    effective_heights = tuple(
        height * _piled_effective_support_fraction(primitive.kind)
        for primitive, height in zip(radial_normalized, heights, strict=True)
    )
    target_effective_height = max(
        float(np.median(np.asarray(effective_heights, dtype=np.float64))),
        float(minimum_height_m),
    )
    normalized = tuple(
        rescale_piled_primitive(
            primitive,
            scale_xyz=(
                1.0,
                1.0,
                target_effective_height / effective_height,
            ),
        )
        for primitive, effective_height in zip(
            radial_normalized, effective_heights, strict=True
        )
    )
    chord_length = float(np.linalg.norm(directions[1] - directions[0]))
    source_gap = 0.00005
    initial_radius = (2.0 * target_support + source_gap) / chord_length
    if not math.isfinite(initial_radius) or initial_radius <= 0.0:
        raise ContractError("proposal/conditional_infeasible:pile_ring_radius")

    # Every adjacent pair includes at least one full-height support profile.
    # The pairwise convex support distance is therefore exactly twice the
    # normalized support, while cone/wedge/sphere retain their tapered shape.
    radii = (float(initial_radius),) * primitive_count
    return normalized, radii, yaws


def _real_orientation(
    row: v2_composition.InventoryRow,
    materialized: v2_composition.MaterializedAsset,
    *,
    interaction: str,
    proposal_seed: int,
    leaning_reference_kind: str | None = None,
) -> tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    str,
]:
    witnesses = row.record.get("stable_standing", {}).get("witnesses", ())
    stable_choice = int(
        hash_u64(proposal_seed, "stable-pose-candidate") % (len(witnesses) + 1)
    )
    stable, provenance = stable_quaternion(
        row,
        materialized,
        witness_index=stable_choice if stable_choice < len(witnesses) else None,
    )
    yaw = 2.0 * math.pi * (hash_u64(proposal_seed, "yaw") / 2**64)
    yaw_quaternion = _axis_quaternion(2, yaw)
    stable_world = quaternion_multiply(yaw_quaternion, stable)
    if interaction in {"containing", "piled"}:
        return uniform_quaternion(proposal_seed, interaction, "full-so3"), stable_world, provenance
    if interaction == "leaning":
        extents = np.ptp(materialized.surface_vertices, axis=0)
        longest_axis = int(np.argmax(extents))
        vertical = (
            _axis_quaternion(1, -math.pi / 2.0)
            if longest_axis == 0
            else _axis_quaternion(0, math.pi / 2.0)
            if longest_axis == 1
            else (1.0, 0.0, 0.0, 0.0)
        )
        angle = math.radians(
            _lean_angle_degrees(proposal_seed, leaning_reference_kind)
        )
        upright = quaternion_multiply(yaw_quaternion, vertical)
        return quaternion_multiply(_axis_quaternion(1, angle), upright), stable_world, provenance
    return stable_world, stable_world, provenance


def build_proposal(
    row: v2_composition.InventoryRow,
    materialized: v2_composition.MaterializedAsset,
    *,
    interaction: str,
    sample_index: int,
    attempt: int,
    base_seed: int = 20_260_819,
    region_interactions: bool = False,
    object_scale_m: float = PILOT_SCALE_M,
    size_jitter: float = .1,
    maximum_size_ratio: float = 1.5,
) -> SceneProposal:
    if interaction not in INTERACTIONS:
        raise ContractError("proposal/conditional_infeasible:unknown_interaction")
    if not 0 <= sample_index < 3 or attempt < 0:
        raise ContractError("proposal/conditional_infeasible:invalid_cell_index")
    seed = scene_seed(base_seed, row.item_id, interaction, sample_index, attempt)
    rng = np.random.default_rng(seed)
    planned_kinds = proposal_primitive_kinds(
        row,
        interaction=interaction,
        sample_index=sample_index,
        attempt=attempt,
        base_seed=base_seed,
    )
    orientation, stable, stable_provenance = _real_orientation(
        row,
        materialized,
        interaction=interaction,
        proposal_seed=seed,
        leaning_reference_kind=(planned_kinds[0] if interaction == "leaning" else None),
    )
    real_id = "obj_01" if interaction != "piled" else f"obj_{2 + sample_index:02d}"
    real = _real_entity(
        real_id,
        "payload" if interaction == "containing" else "subject" if interaction == "leaning" else "member",
        row,
        materialized,
        quaternion=orientation,
        stable=stable,
        stable_provenance=stable_provenance,
    )
    scale_values = [float(value) for value in v2_composition.SCALE_BINS]
    if object_scale_m not in scale_values and region_interactions != 'regions-v4':
        raise ContractError('invalid_primitive_object_scale_bin')
    real.scale_index = scale_values.index(object_scale_m) if object_scale_m in scale_values else PILOT_SCALE_INDEX
    if region_interactions == 'regions-v4':
        low,high=rotated_bounds(real.surface_vertices,real.scale,real.quaternion)
        target=float(object_scale_m*rng.uniform(1-size_jitter,1+size_jitter))
        real.scale_m_override=real.scale*target/float(max(high-low))
    bounds = _object_condition_bounds(real)
    analytic_contacts: dict[tuple[int, int], str] = {}
    parameters: dict[str, Any] = {
        "conditioning_bounds_m": bounds.as_json(),
        "orientation_mode": "uniform_so3" if interaction in {"containing", "piled"} else "stable_pose",
        "stable_pose_provenance": stable_provenance,
    }

    if interaction == "stacking":
        kind = planned_kinds[0]
        primitive = generate_primitive(kind, rng, object_bounds=bounds, interaction="stacking")
        primitive, sampled_ratio = _condition_bidirectional_scale(
            primitive, bounds, seed=seed, interaction=interaction
        )
        base = _primitive_entity("obj_00", "provider", primitive)
        top = float(primitive.render_mesh.bounds[1, 2])
        minimum, maximum = rotated_bounds(real.surface_vertices, real.scale, real.quaternion)
        jitter = rng.uniform(-0.08, 0.08, 2) * np.minimum(
            np.ptp(np.asarray(primitive.tag.top_patch.polygon_xyz), axis=0)[:2],
            bounds.extents[:2],
        )
        real.position[:2] = jitter - 0.5 * (minimum[:2] + maximum[:2])
        gap = float(rng.uniform(0.001, 0.003))
        real.position[2] = top - minimum[2] + gap
        entities = [base, real]
        parameters.update({"primitive_kind": kind, "drop_gap_m": gap, "top_xy_jitter_m": jitter.tolist(), "sampled_primitive_object_extent_ratio": sampled_ratio})
    elif interaction == "leaning":
        kind = planned_kinds[0]
        primitive = generate_primitive(kind, rng, object_bounds=bounds, interaction="leaning")
        primitive, sampled_ratio = _condition_bidirectional_scale(
            primitive, bounds, seed=seed, interaction=interaction
        )
        fall_direction = _gravity_fall_direction_xy(real)
        fall_angle = math.atan2(float(fall_direction[1]), float(fall_direction[0]))
        reference_yaw = fall_angle + math.pi / 2.0 if kind == "wedge" else fall_angle
        reference = _primitive_entity(
            "obj_00",
            "reference",
            primitive,
            quaternion=_axis_quaternion(2, reference_yaw),
        )
        _ground(real)
        rotated_source = real.surface_vertices * real.scale @ rotation_matrix(real.quaternion).T
        maximum_projection = float(np.max(rotated_source[:, :2] @ fall_direction))
        reference_world = reference.source_world()
        minimum_reference_projection = float(
            np.min(reference_world[:, :2] @ fall_direction)
        )
        tangent = np.asarray((-fall_direction[1], fall_direction[0]))
        reference_tangent_center = 0.5 * (
            float(np.min(reference_world[:, :2] @ tangent))
            + float(np.max(reference_world[:, :2] @ tangent))
        )
        object_tangent_center = 0.5 * (
            float(np.min(rotated_source[:, :2] @ tangent))
            + float(np.max(rotated_source[:, :2] @ tangent))
        )
        gap = _leaning_gap_m(seed, kind)
        real.position[:2] = (
            fall_direction * (minimum_reference_projection - gap - maximum_projection)
            + tangent * (reference_tangent_center - object_tangent_center)
        )
        entities = [reference, real]
        parameters.update(
            {
                "primitive_kind": kind,
                "initial_lateral_gap_m": gap,
                "gravity_fall_direction_xy": fall_direction.tolist(),
                "reference_yaw_radians": reference_yaw,
                "initial_lean_tilt_degrees": _lean_angle_degrees(seed, kind),
                "lean_contact_profile": "u7_kind_conditioned_low_energy",
                "sampled_primitive_object_extent_ratio": sampled_ratio,
            }
        )
    elif interaction == "touching":
        kind = planned_kinds[0]
        primitive = generate_primitive(kind, rng, object_bounds=bounds, interaction="touching")
        primitive, sampled_ratio = _condition_bidirectional_scale(
            primitive, bounds, seed=seed, interaction=interaction
        )
        partner = _primitive_entity("obj_00", "member", primitive)
        _ground(real)
        _, partner_maximum = _physical_rotated_bounds(partner)
        real_minimum, _ = rotated_bounds(real.surface_vertices, real.scale, real.quaternion)
        gap = float(rng.uniform(0.0002, 0.0008))
        real.position[0] = partner_maximum[0] - real_minimum[0] + gap
        entities = [partner, real]
        parameters.update({"primitive_kind": kind, "initial_lateral_gap_m": gap, "sampled_primitive_object_extent_ratio": sampled_ratio})
    elif interaction == "containing":
        kind = planned_kinds[0]
        primitive = generate_primitive(kind, rng, object_bounds=bounds, interaction="containing")
        if primitive.tag.aperture is None or primitive.tag.aperture.floor_raise_m <= 0.0:
            raise ContractError("proposal/conditional_infeasible:container_has_ground_only_floor")
        ratio_stratum, target_object_aperture_ratio = _containing_object_aperture_ratio(
            base_seed=base_seed,
            item_id=row.item_id,
            sample_index=sample_index,
            attempt=attempt,
        )
        payload_xy_radius = 0.5 * float(np.linalg.norm(bounds.extents[:2]))
        initial_ratio = payload_xy_radius / primitive.tag.aperture.inradius_m
        primitive = rescale_container_aperture_xy(
            primitive,
            initial_ratio / target_object_aperture_ratio,
            conditioned_object_aperture_ratio=target_object_aperture_ratio,
        )
        container = _primitive_entity("obj_00", "container", primitive)
        minimum, maximum = rotated_bounds(real.surface_vertices, real.scale, real.quaternion)
        aperture = primitive.tag.aperture
        assert aperture is not None
        actual_object_aperture_ratio = payload_xy_radius / aperture.inradius_m
        gap = float(rng.uniform(0.001, 0.003))
        offset_radius = float(
            rng.uniform(0.0, 0.10 if ratio_stratum == "roomy" else 0.18)
            * aperture.inradius_m
        )
        offset_angle = float(rng.uniform(0.0, 2.0 * math.pi))
        xy_offset = offset_radius * np.asarray(
            (math.cos(offset_angle), math.sin(offset_angle)), dtype=np.float64
        )
        real.position[:2] = xy_offset - 0.5 * (minimum[:2] + maximum[:2])
        release_mode = "floor" if ratio_stratum == "roomy" else "rim_drop"
        release_surface = (
            aperture.floor_raise_m if release_mode == "floor" else aperture.rim_height_m
        )
        real.position[2] = release_surface - minimum[2] + gap
        entities = [container, real]
        parameters.update(
            {
                "primitive_kind": kind,
                "drop_gap_m": gap,
                "floor_raise_m": aperture.floor_raise_m,
                "effective_depth_m": aperture.effective_depth_m,
                "object_aperture_ratio_definition": "payload_rotated_aabb_xy_diagonal/aperture_inradius_diameter",
                "object_aperture_ratio_stratum": ratio_stratum,
                "target_object_aperture_ratio": target_object_aperture_ratio,
                "sampled_object_aperture_ratio": actual_object_aperture_ratio,
                "initial_xy_offset_m": xy_offset.tolist(),
                "release_mode": release_mode,
            }
        )
    else:
        primitive_count = 2 + sample_index
        member_kinds = planned_kinds
        primitives: tuple[PrimitiveInstance, ...]
        if len(set(member_kinds)) == 1:
            primitive = generate_primitive(
                member_kinds[0], rng, object_bounds=bounds, interaction="piled"
            )
            primitive, sampled_ratio = _condition_bidirectional_scale(
                primitive, bounds, seed=seed, interaction=interaction
            )
            ring_radius, member_yaws = _primitive_ring_layout(
                primitive, primitive_count
            )
            member_radii = (ring_radius,) * primitive_count
            primitives = (primitive,) * primitive_count
        else:
            sampled_ratio = _primitive_object_ratio(seed, interaction)
            generated: list[PrimitiveInstance] = []
            for member_index, member_kind in enumerate(member_kinds):
                member_seed = hash_u64(
                    seed, member_index, member_kind, "piled-member-geometry-v1"
                )
                member_rng = np.random.default_rng(member_seed)
                primitive = generate_primitive(
                    member_kind,
                    member_rng,
                    object_bounds=bounds,
                    interaction="piled",
                )
                primitive, _ = _condition_bidirectional_scale(
                    primitive, bounds, seed=seed, interaction=interaction
                )
                generated.append(primitive)
            primitives, member_radii, member_yaws = _mixed_primitive_ring_layout(
                tuple(generated),
                minimum_height_m=0.72 * float(bounds.extents[2]),
            )
            ring_radius = float(np.mean(np.asarray(member_radii)))
        entities = []
        for index, primitive in enumerate(primitives):
            angle = 2.0 * math.pi * index / primitive_count
            member = _primitive_entity(
                f"obj_{index:02d}",
                "pocket_member",
                primitive,
                position=(
                    member_radii[index] * math.cos(angle),
                    member_radii[index] * math.sin(angle),
                    0.0,
                ),
                quaternion=_axis_quaternion(2, member_yaws[index]),
            )
            entities.append(member)
        for index in range(primitive_count):
            neighbor = (index + 1) % primitive_count
            key = tuple(sorted((index, neighbor)))
            analytic_contacts[key] = "analytic_pairwise_convex_support_ring_v3_u10"
        minimum, _ = rotated_bounds(real.surface_vertices, real.scale, real.quaternion)
        gap_ceiling = float(
            np.clip(0.006 * bounds.maximum_extent, 0.0008, 0.0020)
        )
        gap = float(rng.uniform(0.0003, gap_ceiling))
        real.position[:2] = -0.5 * (
            rotated_bounds(real.surface_vertices, real.scale, real.quaternion)[0][:2]
            + rotated_bounds(real.surface_vertices, real.scale, real.quaternion)[1][:2]
        )
        release_height = max(
            float(primitive.render_mesh.bounds[1, 2]) for primitive in primitives
        )
        real.position[2] = release_height - minimum[2] + gap
        entities.append(real)
        final_member_ratios = [
            primitive.bounds.maximum_extent / bounds.maximum_extent
            for primitive in primitives
        ]
        parameters.update(
            {
                "primitive_kind": member_kinds[0],
                "primitive_kinds": list(member_kinds),
                "mixed_kind_ring": len(set(member_kinds)) > 1,
                "primitive_count": primitive_count,
                "ring_radius_m": ring_radius,
                "member_radii_m": list(member_radii),
                "drop_gap_m": gap,
                "member_yaws_radians": list(member_yaws),
                "member_heights_m": [
                    float(np.ptp(primitive.render_mesh.bounds[:, 2]))
                    for primitive in primitives
                ],
                "member_effective_support_heights_m": [
                    float(np.ptp(primitive.render_mesh.bounds[:, 2]))
                    * _piled_effective_support_fraction(primitive.kind)
                    for primitive in primitives
                ],
                "neighbor_source_gap_m": 0.00005,
                "neighbor_support_method": "pairwise_convex_support_no_fcl_v1",
                "sampled_primitive_object_extent_ratio": sampled_ratio,
                "final_primitive_object_extent_ratios": final_member_ratios,
                "layout_mode": "concave_static_pairwise_support_ring_upper_drop_v5_u10",
            }
        )

    if region_interactions:
        from comob_v2.pipeline.region_placement import POLICY, gap as policy_gap
        parameters['placement_policy'] = POLICY
        if interaction in ('stacking', 'containing', 'piled'):
            distance = policy_gap(interaction, real.scale, rng)
            minimum, _ = rotated_bounds(real.surface_vertices, real.scale, real.quaternion)
            if interaction == 'containing':
                release_height = float(entities[0].source_world()[:,2].max())
                parameters['release_mode'] = 'rim_drop'
            else:
                release_height = max(float(entity.source_world()[:,2].max()) for entity in entities if entity.static)
            real.position[2] = release_height - minimum[2] + distance
            if interaction == 'piled':
                offset = rng.uniform(-.03,.03,2)*bounds.extents[:2]
                real.position[:2] += offset
                parameters['upper_xy_jitter_m'] = offset.tolist()
            parameters['drop_gap_m'] = distance
            parameters['release_bottom_z_m'] = release_height+distance
    maximum_extents = [float(np.max(np.ptp(entity.source_world(), axis=0))) for entity in entities]
    if region_interactions == 'regions-v4':
        from comob_v2.pipeline.region_placement_v4 import POLICY
        parameters.update(placement_policy=POLICY, maximum_final_size_ratio=maximum_size_ratio,
            size_settings={'object_size_m':object_scale_m,'size_jitter_fraction':size_jitter},
            size_normalization=[{'object_id':real.object_id,'target_longest_extent_m':target,
                'uniform_mesh_scale_m':real.scale,'normalization':POLICY['normalization']}],
            initial_world_size_ratio=max(maximum_extents)/min(maximum_extents))
        if parameters['initial_world_size_ratio']>maximum_size_ratio+1e-9:
            raise ContractError('proposal/initial_comparable_size_ratio')
    if not v2_composition._strict_size_bound(maximum_extents):
        raise ContractError(f"proposal/size_ratio:extents={maximum_extents}")
    return SceneProposal(
        interaction,
        row.item_id,
        sample_index,
        attempt,
        seed,
        entities,
        analytic_contacts,
        parameters,
    )


def _expected_real_mass(entity: SceneEntity) -> float:
    row = entity.inventory.record["general_record"]["scale_rows"][PILOT_SCALE_INDEX]["mass_kg"]
    return max(1e-5, float(row["num"]) / float(row["den"]))


def _build_spec(proposal: SceneProposal, *, timestep: float):
    import mujoco

    spec = mujoco.MjSpec()
    spec.compiler.usethread = False
    spec.modelname = "comob_v3_static_scaffold"
    spec.option.timestep = timestep
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.iterations = 80
    spec.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.05],
        friction=[0.9, 0.01, 0.001],
        solref=[0.01, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
    )
    for entity_index, entity in enumerate(proposal.entities):
        body = spec.worldbody.add_body(
            name=entity.object_id,
            pos=entity.position.tolist(),
            quat=list(entity.quaternion),
        )
        if not entity.static:
            body.add_joint(
                name=f"joint_{entity.object_id}",
                type=mujoco.mjtJoint.mjJNT_FREE,
                damping=0.0,
            )
        for part_index, (vertices, faces) in enumerate(entity.collision_parts):
            v2_composition._add_collision_part(spec, body, f"collision_{entity_index:02d}_{part_index:03d}",
                vertices, faces, entity.scale, [value/255 for value in COLORS[entity_index % len(COLORS)]],
                density=0.0 if entity.static else 500.0)
    return spec


def _model_maps(model, proposal: SceneProposal):
    import mujoco

    body_ids: list[int] = []
    collision_geoms: dict[int, tuple[int, ...]] = {}
    dynamic_index = -1
    qpos_address = -1
    dof_address = -1
    for index, entity in enumerate(proposal.entities):
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity.object_id))
        if body_id < 0:
            raise ContractError("simulation/compile:missing_body")
        body_ids.append(body_id)
        collision_geoms[index] = tuple(
            geom_index
            for geom_index, geom_body in enumerate(model.geom_bodyid)
            if geom_body == body_id and model.geom_contype[geom_index]
        )
        if not entity.static:
            if dynamic_index >= 0:
                raise ContractError("simulation/compile:v3_requires_one_dynamic_object")
            dynamic_index = index
            joint_id = int(model.body_jntadr[body_id])
            qpos_address = int(model.jnt_qposadr[joint_id])
            dof_address = int(model.jnt_dofadr[joint_id])
    if dynamic_index < 0:
        raise ContractError("simulation/compile:missing_dynamic_object")
    return tuple(body_ids), collision_geoms, dynamic_index, qpos_address, dof_address


def _pair_distance(model, data, left_geoms: Iterable[int], right_geoms: Iterable[int]) -> tuple[float, np.ndarray | None]:
    import mujoco

    best = float("inf")
    best_segment: np.ndarray | None = None
    for left in left_geoms:
        for right in right_geoms:
            segment = np.zeros(6, dtype=np.float64)
            distance = float(mujoco.mj_geomDistance(model, data, left, right, 2.0, segment))
            if distance < best:
                best = distance
                best_segment = segment.copy()
    return best, best_segment


def _close_dynamic_to_static(
    model,
    data,
    *,
    static_index: int,
    dynamic_index: int,
    body_ids: tuple[int, ...],
    collision_geoms: dict[int, tuple[int, ...]],
    qpos_address: int,
    target: float = -0.000005,
) -> float:
    import mujoco

    total = 0.0
    for _ in range(32):
        mujoco.mj_forward(model, data)
        distance, _ = _pair_distance(
            model, data, collision_geoms[static_index], collision_geoms[dynamic_index]
        )
        if not math.isfinite(distance):
            raise ContractError("simulation/numerical:contact_distance_unavailable")
        if target - 0.00005 <= distance <= target + 0.00005:
            return total
        direction = data.xpos[body_ids[dynamic_index], :2] - data.xpos[body_ids[static_index], :2]
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            direction = np.asarray((1.0, 0.0)); norm = 1.0
        shift = min(0.10, abs(distance - target))
        sign = -1.0 if distance > target else 1.0
        data.qpos[qpos_address : qpos_address + 2] += sign * direction / norm * shift
        total += shift
        if total > 1.0:
            raise ContractError("simulation/numerical:contact_refinement_displacement")
    raise ContractError("simulation/numerical:contact_refinement_nonconvergent")


def _counterfactual(
    xml: str,
    final_qpos: np.ndarray,
    proposal: SceneProposal,
    *,
    reference_index: int,
    subject_index: int,
) -> CounterfactualObservation:
    import mujoco

    # Counterfactual evaluation recompiles the same MuJoCo XML used by the
    # primary rollout.  Keep its compile failures inside the same proposal
    # rejection boundary as ``spec.compile()`` above; otherwise a deterministic
    # mesh error (for example, a coplanar convex hull) escapes the worker and
    # terminates the entire production shard.
    try:
        model = mujoco.MjModel.from_xml_string(xml)
    except (ValueError, RuntimeError) as exc:
        raise ContractError(
            f"simulation/compile:{type(exc).__name__}:{exc}"
        ) from exc
    data = mujoco.MjData(model)
    body_ids, _, dynamic_index, qpos_address, dof_address = _model_maps(model, proposal)
    if dynamic_index != subject_index:
        raise ContractError("simulation/compile:lean_subject_is_not_dynamic")
    data.qpos[:] = final_qpos
    data.qvel[:] = 0.0
    model.dof_damping[dof_address : dof_address + 6] = 0.05
    reference_body = body_ids[reference_index]
    for geom_index, body_id in enumerate(model.geom_bodyid):
        if body_id == reference_body:
            model.geom_contype[geom_index] = 0
            model.geom_conaffinity[geom_index] = 0
    mujoco.mj_forward(model, data)
    initial_center_z = float(data.xipos[body_ids[subject_index], 2])
    initial_quaternion = data.qpos[qpos_address + 3 : qpos_address + 7].copy()
    ground_steps = 0
    for step in range(500):
        mujoco.mj_step(model, data)
        if step < 450:
            continue
        touching_ground = any(
            {
                int(model.geom_bodyid[data.contact[index].geom1]),
                int(model.geom_bodyid[data.contact[index].geom2]),
            }
            == {0, body_ids[subject_index]}
            for index in range(data.ncon)
        )
        ground_steps += int(touching_ground)
    return CounterfactualObservation(
        proposal.entities[reference_index].object_id,
        proposal.entities[subject_index].object_id,
        quaternion_angle_degrees(
            initial_quaternion, data.qpos[qpos_address + 3 : qpos_address + 7]
        ),
        max(0.0, initial_center_z - float(data.xipos[body_ids[subject_index], 2])),
        ground_steps / 50.0 < GROUND_FRACTION_MIN,
    )


def _containment_measurement(
    proposal: SceneProposal,
    relations: Any,
) -> dict[str, Any]:
    container = next(
        entity
        for entity in proposal.entities
        if entity.static and entity.primitive is not None and entity.primitive.tag.aperture is not None
    )
    payload = next(entity for entity in proposal.entities if not entity.static)
    aperture = container.primitive.tag.aperture
    assert aperture is not None
    vertices = (
        payload.materialized.bounds_vertices
        if payload.materialized.bounds_vertices is not None
        else payload.proxy_vertices
    )
    payload_world = (
        np.asarray(vertices, dtype=np.float64)
        * payload.scale
        @ rotation_matrix(payload.quaternion).T
        + payload.position
    )
    container_rotation = rotation_matrix(container.quaternion)
    payload_local = (payload_world - container.position) @ container_rotation
    minimum = np.min(payload_local, axis=0)
    maximum = np.max(payload_local, axis=0)
    vertical_extent = max(1e-12, float(maximum[2] - minimum[2]))
    insertion_fraction = float(
        np.clip(
            (aperture.rim_height_m - float(minimum[2])) / vertical_extent,
            0.0,
            1.0,
        )
    )
    pair = relations.pair(container.object_id, payload.object_id)
    full = pair.full_contains(container.object_id, payload.object_id)
    rim = pair.rim_held(container.object_id, payload.object_id)
    if full:
        placement = "fully_contained"
    elif rim and insertion_fraction >= 0.5:
        placement = "half_inserted"
    elif rim:
        placement = "rim_perched"
    else:
        raise ContractError("relation/containing_measurement_without_cavity_relation")
    horizontal_diagonal = float(np.linalg.norm(maximum[:2] - minimum[:2]))
    return {
        "definition": "fraction_of_final_payload_vertical_aabb_below_container_rim",
        "insertion_depth_fraction": insertion_fraction,
        "placement_bucket": placement,
        "authoritative_relation": "full_contains" if full else "rim_held",
        "final_object_aperture_ratio": horizontal_diagonal
        / (2.0 * aperture.inradius_m),
        "payload_horizontal_diagonal_m": horizontal_diagonal,
        "aperture_inradius_m": aperture.inradius_m,
        "payload_minimum_z_in_container_m": float(minimum[2]),
        "payload_maximum_z_in_container_m": float(maximum[2]),
        "rim_height_m": aperture.rim_height_m,
    }


def simulate_proposal(
    proposal: SceneProposal,
    *,
    settle_steps: int = 500,
    containing_settle_steps: int = 4_000,
    piled_settle_steps: int = 4_000,
    quiet_steps: int = 60,
    timestep_seconds: float = 0.002,
    region_interactions: bool = False,
    maximum_size_ratio: float = 1.5,
) -> dict[str, Any]:
    """Run one proposal and require the label-independent v2 classification."""

    import mujoco

    rollout_started = time.perf_counter()

    spec = _build_spec(proposal, timestep=timestep_seconds)
    try:
        xml = spec.to_xml()
        model = spec.compile()
    except (ValueError, RuntimeError) as exc:
        raise ContractError(f"simulation/compile:{type(exc).__name__}:{exc}") from exc
    data = mujoco.MjData(model)
    body_ids, collision_geoms, dynamic_index, qpos_address, dof_address = _model_maps(
        model, proposal
    )
    body_to_index = {body_id: index for index, body_id in enumerate(body_ids)}
    steps = (
        piled_settle_steps
        if proposal.interaction == "piled"
        else containing_settle_steps
        if proposal.interaction == "containing"
        else settle_steps
    )
    pair_keys = tuple(
        (left, right)
        for left in range(len(proposal.entities))
        for right in range(left + 1, len(proposal.entities))
    )
    contact_steps: Counter[tuple[int, int]] = Counter()
    lateral_steps: Counter[tuple[int, int]] = Counter()
    ground_steps = 0
    minimum_pair_distance = {key: float("inf") for key in pair_keys}
    minimum_ground_distance = float("inf")
    contact_z_sum: Counter[tuple[int, int]] = Counter()
    contact_z_count: Counter[tuple[int, int]] = Counter()
    support_force_sum: Counter[tuple[int, int]] = Counter()
    maximum_linear = 0.0
    maximum_angular = 0.0
    contact_refinement = 0.0

    if proposal.interaction in {"leaning", "touching"}:
        contact_refinement += _close_dynamic_to_static(
            model,
            data,
            static_index=0,
            dynamic_index=dynamic_index,
            body_ids=body_ids,
            collision_geoms=collision_geoms,
            qpos_address=qpos_address,
        )
    trajectory = []
    balance = None
    if region_interactions:
        if region_interactions == 'regions-v4':
            from comob_v2.pipeline.region_placement_v4 import BalanceRecorder
        else:
            from comob_v2.pipeline.region_placement import BalanceRecorder
        balance = BalanceRecorder(model, body_ids, [o.object_id for o in proposal.entities],
            [o.scale for o in proposal.entities], [o.static for o in proposal.entities], proposal.interaction)
        balance.start(data)
    max_window_translation = max_window_angle = 0.0
    for step in range(steps):
        stride = max(1,round(.1/timestep_seconds)) if balance else max(1,steps//80)
        early_frame = balance and step*timestep_seconds <= 2.0 and step % max(1,round(.02/timestep_seconds)) == 0
        if step % stride == 0 or early_frame or step == steps-quiet_steps:
            trajectory.append({"step": step, "time_seconds": float(data.time), "qpos": data.qpos.tolist()})
        if step == steps - quiet_steps:
            quiet_position = data.qpos[qpos_address:qpos_address+3].copy()
            quiet_quaternion = data.qpos[qpos_address+3:qpos_address+7].copy()
        mujoco.mj_step(model, data)
        if step < steps - quiet_steps:
            continue
        if balance and ((step-(steps-quiet_steps)) % 25 == 0 or step == steps-1):
            balance.capture(data)
        max_window_translation = max(max_window_translation, float(np.linalg.norm(
            data.qpos[qpos_address:qpos_address+3] - quiet_position)))
        max_window_angle = max(max_window_angle, v2_composition._quaternion_angle_degrees(
            data.qpos[qpos_address+3:qpos_address+7], quiet_quaternion))
        step_contacts: set[tuple[int, int]] = set()
        step_lateral: set[tuple[int, int]] = set()
        step_ground = False
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            left_body = int(model.geom_bodyid[contact.geom1])
            right_body = int(model.geom_bodyid[contact.geom2])
            left = body_to_index.get(left_body)
            right = body_to_index.get(right_body)
            if left is None and right is None:
                continue
            if left is None or right is None:
                member = right if left is None else left
                if member == dynamic_index:
                    step_ground = True
                    minimum_ground_distance = min(minimum_ground_distance, float(contact.dist))
                continue
            if left == right:
                continue
            key = tuple(sorted((left, right)))
            step_contacts.add(key)
            minimum_pair_distance[key] = min(minimum_pair_distance[key], float(contact.dist))
            contact_z_sum[key] += float(contact.pos[2]); contact_z_count[key] += 1
            normal = np.asarray(contact.frame[:3], dtype=np.float64)
            if abs(float(normal[2])) < 0.6:
                step_lateral.add(key)
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, contact_index, force)
            world_force = np.asarray(contact.frame).reshape(3, 3).T @ force[:3]
            vertical_force = float(world_force[2])
            if abs(vertical_force) > 0 and proposal.entities[left].static != proposal.entities[right].static:
                source, target = (left, right) if vertical_force > 0 else (right, left)
                if target == dynamic_index:
                    support_force_sum[(source, target)] += abs(vertical_force)
        for key in pair_keys:
            if key in proposal.analytic_static_contacts:
                step_contacts.add(key)
                step_lateral.add(key)
                minimum_pair_distance[key] = min(minimum_pair_distance[key], 0.0)
                continue
            if key in step_contacts:
                continue
            distance, segment = _pair_distance(
                model, data, collision_geoms[key[0]], collision_geoms[key[1]]
            )
            minimum_pair_distance[key] = min(minimum_pair_distance[key], distance)
            if segment is not None and distance <= v2_composition.PROXIMITY_CONTACT_TOLERANCE_M:
                step_contacts.add(key)
                midpoint = 0.5 * (segment[:3] + segment[3:])
                contact_z_sum[key] += float(midpoint[2]); contact_z_count[key] += 1
                direction = segment[3:] - segment[:3]
                length = float(np.linalg.norm(direction))
                if length <= 1e-12 or abs(float(direction[2])) / length < 0.6:
                    step_lateral.add(key)
        for key in step_contacts:
            contact_steps[key] += 1
        for key in step_lateral:
            lateral_steps[key] += 1
        ground_steps += int(step_ground)
        maximum_linear = max(
            maximum_linear, float(np.linalg.norm(data.qvel[dof_address : dof_address + 3]))
        )
        maximum_angular = max(
            maximum_angular,
            float(np.linalg.norm(data.qvel[dof_address + 3 : dof_address + 6])),
        )

    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise ContractError("simulation/numerical:nonfinite_state")
    if minimum_ground_distance < -0.001:
        raise ContractError(f"gate/penetration:ground_distance={minimum_ground_distance:.9g}")
    bad_warnings = {str(kind): int(data.warning[kind].number) for kind in
                    (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)
                    if data.warning[kind].number}
    if bad_warnings:
        raise ContractError(f"simulation_solver_warning:{bad_warnings}")
    if max_window_translation > .002 or max_window_angle > 2.0:
        raise ContractError(f"quiet_window_pose_drift:translation={max_window_translation}:angle={max_window_angle}")
    trajectory.append({"step": steps, "time_seconds": float(data.time), "qpos": data.qpos.tolist()})
    dynamic_position = data.qpos[qpos_address : qpos_address + 3].copy()
    dynamic_quaternion = tuple(
        float(value) for value in data.qpos[qpos_address + 3 : qpos_address + 7]
    )
    dynamic_entity = proposal.entities[dynamic_index]
    dynamic_entity.position[:] = dynamic_position
    dynamic_entity.quaternion = dynamic_quaternion
    rollout_seconds = time.perf_counter() - rollout_started
    gate_started = time.perf_counter()

    observations: list[ObjectObservation] = []
    for index, entity in enumerate(proposal.entities):
        if entity.static:
            ground_fraction = 1.0
            stable_drift = 0.0
            isolated_stable = True
            linear_speed = angular_speed = 0.0
            center = np.mean(entity.proxy_world(), axis=0)
            mass = 1.0
        else:
            ground_fraction = ground_steps / quiet_steps
            stable_drift = quaternion_angle_degrees(
                entity.stable_quaternion, entity.quaternion
            )
            isolated_stable = (
                ground_fraction >= GROUND_FRACTION_MIN
                and stable_drift <= 12.0
                and maximum_linear <= QUIET_LINEAR_SPEED_MAX
                and maximum_angular <= QUIET_ANGULAR_SPEED_MAX
            )
            linear_speed, angular_speed = maximum_linear, maximum_angular
            center = data.xipos[body_ids[index]].copy()
            mass = float(model.body_mass[body_ids[index]])
        witnesses = (entity.cavity,) if entity.cavity is not None else ()
        observations.append(
            ObjectObservation(
                entity.object_id,
                tuple(float(value) for value in center),
                tuple(float(value) for value in entity.position),
                entity.quaternion,
                entity.scale,
                mass,
                ground_fraction,
                isolated_stable,
                stable_drift,
                linear_speed,
                angular_speed,
                tuple(tuple(float(value) for value in row) for row in (
                    entity.materialized.surface_samples * entity.scale @ rotation_matrix(entity.quaternion).T + entity.position
                    if not entity.static and entity.materialized.surface_samples is not None else entity.proxy_world())),
                witnesses,
            )
        )

    pair_observations: list[PairObservation] = []
    for left, right in pair_keys:
        key = (left, right)
        mean_z = (
            contact_z_sum[key] / contact_z_count[key]
            if contact_z_count[key]
            else 0.5 * (observations[left].center_xyz[2] + observations[right].center_xyz[2])
        )
        pair_observations.append(
            PairObservation(
                proposal.entities[left].object_id,
                proposal.entities[right].object_id,
                contact_steps[key] / quiet_steps,
                lateral_steps[key] / quiet_steps,
                minimum_pair_distance[key] if math.isfinite(minimum_pair_distance[key]) else 1.0,
                mean_z,
                support_force_sum[(left, right)] / quiet_steps,
                support_force_sum[(right, left)] / quiet_steps,
            )
        )

    counterfactuals: tuple[CounterfactualObservation, ...] = ()
    if proposal.interaction == "leaning":
        counterfactuals = (
            _counterfactual(
                xml,
                data.qpos.copy(),
                proposal,
                reference_index=0,
                subject_index=dynamic_index,
            ),
        )
    relations = reduce_relations(observations, pair_observations, counterfactuals)
    classification = classify_relations(relations)
    if classification.rejection_code is not None:
        raise ContractError(
            f"relation/reducer_reject:{classification.rejection_code}:matches={classification.matches}:"
            f"nodes={[(row.object_id, row.ground, row.stable_ground, row.inclined) for row in relations.nodes]}:"
            f"pairs={[(row.source, row.target, row.observed_contact, row.lateral, row.support_source_to_target, row.support_target_to_source, row.lean_source_to_target, row.lean_target_to_source, row.full_contains_source_to_target, row.rim_held_source_to_target) for row in relations.pairs]}:"
            f"counterfactuals={[(row.reference, row.subject, row.orientation_change_degrees, row.center_drop_m, row.lost_ground_contact) for row in counterfactuals]}"
        )
    if classification.primary != proposal.interaction:
        raise ContractError(
            f"relation/classifier_mismatch:requested={proposal.interaction}:observed={classification.primary}"
        )

    v2_objects = [entity.v2_scene_object() for entity in proposal.entities]
    source_ground = v2_composition._source_ground_evidence(v2_objects, relations)
    stackable = (
        v2_composition._validate_stackable_regions(v2_objects)
        if proposal.interaction == "stacking" and region_interactions != 'regions-v4'
        else []
    )
    source_mesh = v2_composition._source_mesh_contact_distances(
        v2_objects,
        pair_observations,
        proposal.interaction,
        reuse_collision_managers=True,
    )
    final_extents = [float(np.max(np.ptp(entity.source_world(), axis=0))) for entity in proposal.entities]
    if region_interactions == 'regions-v4':
        ratio=max(final_extents)/min(final_extents)
        if ratio>maximum_size_ratio+1e-9:raise ContractError(f'gate/final_comparable_size_ratio:{ratio:.6g}')
        proposal.parameters['final_world_size_ratio']=ratio
    if not v2_composition._strict_size_bound(final_extents):
        raise ContractError(f"gate/size_ratio:extents={final_extents}")
    gate_population = [entity.object_id for entity in proposal.entities]
    if set(gate_population) != {row.object_id for row in observations}:
        raise ContractError("gate/population_mismatch")

    containment = (
        _containment_measurement(proposal, relations)
        if proposal.interaction == "containing"
        else None
    )
    gate_seconds = time.perf_counter() - gate_started

    return {
        "schema": "comob-v3-scene-evidence-v1",
        "balance": balance.finish() if balance else None,
        "quality_policy": "source-physics-v2",
        "pose_corrections_after_release": 0,
        "velocity_resets_after_release": 0,
        "joint_damping": 0.0,
        "quiet_window_seconds": quiet_steps * timestep_seconds,
        "quiet_window_translation_m": max_window_translation,
        "quiet_window_angle_degrees": max_window_angle,
        "trajectory": trajectory,
        "classification": classification.primary,
        "steps": steps,
        "quiet_steps": quiet_steps,
        "stage_timing_seconds": {
            "rollout": rollout_seconds,
            "gate": gate_seconds,
        },
        "containment_measurement": containment,
        "contact_refinement_m": contact_refinement,
        "maximum_linear_speed_m_s": maximum_linear,
        "maximum_angular_speed_rad_s": maximum_angular,
        "minimum_ground_distance_m": None if not math.isfinite(minimum_ground_distance) else minimum_ground_distance,
        "objects": [
            {
                "object_id": row.object_id,
                "static_exemption": proposal.entities[index].static,
                "static_exemption_provenance": (
                    "no_free_joint_analytic_ground_stable_v1"
                    if proposal.entities[index].static
                    else None
                ),
                "ground_contact_fraction": row.ground_contact_fraction,
                "isolated_stable": row.isolated_stable,
                "stable_pose_drift_degrees": row.stable_pose_drift_degrees,
                "maximum_linear_speed_m_s": row.maximum_linear_speed_m_s,
                "maximum_angular_speed_rad_s": row.maximum_angular_speed_rad_s,
            }
            for index, row in enumerate(observations)
        ],
        "pairs": [
            {
                "source": row.source,
                "target": row.target,
                "contact_fraction": row.contact_fraction,
                "lateral_contact_fraction": row.lateral_contact_fraction,
                "minimum_distance_m": row.minimum_distance_m,
                "support_force_source_to_target_n": row.support_force_source_to_target_n,
                "support_force_target_to_source_n": row.support_force_target_to_source_n,
                "analytic_static_contact": proposal.analytic_static_contacts.get((left, right)),
            }
            for (left, right), row in zip(pair_keys, pair_observations, strict=True)
        ],
        "counterfactuals": [
            {
                "reference": row.reference,
                "subject": row.subject,
                "orientation_change_degrees": row.orientation_change_degrees,
                "center_drop_m": row.center_drop_m,
                "lost_ground_contact": row.lost_ground_contact,
            }
            for row in counterfactuals
        ],
        "relations": v2_composition._relations_json(relations),
        "gates": {
            "population": gate_population,
            "population_complete": True,
            "source_ground": source_ground,
            "source_mesh": source_mesh,
            "stackable_region": stackable,
            "strict_size_extents_m": final_extents,
            "strict_size_pass": True,
        },
    }


def scene_record(proposal: SceneProposal, evidence: dict[str, Any]) -> dict[str, Any]:
    objects = []
    for entity in proposal.entities:
        objects.append(
            {
                "object_id": entity.object_id,
                "role": entity.role,
                "kind": "primitive" if entity.static else "real_object",
                "primitive_kind": None if entity.primitive is None else entity.primitive.kind,
                "item_id": entity.inventory.item_id,
                "asset_id": entity.inventory.asset_id,
                "surface_id": entity.inventory.surface_id,
                "static_scaffold": entity.static,
                "scale_m": entity.scale,
                "world_aabb_max_extent_m": float(np.max(np.ptp(entity.source_world(),axis=0))),
                "position_xyz_m": [float(value) for value in entity.position],
                "quaternion_wxyz": [float(value) for value in entity.quaternion],
                "primitive": None if entity.primitive is None else entity.primitive.as_json(),
            }
        )
    core = {
        "schema": "comob-v3-pilot-scene-v1",
        "base_item_id": proposal.item_id,
        "interaction": proposal.interaction,
        "sample_index": proposal.sample_index,
        "accepted_attempt": proposal.attempt,
        "proposal_seed": proposal.seed,
        "proposal_parameters": proposal.parameters,
        "objects": objects,
        "evidence": evidence,
    }
    canonical = canonical_dumps(core)
    core["scene_id"] = "v3_" + hashlib.sha256(canonical).hexdigest()
    return core


def export_scene_glb(record: dict[str, Any], proposal: SceneProposal) -> bytes:
    scene = trimesh.Scene()
    for index, (object_record, entity) in enumerate(
        zip(record["objects"], proposal.entities, strict=True)
    ):
        mesh = trimesh.Trimesh(
            vertices=entity.surface_vertices.copy(),
            faces=entity.surface_faces.copy(),
            process=False,
            validate=False,
        )
        mesh.visual.vertex_colors = np.tile(
            np.asarray(
                SCAFFOLD_COLOR if entity.static else REAL_OBJECT_COLOR,
                dtype=np.uint8,
            ),
            (len(mesh.vertices), 1),
        )
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation_matrix(entity.quaternion) * entity.scale
        transform[:3, 3] = entity.position
        mesh.apply_transform(transform)
        scene.add_geometry(mesh, geom_name=f"{entity.object_id}_mesh", node_name=entity.object_id)
    payload = scene.export(file_type="glb")
    if not isinstance(payload, bytes) or not payload.startswith(b"glTF"):
        raise ContractError("output/glb:export_failed")
    return payload
