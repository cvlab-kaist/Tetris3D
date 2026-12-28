"""Sealed owned snapshots of complete authoritative triangle universes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Iterable

from comob_v2.contracts.errors import ContractError, IntegrityError
from comob_v2.contracts.hashing import Bytes, H, Text, U64
from comob_v2.contracts.rational import Rational, encode_signed_big_rational
from comob_v2.geometry.exact import Triangle


def _validate_typed_digest(value: str, prefix: str, label: str) -> None:
    if (
        type(value) is not str
        or not value.startswith(prefix)
        or len(value) != len(prefix) + 64
    ):
        raise ContractError(f"invalid {label}")
    suffix = value[len(prefix) :]
    try:
        bytes.fromhex(suffix)
    except ValueError as exc:
        raise ContractError(f"invalid {label}") from exc
    if suffix != suffix.lower():
        raise ContractError(f"invalid {label}")


def _canonical_triangles(triangles: Iterable[Triangle]) -> tuple[Triangle, ...]:
    rows = tuple(triangles)
    if not rows or any(type(row) is not Triangle for row in rows):
        raise ContractError("mesh snapshot needs typed authoritative triangles")
    canonical = tuple(sorted(rows, key=lambda row: row.face_id))
    if len({row.face_id for row in canonical}) != len(canonical):
        raise ContractError("mesh snapshot triangle face IDs must be unique")
    return canonical


def triangle_authority_bytes(triangle: Triangle) -> bytes:
    if type(triangle) is not Triangle:
        raise ContractError("triangle authority encoding needs a typed triangle")
    return U64(triangle.face_id).encode() + b"".join(
        encode_signed_big_rational(Rational.from_fraction(component))
        for point in triangle.vertices
        for component in point
    )


def mesh_snapshot_digest(asset_id: str, triangles: Iterable[Triangle]) -> str:
    """Digest exact ordered triangle bytes for one complete admitted asset mesh."""

    _validate_typed_digest(asset_id, "a_", "asset ID")
    rows = _canonical_triangles(triangles)
    digest = H(
        "mesh-snapshot-authority-v1",
        Text(asset_id),
        U64(len(rows)),
        Bytes(b"".join(triangle_authority_bytes(row) for row in rows)),
    )
    return "m_" + digest.hex()


_MESH_SNAPSHOT_AUTHORITY_SEAL: Final[object] = object()


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class MeshSnapshotAuthority:
    """Owned immutable mesh admitted against an externally pinned exact digest."""

    _asset_id: str
    _triangles: tuple[Triangle, ...]
    _expected_digest: str
    _seal: object

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("MeshSnapshotAuthority is sealed")

    @classmethod
    def verify(
        cls,
        asset_id: str,
        triangles: Iterable[Triangle],
        *,
        expected_digest: str,
    ) -> "MeshSnapshotAuthority":
        if cls is not MeshSnapshotAuthority:
            raise ContractError("mesh snapshot factory requires the exact sealed type")
        _validate_typed_digest(asset_id, "a_", "asset ID")
        _validate_typed_digest(expected_digest, "m_", "mesh snapshot digest")
        rows = _canonical_triangles(triangles)
        actual = mesh_snapshot_digest(asset_id, rows)
        if actual != expected_digest:
            raise IntegrityError("mesh snapshot differs from the externally pinned digest")
        instance = object.__new__(MeshSnapshotAuthority)
        object.__setattr__(instance, "_asset_id", asset_id)
        object.__setattr__(instance, "_triangles", rows)
        object.__setattr__(instance, "_expected_digest", expected_digest)
        object.__setattr__(instance, "_seal", _MESH_SNAPSHOT_AUTHORITY_SEAL)
        MeshSnapshotAuthority._assert_sealed(instance)
        return instance

    @staticmethod
    def _assert_sealed(authority: "MeshSnapshotAuthority") -> None:
        if type(authority) is not MeshSnapshotAuthority:
            raise ContractError("mesh authority requires the exact sealed type")
        try:
            asset_id = authority._asset_id
            rows = authority._triangles
            expected = authority._expected_digest
            seal = authority._seal
        except AttributeError as exc:
            raise ContractError("mesh snapshot authority is incompletely initialized") from exc
        if seal is not _MESH_SNAPSHOT_AUTHORITY_SEAL:
            raise ContractError("mesh snapshot authority seal mismatch")
        _validate_typed_digest(asset_id, "a_", "asset ID")
        _validate_typed_digest(expected, "m_", "mesh snapshot digest")
        if type(rows) is not tuple or _canonical_triangles(rows) != rows:
            raise ContractError("mesh snapshot authority is not canonical and immutable")
        if mesh_snapshot_digest(asset_id, rows) != expected:
            raise IntegrityError("owned mesh snapshot no longer matches its pinned digest")

    def assert_valid(self) -> None:
        MeshSnapshotAuthority._assert_sealed(self)

    @property
    def asset_id(self) -> str:
        MeshSnapshotAuthority._assert_sealed(self)
        return self._asset_id

    @property
    def digest(self) -> str:
        MeshSnapshotAuthority._assert_sealed(self)
        return self._expected_digest

    @property
    def triangles(self) -> tuple[Triangle, ...]:
        MeshSnapshotAuthority._assert_sealed(self)
        return self._triangles

    @property
    def face_ids(self) -> tuple[int, ...]:
        return tuple(row.face_id for row in self.triangles)

    def selected_triangles(self, face_ids: Iterable[int]) -> tuple[Triangle, ...]:
        requested = tuple(face_ids)
        if requested != tuple(sorted(set(requested))):
            raise ContractError("selected mesh face IDs are not strict canonical order")
        by_id = {row.face_id: row for row in self.triangles}
        try:
            return tuple(by_id[face_id] for face_id in requested)
        except KeyError as exc:
            raise IntegrityError("selected face ID is outside the pinned mesh snapshot") from exc
