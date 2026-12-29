"""Portable CoMoB simulation-relation lookup and fixed SS vocabulary.

The renderer keeps the authoritative physics evidence in the simulation
engine's source JSON.  Training must not depend on that external absolute
path, so ``build_comob_simulation_relation_index.py`` copies only the resolved
target-to-context relation into one immutable SQLite file.  This module owns
both the resolution rules and the read-only runtime lookup.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Mapping, Sequence


SIMULATION_RELATION_INDEX_SCHEMA = (
    "pixal3d-comob-simulation-relation-index-v1"
)
NORMALIZED_SIMULATION_RELATION_INDEX_SCHEMA = (
    "comob-simulation-relations-sqlite-v1"
)

PHYSICAL_RELATION_NONE = 0
PHYSICAL_RELATION_ONTO = 1
PHYSICAL_RELATION_CONTACT = 2
PHYSICAL_RELATION_CONTAIN = 3
PHYSICAL_RELATION_LEAN = 4

PHYSICAL_RELATION_NAMES = {
    PHYSICAL_RELATION_NONE: "none",
    PHYSICAL_RELATION_ONTO: "onto",
    PHYSICAL_RELATION_CONTACT: "contact",
    PHYSICAL_RELATION_CONTAIN: "contain",
    PHYSICAL_RELATION_LEAN: "lean",
}
PHYSICAL_RELATION_IDS = {
    name: relation_id for relation_id, name in PHYSICAL_RELATION_NAMES.items()
}
SIMULATION_INTERACTIONS = {
    "stacking",
    "containing",
    "piled",
    "leaning",
    "touching",
}


class ComobSimulationRelationError(RuntimeError):
    """Raised when simulation evidence or its portable index is malformed."""


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_bool(pair: Mapping[str, Any], name: str) -> bool:
    value = pair.get(name)
    if type(value) is not bool:
        raise ComobSimulationRelationError(
            f"simulation relation field must be bool: {name}"
        )
    return value


def resolve_target_context_relations(
    *,
    interaction: str,
    target_id: str,
    object_ids: Sequence[str],
    relation_pairs: Iterable[Mapping[str, Any]],
) -> dict[str, int]:
    """Resolve engine evidence into relation IDs on context objects.

    The returned mapping is complete: every non-target object receives an ID.
    In particular, only a member that the engine marks as supporting the
    target in a ``piled`` scene receives ``ONTO``.  Contact-only and unrelated
    members receive the explicit ``NONE`` ID.
    """
    if interaction not in SIMULATION_INTERACTIONS:
        raise ComobSimulationRelationError(
            f"unsupported simulation interaction: {interaction!r}"
        )
    if (
        not isinstance(target_id, str)
        or not target_id
        or not isinstance(object_ids, Sequence)
        or isinstance(object_ids, (str, bytes))
    ):
        raise ComobSimulationRelationError("invalid simulation object IDs")
    normalized_ids = list(object_ids)
    if (
        not normalized_ids
        or any(not isinstance(value, str) or not value for value in normalized_ids)
        or len(normalized_ids) != len(set(normalized_ids))
        or target_id not in normalized_ids
    ):
        raise ComobSimulationRelationError("simulation object population differs")

    result = {
        object_id: PHYSICAL_RELATION_NONE
        for object_id in normalized_ids
        if object_id != target_id
    }
    seen_pairs: set[tuple[str, str]] = set()
    active_contexts: set[str] = set()
    for raw_pair in relation_pairs:
        if not isinstance(raw_pair, Mapping):
            raise ComobSimulationRelationError(
                "simulation relation pair must be a mapping"
            )
        source = raw_pair.get("source")
        target = raw_pair.get("target")
        if (
            not isinstance(source, str)
            or not isinstance(target, str)
            or source == target
            or source not in result and source != target_id
            or target not in result and target != target_id
        ):
            raise ComobSimulationRelationError(
                "simulation relation pair references an unknown object"
            )
        unordered = tuple(sorted((source, target)))
        if unordered in seen_pairs:
            raise ComobSimulationRelationError(
                "simulation relation graph contains a duplicate object pair"
            )
        seen_pairs.add(unordered)

        observed_contact = _strict_bool(raw_pair, "observed_contact")
        support_source_to_target = _strict_bool(
            raw_pair, "support_source_to_target"
        )
        support_target_to_source = _strict_bool(
            raw_pair, "support_target_to_source"
        )
        contains_source_to_target = _strict_bool(
            raw_pair, "full_contains_source_to_target"
        )
        contains_target_to_source = _strict_bool(
            raw_pair, "full_contains_target_to_source"
        )
        rim_held_source_to_target = _strict_bool(
            raw_pair, "rim_held_source_to_target"
        )
        rim_held_target_to_source = _strict_bool(
            raw_pair, "rim_held_target_to_source"
        )
        lean_source_to_target = _strict_bool(
            raw_pair, "lean_source_to_target"
        )
        lean_target_to_source = _strict_bool(
            raw_pair, "lean_target_to_source"
        )

        if target_id not in (source, target):
            continue
        other = target if source == target_id else source
        other_is_source = source == other
        other_supports_target = (
            support_source_to_target
            if other_is_source
            else support_target_to_source
        )
        other_contains_target = (
            contains_source_to_target or rim_held_source_to_target
            if other_is_source
            else contains_target_to_source or rim_held_target_to_source
        )

        relation_id = PHYSICAL_RELATION_NONE
        if interaction == "stacking" and other_supports_target:
            relation_id = PHYSICAL_RELATION_ONTO
        elif interaction == "containing" and other_contains_target:
            relation_id = PHYSICAL_RELATION_CONTAIN
        elif interaction == "piled" and other_supports_target:
            relation_id = PHYSICAL_RELATION_ONTO
        elif interaction == "leaning" and (
            lean_source_to_target or lean_target_to_source
        ):
            relation_id = PHYSICAL_RELATION_LEAN
        elif interaction == "touching" and observed_contact:
            relation_id = PHYSICAL_RELATION_CONTACT

        if relation_id != PHYSICAL_RELATION_NONE:
            result[other] = relation_id
            active_contexts.add(other)

    if not active_contexts:
        raise ComobSimulationRelationError(
            "classified simulation scene has no target-context relation"
        )
    return result


class ComobSimulationRelationIndex:
    """Fork-safe read-only access to one portable SQLite relation index."""

    def __init__(
        self,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> None:
        raw_path = Path(path).expanduser()
        if raw_path.is_symlink():
            raise ComobSimulationRelationError(
                "simulation relation index cannot be a symlink"
            )
        self.path = raw_path.resolve(strict=True)
        if not self.path.is_file():
            raise ComobSimulationRelationError(
                "simulation relation index is not a regular file"
            )
        before = self.path.stat()
        self.sha256 = (
            _file_sha256(self.path) if expected_sha256 is not None else None
        )
        after = self.path.stat()
        self._stat_identity = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        )
        if any(
            getattr(before, name) != getattr(after, name)
            for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns")
        ):
            raise ComobSimulationRelationError(
                "simulation relation index changed while hashing"
            )
        if expected_sha256 is not None and (
            not _is_sha256(expected_sha256) or self.sha256 != expected_sha256
        ):
            raise ComobSimulationRelationError(
                "simulation relation index SHA-256 differs"
            )
        self._connection: sqlite3.Connection | None = None
        self._connection_pid: int | None = None
        connection = self._open_connection()
        try:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
            if metadata.get("schema_version") == SIMULATION_RELATION_INDEX_SCHEMA:
                self._initialize_resolved_schema(connection, metadata)
            elif metadata.get("schema") == NORMALIZED_SIMULATION_RELATION_INDEX_SCHEMA:
                self._initialize_normalized_schema(connection, metadata)
            else:
                raise ComobSimulationRelationError(
                    "simulation relation index metadata differs"
                )
        except (json.JSONDecodeError, sqlite3.DatabaseError) as exc:
            raise ComobSimulationRelationError(
                "cannot validate simulation relation index"
            ) from exc
        finally:
            connection.close()

    def _initialize_resolved_schema(
        self,
        connection: sqlite3.Connection,
        metadata: Mapping[str, str],
    ) -> None:
        vocabulary = json.loads(metadata.get("physical_relation_vocabulary", ""))
        if (
            metadata.get("complete") != "true"
            or vocabulary
            != {str(key): value for key, value in PHYSICAL_RELATION_NAMES.items()}
        ):
            raise ComobSimulationRelationError(
                "simulation relation index metadata differs"
            )
        scene_count = connection.execute(
            "SELECT COUNT(*) FROM scenes"
        ).fetchone()[0]
        relation_count = connection.execute(
            "SELECT COUNT(*) FROM target_context_relations"
        ).fetchone()[0]
        if (
            str(scene_count) != metadata.get("scene_count")
            or str(relation_count) != metadata.get("relation_row_count")
        ):
            raise ComobSimulationRelationError(
                "simulation relation index counts differ"
            )
        self.storage_schema = SIMULATION_RELATION_INDEX_SCHEMA
        self.scene_count = int(scene_count)
        self.relation_row_count = int(relation_count)
        self.target_count = int(metadata.get("target_count", scene_count))
        self.training_pair_count: int | None = None

    def _initialize_normalized_schema(
        self,
        connection: sqlite3.Connection,
        metadata: Mapping[str, str],
    ) -> None:
        if (
            metadata.get("schema_version") != "1"
            or metadata.get("complete") != "1"
        ):
            raise ComobSimulationRelationError(
                "normalized simulation relation metadata differs"
            )
        required_tables = {
            "metadata",
            "scenes",
            "scene_targets",
            "training_pairs",
            "objects",
            "pair_relations",
        }
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if not required_tables.issubset(tables):
            raise ComobSimulationRelationError(
                "normalized simulation relation tables are incomplete"
            )
        scene_count = int(
            connection.execute("SELECT COUNT(*) FROM scenes").fetchone()[0]
        )
        target_count = int(
            connection.execute("SELECT COUNT(*) FROM scene_targets").fetchone()[0]
        )
        pair_count = int(
            connection.execute("SELECT COUNT(*) FROM training_pairs").fetchone()[0]
        )
        relation_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM scene_targets AS st "
                "JOIN objects AS o ON o.scene_id = st.scene_id "
                "AND o.object_id != st.target_id"
            ).fetchone()[0]
        )
        if (
            str(scene_count) != metadata.get("scene_count")
            or str(target_count) != metadata.get("target_count")
            or str(pair_count) != metadata.get("pair_count")
            or target_count <= 0
            or relation_count <= 0
        ):
            raise ComobSimulationRelationError(
                "normalized simulation relation counts differ"
            )
        self.storage_schema = NORMALIZED_SIMULATION_RELATION_INDEX_SCHEMA
        self.scene_count = scene_count
        self.target_count = target_count
        self.training_pair_count = pair_count
        self.relation_row_count = relation_count

    @staticmethod
    def _normalized_relation_query(*, filtered: bool) -> str:
        where = "WHERE st.scene_id = ? AND st.target_id = ? " if filtered else ""
        return (
            "SELECT st.scene_id, st.target_id, s.interaction, o.object_id, "
            "pr.source_id, pr.target_id, pr.observed_contact, "
            "pr.support_source_to_target, pr.support_target_to_source, "
            "pr.lean_source_to_target, pr.lean_target_to_source, "
            "pr.full_contains_source_to_target, "
            "pr.full_contains_target_to_source, "
            "pr.rim_held_source_to_target, pr.rim_held_target_to_source "
            "FROM scene_targets AS st "
            "JOIN scenes AS s ON s.scene_id = st.scene_id "
            "JOIN objects AS o ON o.scene_id = st.scene_id "
            "AND o.object_id != st.target_id "
            "LEFT JOIN pair_relations AS pr ON pr.scene_id = st.scene_id "
            "AND ((pr.source_id = st.target_id AND pr.target_id = o.object_id) "
            "OR (pr.target_id = st.target_id AND pr.source_id = o.object_id)) "
            f"{where}"
            "ORDER BY st.scene_id, st.target_id, o.ordinal"
        )

    @staticmethod
    def _normalized_mapping_from_rows(
        rows: Sequence[Sequence[Any]],
    ) -> tuple[str, str, dict[str, int]]:
        if not rows:
            raise ComobSimulationRelationError(
                "target is absent from normalized simulation relations"
            )
        scene_id, target_id, interaction = map(str, rows[0][:3])
        context_ids: list[str] = []
        relation_pairs: list[dict[str, Any]] = []
        for row in rows:
            if tuple(map(str, row[:3])) != (scene_id, target_id, interaction):
                raise ComobSimulationRelationError(
                    "normalized relation group contains mixed targets"
                )
            context_id = str(row[3])
            context_ids.append(context_id)
            if row[4] is None:
                continue
            raw_flags = row[6:15]
            if any(
                type(value) is not int or value not in (0, 1)
                for value in raw_flags
            ):
                raise ComobSimulationRelationError(
                    "normalized relation boolean is not zero or one"
                )
            relation_pairs.append(
                {
                    "source": str(row[4]),
                    "target": str(row[5]),
                    "observed_contact": bool(row[6]),
                    "support_source_to_target": bool(row[7]),
                    "support_target_to_source": bool(row[8]),
                    "lean_source_to_target": bool(row[9]),
                    "lean_target_to_source": bool(row[10]),
                    "full_contains_source_to_target": bool(row[11]),
                    "full_contains_target_to_source": bool(row[12]),
                    "rim_held_source_to_target": bool(row[13]),
                    "rim_held_target_to_source": bool(row[14]),
                }
            )
        if len(context_ids) != len(set(context_ids)):
            raise ComobSimulationRelationError(
                "normalized target/context population is duplicated"
            )
        mapping = resolve_target_context_relations(
            interaction=interaction,
            target_id=target_id,
            object_ids=[target_id, *context_ids],
            relation_pairs=relation_pairs,
        )
        return scene_id, target_id, mapping

    def _iter_normalized_mappings(
        self,
        connection: sqlite3.Connection,
    ) -> Iterable[tuple[str, str, dict[str, int]]]:
        cursor = connection.execute(self._normalized_relation_query(filtered=False))
        group: list[Sequence[Any]] = []
        group_key: tuple[str, str] | None = None
        for row in cursor:
            key = (str(row[0]), str(row[1]))
            if group_key is not None and key != group_key:
                yield self._normalized_mapping_from_rows(group)
                group = []
            group_key = key
            group.append(row)
        if group:
            yield self._normalized_mapping_from_rows(group)

    def _open_connection(self) -> sqlite3.Connection:
        uri = self.path.as_uri() + "?mode=ro&immutable=1"
        connection = sqlite3.connect(uri, uri=True, timeout=0.0)
        connection.execute("PRAGMA query_only=ON")
        return connection

    def _stable(self) -> None:
        current = self.path.stat()
        identity = (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        )
        if identity != self._stat_identity:
            raise ComobSimulationRelationError(
                "simulation relation index changed after initialization"
            )

    def _connection_for_process(self) -> sqlite3.Connection:
        pid = os.getpid()
        if self._connection_pid != pid:
            self.close()
            self._connection_pid = pid
        if self._connection is None:
            self._stable()
            self._connection = self._open_connection()
        return self._connection

    @property
    def identity(self) -> dict[str, Any]:
        identity = {
            "schema_version": SIMULATION_RELATION_INDEX_SCHEMA,
            "sha256": self.sha256,
            "identity_policy": (
                "optional-sha256-plus-stat-v1"
                if self.sha256 is not None
                else "stat-only-squashfs-v1"
            ),
            "size_bytes": self._stat_identity[2],
            "mtime_ns": self._stat_identity[3],
            "scene_count": self.scene_count,
            "relation_row_count": self.relation_row_count,
            "physical_relation_vocabulary": dict(PHYSICAL_RELATION_NAMES),
        }
        if self.storage_schema != SIMULATION_RELATION_INDEX_SCHEMA:
            identity.update(
                {
                    "storage_schema_version": self.storage_schema,
                    "target_count": self.target_count,
                    "training_pair_count": self.training_pair_count,
                }
            )
        return identity

    def relation_type_statistics(self) -> dict[str, Any]:
        """Return one sealed-index relation histogram for launch logging.

        This is an object-edge statistic from the portable simulation index;
        analytic floor cells are intentionally not included.  Call it only on
        rank zero so a distributed launch performs the SQLite scan once.
        """
        self._stable()
        counts = {name: 0 for name in PHYSICAL_RELATION_NAMES.values()}
        connection = self._connection_for_process()
        if self.storage_schema == SIMULATION_RELATION_INDEX_SCHEMA:
            rows = connection.execute(
                "SELECT relation_id, COUNT(*) "
                "FROM target_context_relations GROUP BY relation_id"
            ).fetchall()
            for raw_relation_id, raw_count in rows:
                relation_id = int(raw_relation_id)
                count = int(raw_count)
                if relation_id not in PHYSICAL_RELATION_NAMES or count < 0:
                    raise ComobSimulationRelationError(
                        "simulation relation histogram contains an invalid row"
                    )
                counts[PHYSICAL_RELATION_NAMES[relation_id]] = count
        else:
            for _, _, mapping in self._iter_normalized_mappings(connection):
                for relation_id in mapping.values():
                    counts[PHYSICAL_RELATION_NAMES[relation_id]] += 1
        total = sum(counts.values())
        if total != self.relation_row_count:
            raise ComobSimulationRelationError(
                "simulation relation histogram count differs from metadata"
            )
        fractions = {
            name: (float(count) / total if total else 0.0)
            for name, count in counts.items()
        }
        return {
            "relation_row_count": total,
            "counts": counts,
            "fractions": fractions,
        }

    def lookup(
        self,
        *,
        scene_id: str,
        target_id: str,
        context_object_ids: Sequence[str],
    ) -> tuple[str, dict[str, int]]:
        """Return one complete context-object mapping for a target."""
        expected = set(context_object_ids)
        if (
            not isinstance(scene_id, str)
            or not scene_id
            or not isinstance(target_id, str)
            or not target_id
            or any(not isinstance(value, str) or not value for value in expected)
            or len(expected) != len(context_object_ids)
            or target_id in expected
        ):
            raise ComobSimulationRelationError(
                "invalid simulation relation lookup key"
            )
        connection = self._connection_for_process()
        if self.storage_schema == SIMULATION_RELATION_INDEX_SCHEMA:
            scene = connection.execute(
                "SELECT interaction FROM scenes WHERE scene_id = ?",
                (scene_id,),
            ).fetchone()
            if scene is None or scene[0] not in SIMULATION_INTERACTIONS:
                raise ComobSimulationRelationError(
                    "scene is absent from the simulation relation index"
                )
            rows = connection.execute(
                "SELECT context_object_id, relation_id "
                "FROM target_context_relations "
                "WHERE scene_id = ? AND target_object_id = ?",
                (scene_id, target_id),
            ).fetchall()
            mapping = {
                str(object_id): int(relation_id)
                for object_id, relation_id in rows
            }
            interaction = str(scene[0])
        else:
            rows = connection.execute(
                self._normalized_relation_query(filtered=True),
                (scene_id, target_id),
            ).fetchall()
            normalized_scene, normalized_target, mapping = (
                self._normalized_mapping_from_rows(rows)
            )
            if (normalized_scene, normalized_target) != (scene_id, target_id):
                raise ComobSimulationRelationError(
                    "normalized simulation lookup key differs"
                )
            interaction_row = connection.execute(
                "SELECT interaction FROM scenes WHERE scene_id = ?",
                (scene_id,),
            ).fetchone()
            interaction = str(interaction_row[0])
        if (
            len(mapping) != len(rows)
            and self.storage_schema == SIMULATION_RELATION_INDEX_SCHEMA
        ) or (
            set(mapping) != expected
            or any(value not in PHYSICAL_RELATION_NAMES for value in mapping.values())
        ):
            raise ComobSimulationRelationError(
                "target/context population differs from simulation relation index"
            )
        return interaction, mapping

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._connection_pid = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_connection"] = None
        state["_connection_pid"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "ComobSimulationRelationError",
    "ComobSimulationRelationIndex",
    "NORMALIZED_SIMULATION_RELATION_INDEX_SCHEMA",
    "PHYSICAL_RELATION_CONTACT",
    "PHYSICAL_RELATION_CONTAIN",
    "PHYSICAL_RELATION_IDS",
    "PHYSICAL_RELATION_LEAN",
    "PHYSICAL_RELATION_NAMES",
    "PHYSICAL_RELATION_NONE",
    "PHYSICAL_RELATION_ONTO",
    "SIMULATION_INTERACTIONS",
    "SIMULATION_RELATION_INDEX_SCHEMA",
    "resolve_target_context_relations",
]
