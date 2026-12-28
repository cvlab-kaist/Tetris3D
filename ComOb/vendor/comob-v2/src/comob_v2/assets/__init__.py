"""Static asset import and canonical solid construction."""

from comob_v2.assets.canonical import AssetRejected, CanonicalSolid, canonicalize_mesh
from comob_v2.assets.front_congruence import (
    FrontCongruenceResult,
    FrontOccurrence,
    align_front_occurrence,
    front_anchor_indices,
    verify_front_congruence,
)
from comob_v2.assets.importer import ImportedMesh, import_glb_bytes, import_glb_path
from comob_v2.assets.multiformat import import_alembic_path, import_assimp_path

__all__ = [
    "AssetRejected",
    "CanonicalSolid",
    "FrontCongruenceResult",
    "FrontOccurrence",
    "ImportedMesh",
    "align_front_occurrence",
    "canonicalize_mesh",
    "front_anchor_indices",
    "import_glb_bytes",
    "import_glb_path",
    "import_alembic_path",
    "import_assimp_path",
    "verify_front_congruence",
]
