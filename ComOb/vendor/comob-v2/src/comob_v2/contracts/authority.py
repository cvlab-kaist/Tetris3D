"""Pinned authority and approval evidence integrity verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Final, Mapping

from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import IntegrityError


@dataclass(frozen=True, slots=True)
class PinnedDocument:
    relative_path: str
    sha256: str
    kind: str


PINNED_DOCUMENTS: Final[tuple[PinnedDocument, ...]] = (
    PinnedDocument("codex-archieve/003-architecture-plan.md", "bfe82b1891621f694129283b639e46a57be825b03bd2f54f9f8545769610db31", "authority"),
    PinnedDocument("codex-archieve/008-round2-second-resolution-rereview.md", "a5f028aafb1b27e18d6720706c28c3f68ad7dddf33da6620f78186bdd4f6bcdf", "approval"),
    PinnedDocument("codex-archieve/009-round3-asset-physics-plan.md", "e22219f92a7b14c5e61c3b0cc5f1d16a1b0c55bf8238d44285242046f48b5960", "authority"),
    PinnedDocument("codex-archieve/010-user-amendment-relative-scale-rim-containing.md", "a39d1dfc919e0d08110cb7ee42d9adb5118cd3ca4feb2b253ec3545acd2898e6", "authority"),
    PinnedDocument("codex-archieve/012-user-amendment-resolution-rereview.md", "4fa1e97c5b58e9ceccdec66ccebaf1fc22d935d66f9ffddc71b82113cd35740d", "approval"),
    PinnedDocument("codex-archieve/013-round3-second-resolution-rereview.md", "639e82bb559ddb94cb28da5205b8edf40dc6b0d8fd7c74aa23c89403cc4e5db9", "approval"),
    PinnedDocument("codex-archieve/014-round4-parallel-resume-throughput-plan.md", "45287d67432bb1c5339aa1132bdd19f93e13a674a961d48b7d76c5b2a5ad803d", "authority"),
    PinnedDocument("codex-archieve/017-round4-third-resolution-rereview.md", "78c17422beb57860c691f199e0b8fab93222805247e972adfc688124c6ab62f5", "approval"),
    PinnedDocument("codex-archieve/018-round5-integrated-implementation-plan.md", "1a95a1d9db288ae59c7ed6fc3a7f93426dba2c344f6fd0d180a3095bd0b5ec16", "authority"),
    PinnedDocument("codex-archieve/021-round5-third-resolution-rereview.md", "1013575af71e934c6cd14113bde7d5feb4c2f55f1e55c2a51ab8b6f3247cce99", "approval"),
    PinnedDocument("PLANNING.md", "da29af302d9326455209347a07771b48d7d7dfaabafa274c8524c2dd6971682e", "planning"),
    PinnedDocument("codex-archieve/023-root-planning-fidelity-resolution-rereview.md", "0ddeb960ed0b5b9075162961564c00606a64cd0b83cb25f247d31577413040ab", "approval"),
)


def verify_blob(document: PinnedDocument, data: bytes) -> None:
    actual = hashlib.sha256(data).hexdigest()
    if actual != document.sha256:
        raise IntegrityError(
            f"{document.kind} integrity failure for {document.relative_path}: "
            f"expected {document.sha256}, got {actual}"
        )


def verify_pinned_documents(root: str | Path) -> Mapping[str, str]:
    root_path = Path(root).absolute()
    verified: dict[str, str] = {}
    for document in PINNED_DOCUMENTS:
        data = read_regular_nofollow(root_path / document.relative_path)
        verify_blob(document, data)
        verified[document.relative_path] = document.sha256
    return verified


def evidence_digest_map() -> dict[str, str]:
    return {document.relative_path: document.sha256 for document in PINNED_DOCUMENTS}

