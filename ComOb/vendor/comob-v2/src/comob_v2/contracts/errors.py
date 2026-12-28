from __future__ import annotations


class ContractError(ValueError):
    """A deterministic, fail-closed contract violation."""


class IntegrityError(ContractError):
    """Pinned bytes or a content digest do not match their authority."""


class AdmissionError(ContractError):
    """A semantic or operational admission cannot authorize the operation."""


class CanonicalizationError(ContractError):
    """Input cannot be represented by the frozen canonical codec."""


class SchemaError(ContractError):
    """A versioned record does not satisfy its strict schema."""

