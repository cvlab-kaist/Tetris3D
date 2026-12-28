"""COMOB-v2 contract-first scene generation package.

The top-level package intentionally imports no native physics dependency.  This
keeps contract verification deterministic and safe in coordinator processes
that must select the ``spawn`` multiprocessing context before native imports.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"

