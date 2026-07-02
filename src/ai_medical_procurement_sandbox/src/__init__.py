"""Namespace marker for :mod:`ai_medical_procurement_sandbox.src`.

The real source lives at ``<project>/src/core/*`` (see ``src/__init__.py``
of this shim). This empty package marker exists only so that imports
of the form ``ai_medical_procurement_sandbox.src.core.X`` resolve.
"""
from __future__ import annotations

__all__: list[str] = []
