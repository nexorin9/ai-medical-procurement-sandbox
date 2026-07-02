"""Namespace shim for :mod:`ai_medical_procurement_sandbox.src.core`.

The real implementation lives at ``<project>/src/core/`` so that
``PYTHONPATH=src`` and the conventional ``from core.X import Y`` import
path still work.

This shim exposes the **same submodules** under the canonical package
prefix ``ai_medical_procurement_sandbox.src.core`` by manually importing
each submodule from the real package and registering it via ``sys.modules``.

Supported submodules (kept in sync with ``<project>/src/core/`` tree):
    adapter, datasets, adversarial, bias, probe, scoring, report,
    compare, api, cli, config

Any submodule not listed here will fail with ``AttributeError`` /
``ModuleNotFoundError`` even if it exists in the real package; update
this list when adding new submodules.
"""
from __future__ import annotations

import importlib
import sys

# Make sure ``<project>/src/`` is on sys.path so ``import core`` works.
# (ai_medical_procurement_sandbox.__init__ has already done this, but be
# defensive for callers that import this file directly.)
import ai_medical_procurement_sandbox  # noqa: F401  — triggers sys.path fix

_REAL_SUBMODULES: tuple[str, ...] = (
    "config",
    "adapter",
    "datasets",
    "adversarial",
    "bias",
    "probe",
    "scoring",
    "report",
    "compare",
    "api",
    "cli",
)

# Import each real submodule and re-expose it under the shim package.
for _name in _REAL_SUBMODULES:
    _real_mod = importlib.import_module(f"core.{_name}")
    _shim_full = f"ai_medical_procurement_sandbox.src.core.{_name}"
    sys.modules[_shim_full] = _real_mod
    globals()[_name] = _real_mod

# Re-export the top-level ``core`` package's public attributes too.
import core as _core_pkg  # noqa: E402

__version__ = getattr(_core_pkg, "__version__", "0.1.0")
if hasattr(_core_pkg, "__all__"):
    for _attr in _core_pkg.__all__:  # type: ignore[attr-defined]
        globals().setdefault(_attr, getattr(_core_pkg, _attr))

__all__ = list(_REAL_SUBMODULES)
