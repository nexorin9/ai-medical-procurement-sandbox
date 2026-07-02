"""Top-level namespace for the package ``ai_medical_procurement_sandbox``.

The project's actual Python source tree lives at ``<project>/src/core/*``
(this lets ``PYTHONPATH=src`` import tests against ``core.X.Y`` directly,
which matches :pymod:`pyproject.toml` ``[tool.pytest.ini_options].pythonpath``).

For callers who install the package via ``pip install -e .`` and write the
canonical import path
``from ai_medical_procurement_sandbox.src.core.adapter import X``,
this shim makes sure that path resolves as well.

Implementation:
    At import time we add ``<project>/src/`` to :data:`sys.path` (idempotent)
    so the existing ``src.core.*`` modules are reachable through the
    ``ai_medical_procurement_sandbox.src.core`` prefix.

Stability:
    This shim is intentionally minimal — it does not re-export any names
    (those live in the real ``src.core`` submodules). If you change the
    physical location of the Python source tree, update ``_SRC_DIR`` below.
"""
from __future__ import annotations

import os
import sys

# Filesystem layout:
#   <project>/src/ai_medical_procurement_sandbox/__init__.py   ← this file
#   <project>/src/                                             ← real Python source root
_SRC_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
)

if _SRC_DIR not in sys.path and os.path.isdir(_SRC_DIR):
    sys.path.insert(0, _SRC_DIR)

__all__ = ["__version__"]
__version__ = "0.1.0"
