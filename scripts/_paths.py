"""The import path of the repository's Python tooling, defined once.

`scripts/`, `assurance/` and its measurement, verification and identity folders hold
modules that import one another by bare name. A script (or test) that is run directly
imports this module first, and the folders are on `sys.path` afterwards:

    import _paths  # noqa: F401

A module under `assurance/` cannot import it until `scripts/` is on the path, so it adds
that one folder itself and then imports this module.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
)

for _directory in DIRECTORIES:
    _entry = str(ROOT / _directory)
    if _entry not in sys.path:
        sys.path.append(_entry)
