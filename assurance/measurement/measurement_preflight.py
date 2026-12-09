"""The frozen decision context a formal measurement must carry
(checked by `measurement_runner.execute`)."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401

import json

import measurement_decision as decision


def validate_inherited(value, expected):
    if not value:
        raise ValueError(
            "missing frozen measurement decision context; use assurance/measurement.sh"
        )
    try:
        supplied = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid measurement decision context JSON") from error
    decision.validate_config(supplied)
    if supplied != expected:
        raise ValueError(
            "measurement decision context differs from the complete frozen family"
        )
