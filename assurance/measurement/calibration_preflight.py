"""The frozen decision context a formal calibration measurement must carry
(checked by `calibration_runner.execute`)."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import json

import calibration_decision as decision


def validate_inherited(value, expected):
    if not value:
        raise ValueError("missing frozen calibration decision context; use assurance/measurement.sh")
    try:
        supplied = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid calibration decision context JSON") from error
    decision.validate_config(supplied)
    if supplied != expected:
        raise ValueError("calibration decision context differs from the complete frozen family")
