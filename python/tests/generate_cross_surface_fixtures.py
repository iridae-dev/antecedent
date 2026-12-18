"""Build the Python half of the Rust/Python cross-surface fixtures.

Run from the repository root::

    python python/tests/generate_cross_surface_fixtures.py

This writes Python-built artifacts into ``assurance/verification/conformance/cross_surface/`` for the
Rust consumers in ``crates/antecedent-io/tests/cross_surface_external_claim.rs``
and ``crates/antecedent-design/tests/cross_surface_decision.rs``. The Rust
consumers never trust the ``*.identity.json`` files for loading; they rebuild
every expected identity from constants and only cross-check these files.

The closed-form builders live in ``cross_surface_builders.py``. The two fixtures are
enumerated, not simulated:

* external claim: ``E[Y | do(a)] = 1 + 2a`` over ``a`` in ``0, 1, 2`` -> ``[1, 3, 5]``;
* decision: risky utility ``P * Q`` over rows ``p=[1,3,2,0]``, ``q=[4,0,2,6]``
  against a safe action worth 3, so ``EU = 2`` vs ``3``, ``EVPI = 0.5`` and the
  verdict is uniquely optimal ``safe``.
"""

from __future__ import annotations

import json

from antecedent import decision
from antecedent.outcomes import require_success

from _repo_text import REPO_ROOT
from cross_surface_builders import (  # noqa: F401
    COLUMNS,
    EDGES,
    EXTERNAL_VALUES,
    GRID,
    NAMES,
    SUPPORT,
    P,
    Q,
    decision_contract,
    decision_source,
    external_claim,
    external_provider,
    external_response,
    external_spec,
    joint_law,
    joint_law_identity,
    source_identity,
)

FIXTURE_DIR = REPO_ROOT / "assurance/verification/conformance" / "cross_surface"


def main() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    claim = external_claim()
    contract = decision_contract()
    source = decision_source()
    result = require_success(contract.evaluate(source))
    assert result.selected == ("safe",)

    files: dict[str, bytes] = {
        "py_external_claim.bin": claim.export(artifact_id="claim").family_data,
        "py_external_claim.identity.json": (
            json.dumps(claim.identity_fields, sort_keys=True, indent=2) + "\n"
        ).encode(),
        "py_decision_contract.bin": contract.export(artifact_id="decision-contract").family_data,
        "py_decision_result.bin": result.export(artifact_id="decision-result").family_data,
        "py_decision_source.bin": source.export("source").family_data,
        "py_joint_law.bin": joint_law().export("joint-law").family_data,
        "py_decision.identities.json": (
            json.dumps(
                {
                    "contract_identity": contract.identity,
                    "source_digest": decision.source_digest(source),
                },
                sort_keys=True,
                indent=2,
            )
            + "\n"
        ).encode(),
    }
    for name, data in files.items():
        (FIXTURE_DIR / name).write_bytes(data)
        print(f"wrote {FIXTURE_DIR / name} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
