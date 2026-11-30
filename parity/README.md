# Parity manifests

Pinned baselines, reason codes, and the release line. The pending/done
capability catalogs are retired: a supported combination is a row in
`assurance/support`, and its evidence is a verification record.

[release.toml](release.toml) names the supported line and the CI jobs a
candidate must have green.

**Supported units** (one notion of support, one count; see ADR 0020):

A supported unit is one scientific combination, from exactly one source: a
support-matrix cell (`assurance/support/support_cells.toml`), a graphless row
(`assurance/support/support_graphless.toml`), or a capability with no matrix axes described by a
capability record (`assurance/support/capability_records.toml`: transport stages, adaptive
procedures, decisions, bridges). One rule decides support for every unit: a
provenance record plus an executed independent scientific check (known truth, an
analytic or enumerated value, or an external reference implementation; never
internal consistency or a frozen output of this library). A capability record
whose combination is already a matrix cell or graphless row names it with
`matrix_units` or `graphless_units` and is not counted again.

API and stage routes listed under a record are **entry points**. They have no
support status of their own: a route is open only as an entry point of a
supported unit and otherwise refuses with `not_supported`, so a route count is
never the support count. `python3 scripts/gate_support.py` applies the rule to
every unit, prints the one headline (`Supported units: N (matrix cells a,
graphless rows b, capabilities outside the matrix c); not supported: M`) and
lists each unit that lacks a provenance record or an independent check;
`--report` prints the same and exits 0.

**Support matrix** (support, not an inventory; see ADR 0020). The files live in
`assurance/support/`:

- [support_axes.toml](../assurance/support/support_axes.toml)
- [support_n_a.toml](../assurance/support/support_n_a.toml)
- [support_refusal_reasons.toml](../assurance/support/support_refusal_reasons.toml)
- [support_cells.toml](../assurance/support/support_cells.toml)
- [support_graphless.toml](../assurance/support/support_graphless.toml) — exact graphless design,
  method, and inference supports with assignment-unit support gates. It is
  generated into a separate Rust lookup and
  [graphless support page](../docs/graphless-support-matrix.md); absent keys
  default to refusal and cannot inherit a geometric cell. Run
  `python3 scripts/gate_support.py` to check generated output, and add `--cited-tests` to check that
  each cited known-truth and retained-route test is still in its harness.

**Evidence records** (one record per executable unit; see ADR 0031):

A unit's evidence is linked by execution, never by a hand-kept list. Every
support decision names its unit (a cell, a construction on a cell, a graphless
row or a capability record), and every result carries that unit; a supported
status with no unit reads as refused.

- `python3 scripts/evidence_links.py run` runs the scientific tests and
  calibration probes with the test-only `evidence-trace` feature at a smoke
  budget; `link` writes [evidence_links.json](../assurance/evidence_links.json) (each pass
  and coverage record, the units its test executed). A test that executes
  several units declares the one it asserts about with
  `antecedent::evidence_unit!`; a coverage tally whose test reaches no support
  decision names its unit with `CoverageTally::measures`, and the name must be
  a unit that is not an alias.
- [evidence_baseline.json](../assurance/evidence_baseline.json) freezes, at `v3.0.0` and at
  the pre-migration commit, every supported item and the evidence behind it.
  `evidence_links.py residue` lists baseline evidence no link covers; each is
  fixed in the unit's definition or settled in
  [evidence_resolutions.toml](../assurance/evidence_resolutions.toml) (`same`, `split`,
  `merged`, `narrowed`, `retired`, with a reason), written with
  `evidence_links.py resolve` and bound to the digests of both sides.
- `python3 scripts/unit_index.py` joins claim sources, links, resolutions and
  passes into [unit_index.json](../assurance/unit_index.json). Support reads only its
  scientific half; each unit's calibration state is embedded in the build and
  read by `StudyResult::calibration_state` and
  `antecedent_io_core::unit_calibration`, never written as a literal. A unit's
  coverage records are the ones whose test executed it: no cell, row or
  capability binds a record list. A record whose test ran and reached no
  supported unit is listed as `unadmitted`; it backs no claim.
- `python3 scripts/gate_evidence_closure.py` checks two-way closure,
  monotonicity against the baseline, stale resolutions, calibration reasons
  against records, and calibration literals in crate sources.

Cross-language names: [docs/api_naming.md](../docs/api_naming.md).

**Baseline pins** (oracle metadata only — not inventories):

- [baselines/dowhy.toml](baselines/dowhy.toml)
- [baselines/tigramite.toml](baselines/tigramite.toml)
- [baselines/causal-learn.toml](baselines/causal-learn.toml)
- [baselines/lingam.toml](baselines/lingam.toml)
- [baselines/statsmodels.toml](baselines/statsmodels.toml)
- [baselines/bpbounds.toml](baselines/bpbounds.toml)
- [baselines/causaleffect.toml](baselines/causaleffect.toml)
- [baselines/riskRegression.toml](baselines/riskRegression.toml)

## What parity still holds

Reason codes, the release line, pinned baseline metadata, public-API snapshots,
fixture reviews, and the route manifest. Support units, measurement registries,
and the verification test roster live under `assurance/`.

The pending/done `[[capabilities]]` catalogs are retired. A `[[capabilities]]`
table put back under `parity/` fails `scripts/gate_parity_schema.sh`.

Recorded black-box outputs live under `assurance/verification/conformance/**/expected.json` in a
`reference` block (`project`, pin, command, `outputs`). Runtime and ordinary CI never install upstream packages. Retain independently
authored black-box generation scripts and locked comparator environments; execute
them in isolated tooling, outside the runtime environment. Keep the frozen
`reference.command` and environment pins as the audit trail. Historical deleted
generators remain reproducibility gaps until their replacements are checked.

`python3 scripts/evidence_audit.py report` joins existing claims, test sources,
fixtures, method specifications and provenance. `--json` retains the complete
links, source hashes and review limitations. This is a source inventory, not
proof that tests ran or that citations/algorithms are scientifically sufficient.
`python3 scripts/verify_provenance_citations.py --check` checks DOI/title identity
offline against retained Crossref/DataCite metadata; `--fetch` explicitly refreshes
unresolved public metadata. Exact theorem/algorithm correspondence is a separate
review. Coverage measurement is the measurement workflow, run on
development machines (`docs/development.md`).

## Evidence kinds

`evidence_kind` states exactly what proposition a support cell or a fixture's
evidence demonstrates, so wording in notes cannot outrun it. Values (different
propositions, not a scientific sufficiency ranking):

| Value | Demonstrated proposition |
|-------|--------------------------|
| `implementation_exists` | Code + ordinary unit tests; no numerical truth |
| `internal_known_truth` | Matches a closed-form / analytic / clean-room fixture |
| `internal_cross_check` | Agrees with another Antecedent estimator only |
| `regression_pin` | Equals a frozen output of this library (a seeded run or a copied value): a change detector, not truth. Names its test, never a `known_truth_fixture` |
| `frozen_external_oracle` | Matches a frozen, pinned upstream-package run |
| `behavioral_parity` | Agrees with an upstream package across a range of inputs |
| `contract_equivalence` | Theorem-level / method-contract argument |

For the two external kinds, `external_oracle` and `known_truth_fixture` are
required. The gate also requires a matching project/version record under
`parity/baselines`, valid frozen `expected.json`, and an executing Rust/Python
conformance test that names the fixture. It enforces the fixture-authoritative
rule too: the named project must literally appear in the frozen fixture. A
clean-room enumeration is `internal_known_truth` no matter what the row's prose
says.

Supported support-matrix rows use a stricter truth condition. Every row names the
executing test function that carries its evidence, and that function itself
(with the helpers it calls) must build the row's axis values; known-truth and
external-oracle rows must also name a fixture that same function parses and
asserts on. An `internal_cross_check` row must not name a
`known_truth_fixture`: agreement between two Antecedent paths is consistency
evidence, not independent truth evidence. The same holds for a `regression_pin`
row, and a fixture whose `oracle.kind` is `regression_pin` (frozen output of this
library) may back known truth only for the inference modes its oracle lists in
`independent_inferences`. Every conformance `oracle` block carries a `kind` from
one closed vocabulary (`external_package`, `closed_form`, `enumeration`,
`independent_reimplementation`, `regression_pin`), enforced by
`gate_evidence_reachability.sh`; the same gate requires that block on every
fixture a registry cites as `known_truth_fixture`, so a known-truth fixture
always states where its truth comes from. A pinned upstream run is
`external_package` (the oracle kind; `frozen_external_oracle` is a row's
`evidence_kind`, not an oracle kind). A `process_attested` row exists only in
`release.toml`, for a release-process fact no test can execute; its notes name the
gate or workflow that enforces it.

A fixture mixing independently generated and product-generated fields names its
`oracle.independent_fields`. A known-truth row must explicitly select a nonempty
subset as `evidence_fields`; regression outputs cannot borrow another field's
independence. Retained `oracle.reference_review` records bind the generator,
transitive comparison helper, environment lock, assertion source and fixture
payload by digest. Gates reject stale reviews. These receipts preserve the
scope and limitations of an actual reference review; hashes and source scanning
alone cannot establish scientific sufficiency, historical exposure or theorem
correspondence.

Fixtures serving only software checks may declare `evidence_roles = ["software"]`
with `evidence_kind`, exact `evidence_source` (`path::assertion`),
`evidence_proposition` and `limitations`. They need no invented numerical oracle.
Known-truth claims cannot cite such a fixture, even if it also carries an
external-origin tag. The audit lists these software propositions separately.

An explicit provenance `method_review` records bounded primary-source
correspondence, assumptions, resolved findings, exposure uncertainty and limits.
It binds the provenance content and implementation/assertion/reference artifacts
by digest. Stale reviews fail the provenance gate. Structural assurance/verification/provenance/API
links, bounded primary reviews and measured calibration remain separate report
counts; none substitutes for another.

A supported cell whose own evidence is `frozen_external_oracle` cites the
fixture its test compares. The pending/done catalogs that used to name
`oracle_components` for identifier and estimator pieces are retired, so a
component link is no longer a second inventory.

What these fields do **not** mean, stated once so readers do not infer it:
`evidence_kind` names the *strongest demonstrated* proposition, not the only
evidence a row has, and says nothing about whether that evidence is
scientifically sufficient — `frozen_external_oracle` means "matched a pinned
upstream run on the frozen cases", not "correct", and an upstream package can
be wrong. `limitations` is a curated list of the caveats a reader most needs,
not an exhaustive one; its absence is not a claim of none. A scipy/numpy pin
recording the *computational substrate* of a clean-room harness does not make
the evidence external — external means an upstream implementation of the
capability under test produced the compared values.

The required-key contract that remains is enforced by
[`scripts/gate_parity_schema.sh`](../scripts/gate_parity_schema.sh), which every
feature gate and `gate_release.sh` invoke. It refuses a `[[capabilities]]`
catalog put back under `parity/`, and it checks generated dictionary tables.

## Exit gates

```bash
bash scripts/gate_parity_schema.sh
python3 scripts/check_parity_inventories.py
bash scripts/gate_composition.sh
bash scripts/gate_transport.sh
bash scripts/gate_gcm_conformance.sh
bash scripts/gate_upstream_names.sh
bash scripts/gate_metadata_consistency.sh
bash scripts/gate_evidence_reachability.sh
python3 assurance/measurement/calibration_status.py --check
bash scripts/gate_release.sh
```

`assurance/measurement.sh` measures the statistical calibration suite (SE
coverage, CI Type I / permutation uniformity, discovery null FPR). It never runs
in CI, but CI fails while any coverage record is owed
(`python3 assurance/measurement/calibration_status.py --check`); calibration status never
changes support. A change to statistical code is measured on
a development machine with `bash assurance/measurement.sh`, which runs only
the groups behind records that are not current and collects them. A record is
current while the dependency fingerprint of its test (`scripts/evidence_fingerprint.py`,
stored as the record's `fingerprint`) equals the tree's, or while a passing probe
(`assurance/measurement/calibration_probe.py`: re-running the record's first replicates
reproduces its stored digests bit for bit, recorded in
`assurance/measurement/calibration_probe_attestations.toml`) was made at a tree with that fingerprint.
`python3 assurance/measurement/calibration_status.py status` prints the result (see
`docs/development.md`).

Release: artifact format freeze, wheel matrix, conformance docs, hot-path
baselines, security review (`release.toml`, ADR 0017). Package version is
whatever `[workspace.package].version` in `Cargo.toml` says — do not restate it
here.

Capability: `assurance/support/capability_records.toml` states each capability outside the matrix
(a supported unit; `scripts/gate_support.py` counts it once; theorem, graph class,
population semantics, evidence family, provider, estimand, inference claim,
bounds, refusal codes, identity inputs, wire changes, fixture ids, optional
coverage-record ids). A record is `supported` or `not_supported`. A supported
record cites executed positive, negative and artifact fixtures (a budget fixture
for a search, an independent construction fixture for an `interval` claim); to be
a supported unit it also needs a provenance record and a `truth` or `parity`
fixture (an independent check). Its routes are entry points that run, and every route it keeps closed cites an executed runtime-refusal
test. A `not_supported` record may cite planned fixtures, and every one of its
routes stays refused in release builds; planned fixture ids do not count as
executed evidence. `inference_claim` is `none`, `point_only`, `interval`,
`assumption_range` or `structural_envelope`. Calibration is an annotation, not a
gate: listed coverage-record ids must exist, but support never waits on a
measurement. `gate_capability_records.sh` enforces this by reading source
(`check_capability_records.py` resolves every cited test, then
`run_evidence_rows.py --static` resolves each cited Rust test to its exact,
non-ignored test and each Python test to its exact node); it executes nothing. The cited tests run in the
engineering lane (CI and locally) or, for scientific assertions, in the scientific
lane on development machines; CI's `cited-tests` shards check that each one
compiles and is not ignored. Every new bounded
search runs under `antecedent_core::SearchBudget` (operation and depth limits,
plus the context's cancellation and hard memory limit on every charge), charged
inside a loop or recursion that live code reaches, and a supported search's
budget fixture must exercise it. The capability and release gates validate the
registry.
