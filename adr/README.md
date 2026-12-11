# Architecture decision records

Each ADR is the canonical specification of one architectural area. It states what the
architecture is now, as requirements, with the rationale that still guides decisions. A
developer or agent reads one document per area and has the effective rules; nothing else
needs to be reconciled with it.

The collection is maintained, not appended to. History lives in git, not in the files.

See [how Antecedent works](../docs/concepts/how-antecedent-works.md) and the
[architecture overview](../docs/architecture/overview.md).

## How to change an ADR

- **Edit the specification in place** when the architecture changes. Rewrite the affected
  rule in present tense. Do not add a superseding document, a "supersedes" or "amended by"
  line, a status history, dated sections, or a changelog of the change.
- **Put the reason in the commit message.** The body explains why the rule changed and what
  the old rule was; `git log -p -- adr/NNNN-*.md` is the decision history. Sign off as usual.
- **Change the dependent code, records and tests in the same commit** when the specification
  changes behaviour, as for any other change.
- **A new number is for a new area**, one that no existing specification covers. An
  extension, a new route in an existing area, or a changed parameter is an edit. If a change
  makes two specifications overlap, merge them and retire one number in the same commit.
- **Retiring a specification** (the area no longer exists) deletes the file and its index
  row. Rewrite or remove every reference to the number in the same commit. Numbers are never
  reused.
- **What does not belong in an ADR:** release or migration narrative, version numbers,
  workstream or batch names, counts that change (units, tests, records), lists of tests or
  assertions (the records hold them), inventories of files, and open items. A rule is stated
  once; the code and records show the instances.
- **Rationale stays** when it explains a constraint a future change could violate: why this
  method and not the obvious alternative, what a rejected design would break, which claim the
  rule protects. State rationale as a reason, not as a story.
- **Cite ADRs from documentation only.** Code, scripts, tests and records state the rule they
  need instead of pointing at a number.

## Format

Title (`# ADR NNNN: Area`), then sections of requirements. There is no `Status`, `Date`,
`Supersedes` or `Amended by` header. References to other ADRs are by number and say what rule
they depend on.

## Index

The table below is the index. It is edited in the same commit as any change that adds,
retires, renames or retitles an ADR, and lists each ADR once with a title that names the area.

| ID | Area |
|----|------|
| [0002](0002-artifact-encoding.md) | Artifacts, wire formats and interchange |
| [0004](0004-data-api.md) | Data, numerics and platform foundations |
| [0008](0008-license-provenance.md) | Licensing, provenance and reference baselines |
| [0011](0011-performance-posture.md) | Performance and execution resources |
| [0012](0012-gcm-model.md) | Compiled SCM, counterfactuals, attribution and regimes |
| [0013](0013-pag-lpcmci.md) | Graph classes, separation, equivalence and graph-class identification |
| [0014](0014-context-effects.md) | Causal discovery |
| [0016](0016-design-state.md) | Design ranking, planning and incremental state |
| [0021](0021-temporal-response.md) | Temporal queries, identification and estimation |
| [0022](0022-causal-compiler-contract.md) | Compiler contract, identity and caller surface |
| [0023](0023-learner-substrate.md) | Learners and Bayesian backends |
| [0024](0024-transport-architecture.md) | Transport |
| [0025](0025-provider-protocol.md) | Providers and external estimates |
| [0029](0029-operation-records.md) | Operation assurance: proof route and operation records |
| [0031](0031-unified-evidence-records.md) | Evidence records, standing and earning |
| [0032](0032-units-derived-from-the-compiler.md) | Support model and units |
| [0033](0033-surface-robustness-records.md) | Surface robustness records |
| [0034](0034-claims-composed-from-operation-statements.md) | Claims composed from operation statements |
| [0037](0037-exact-posterior-mean-of-neutral-functionals.md) | Exact published values and disclosed Monte Carlo |
| [0042](0042-hand-value-assertions-for-route-units.md) | Verification and measurement assertions |
| [0044](0044-conditionally-conjugate-block-in-the-cyclic-posterior-sampler.md) | Cyclic equilibrium models |
| [0045](0045-result-evidence-surface.md) | Result evidence surface |
| [0047](0047-mechanism-revision-lifecycle.md) | Mechanism revision |
| [0048](0048-multivariate-mechanism-pooling.md) | Mechanism pooling |
| [0049](0049-predictive-laws.md) | Predictive laws |
