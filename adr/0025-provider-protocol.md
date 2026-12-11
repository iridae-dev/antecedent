# ADR 0025: Providers and external estimates

## Adjustment handoff

Antecedent identifies a point-identified back-door or generalized-adjustment estimand and
can hand the certified set to a caller-owned learner. The adjustment handoff is the
provider; EconML is one consumer of it. The body never imports EconML, and `learner` is an
opaque label on an attested receipt.

- `handoff.adjustment(...)` returns an `AdjustmentHandoff`.
- `columns(data, layout="econml"|"named")` defaults to `econml`, the `Y` / `T` / `W` / `X`
  vocabulary. `named` returns `outcome`, `treatment`, `confounders`, `modifiers`,
  `weights` and `origins`.
- `as_provider(executor)` returns an `AdjustmentProviderAdapter`. The executor is a
  caller-owned callback: the module does not fit a learner, assign cross-fit folds or
  calibrate an interval.
- `tool` is the provenance adapter identity on the provider spec. It defaults to
  `antecedent.handoff.EconMLSpec`, and an omitted tool leaves that spec digest unchanged.
  Registry execution keeps `antecedent.handoff.EconMLProviderAdapter` unless the caller
  sets `tool`. A second learner uses this handoff and sets `tool`; no other package's
  implementation is implied.
- `handoff.econml`, `EconMLSpec` and `EconMLProviderAdapter` are aliases of `adjustment`,
  `AdjustmentHandoff` and `AdjustmentProviderAdapter`, so existing callers keep working,
  including `columns()` with no layout.
- Front-door, IV, general identification, partial identification and graph-posterior
  mixtures refuse: there is no single adjustment set to hand off.

## Registry

`CausalProvider`, `CausalProviderSpec` and `ProviderRegistry` in `antecedent.extensibility`
are the contract for the handoff and for a separately installed `antecedent.providers`
entry point. The registry is Python-only. Import does not scan plugins, and `analyze` does
not recast plugin output as a native point or interval. `ProviderRegistry.verify` checks
caller-supplied fixtures and records a report; only an exact verified request is
`verified_extension`.

This specification does not govern native nuisance learning, which belongs to ADR 0023, and
foreign response grids belong to `antecedent.external`. `antecedent.external` binds a
foreign response grid to an identified query (`BoundExternalClaim`) with lineage and
per-coordinate support. The adjustment handoff prepares columns and attaches an attested
external-estimate receipt. It does not bind an `ExternalSpec`. In-process learner
composition is outside the handoff.

## Provider-supplied conditional laws

The provider declaration (`LawProviderContract`, with its `ExternalCapability` set) is the one
declaration of a law a provider supplies to a composed model (ADR 0012). The capability set
is the operation set: an operation the declaration does not list is a typed refusal that
names the mechanism and the operation. No parallel enum of operations exists, because a
second list could disagree with the declared one about what the law supplies.

- A law the host fitted elsewhere and an external forecaster enter the same way, as a
  provider object with a declaration.
- Provider identity, uncertainty semantics and external trust stay on every result the law
  reaches, however many mechanisms and operations lie between the law and the result.
- A provider law runs inside a composed model only at `ExactRequestVerified` trust, with a
  receipt that covers the exact execution request (`verifies_execution`). An
  `ExternallyAttested` law is a supplier's assertion and can be bound as an external estimate
  but is not executed as a mechanism, because a composition would otherwise propagate an
  unchecked law into results that read as the library's own.

## Interop coherence

The four inbound surfaces (registry and handoff, `external.bind`, `recalc_external`
callbacks, distribution artifacts) share:

- **One verification receipt.** Registry fixtures are sugar for the Rust
  `ProviderVerificationReceipt`, which also verifies a typed scientific object. The
  receipt exports through the shared container, loads under a retained digest and backs a
  composition input. The registry's trust ladder is the Rust one.
- **One provider identity.** The identity is `ProviderObjectIdentity`: provider, object,
  version, snapshot and exact request. Every surface that names a provider, including the
  assessment of a predictive law, uses it and no second identity type exists.
  `ProviderRegistry.provider_object` derives the
  `external.ProviderObject` of a registered provider, and a distribution identity derives
  its provider and snapshot from it. A spec declares `capabilities` and `meaning` once,
  typed.
- **One inbound estimate path.** `attach(label="ate")` binds the scalar through
  `external.bind`. `attach(label="cate")` binds a row-level effect array as a column claim:
  one scientific quantity with the digest, size and support counts of the column, not one
  coordinate per row. Both carry lineage, support labels and a provider version. An
  unlabelled array stays opaque attested evidence.
- **One container and one digest.** The provider result envelope and the callback output
  are written as `provider_result_v1` and `external_callback_v1` in the shared sectioned
  container and load through `artifacts.loads`, and the original frames stay readable.
  Every Python identity digest is Rust's `canonical_json_digest` under a named domain.
  Python never hashes `json.dumps` output, and a request with no canonical form (an
  arbitrary object) is refused instead of hashed by its `repr`.
- **One refusal shape.** Registry and handoff refusals are `ProviderRefusal`s with a
  registered reason code, a namespaced detail and a remedy, as `ExternalRefusal` is for
  binding.
