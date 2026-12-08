# Fuzz targets

These `cargo-fuzz` targets feed arbitrary bytes to the parsers, decoders and constructors that
read untrusted input. Each must return a typed error and never panic or allocate past its cap.
This page lists the targets, says how to run one, and states what the fuzzer does and does not
cover.

Run a target with nightly and cargo-fuzz, from this directory:

```bash
cargo +nightly install cargo-fuzz
cargo +nightly fuzz run schema_names
```

CI neither builds nor runs these targets. On a development machine, `scripts/fuzz.sh` builds
every target and runs each for 60 seconds; `build` only checks that the harnesses compile, and
`run SECONDS TARGET...` runs chosen targets for longer:

```bash
bash scripts/fuzz.sh
bash scripts/fuzz.sh build
bash scripts/fuzz.sh run 600 artifact_container query_wire
```

## Targets

Core construction:

- `schema_names` — schema construction
- `dag_ops` — DAG insert / d-separation, and the cyclic-graph edge contract
- `kernel_reductions` — masked reductions, solver size arithmetic, singular blocks
- `cyclic_admissibility` — linear cyclic admissibility (zero diagonal, no stored inverse)

Containers, plans and the language boundary:

- `artifact_container` — `EncodedArtifact::read_from` (length-cap / checksum paths)
- `expression_arena` — `CausalExprArena` intern + estimand method `FromStr`
- `sample_plan` — `LaggedFrame::from_series` with capped dims
- `python_boundary` — DOT/`dag_from_dot` + schema names (Rust side of FFI)
- `arrow_metadata` — malformed Arrow `RecordBatch` → `tabular_from_record_batch`

IO decoders:

- `query_wire` — `from_cbor::<CausalQueryWire>` then `causal_query_from_wire`
- `contract_section` — `decode_analysis_result_contract` on a container, and `from_cbor::<AnalysisResultContractWire>` plus `validate_contract_section`
- `artifact_reader` — `MappedArtifactReader::from_bytes` (mmap is file-only)
- `causal_payload` — `decode_causal_payload_artifact` (dispatches payload kinds)

Artifact and declaration parsers:

- `transport_handoff` — `TransportHandoffArtifact::inspect` / `from_bytes`
- `joint_law_propagation` — `JointLawPropagationArtifactWire::decode`, then `consume` on whatever decodes (replay cost)
- `composition_verification` — `CompositionVerificationArtifact::from_bytes`
- `interface_contract` — `InterfaceContractArtifact::from_bytes` (callback declarations travel inside this schema and inside the handoff and result artifacts; there is no free-standing declaration byte parser)
- `callback_result` — `CallbackResultArtifact::from_bytes`
- `callback_envelope` — `ExternalCallbackArtifact::inspect` and the provider envelope readers
- `inverse_query` — `decode_parts` and `InverseQueryArtifact::from_bytes`
- `design_ranking` — `DesignRankingArtifactWire::from_bytes`
- `decision_artifacts` — decision contract, result, robust and structural result artifacts (first 32 bytes seed the expected identity)
- `adaptive_artifacts` — adaptive inference result and monitoring contract artifacts (checked and unchecked decode)
- `counterfactual_transport` — counterfactual transport wire, transported counterfactual and sampled transport artifacts
- `evidence_ledger` — `EvidenceLedgerArtifact::from_bytes`
- `cohort_decision` — `CohortDecisionSource::consume` (first 32 bytes seed the expected identity)
- `measurement_model` — `MeasurementModelArtifact::from_bytes` (first 32 bytes seed the expected identity)
- `provider_verification_receipt` — `receipt_from_bytes` and `ProviderVerificationReceiptWire::into_receipt` (first 32 bytes seed the retained digest)
- `external_claims` — `ExternalClaimArtifact::from_bytes` and `ExternalColumnClaimArtifact::from_bytes` (first byte is the length of a CBOR expected identity, the rest is the artifact)
- `selective_discovery` — `SelectiveDiscoveryArtifact::inspect` and `from_bytes` (first 32 bytes seed the expected identity)
- `cross_world_execution` — `CrossWorldExecutionArtifact::from_bytes` with and without an expected identity (length-prefixed CBOR, as above)
- `source_evidence` — `SourceEvidence::consume` / `from_result` and `SourceProjectionArtifact::inspect` / `consume`
- `repair_report_artifact` — `RepairReportArtifact::from_bytes`, then `consume` under the default limits
- `rollout_artifact` — `RolloutArtifact::from_bytes` and `consume` (length-prefixed CBOR expectation)
- `sequential_evaluation_artifact` — `SequentialEvaluationArtifact::from_bytes` and `consume`
- `study_plan_artifact` — `StudyPlanArtifactWire` CBOR decode, then `consume_with_limits`
- `transport_artifacts` — joint Bayesian, ADMG conditional (and obstruction), mz and z transport artifacts: `decode` and `consume`
- `decision_json` — `contract_from_json` and `contract_from_json_refusal` (there is no
  `result_from_json`; results export JSON only). A stored identity is ignored.

Grouped targets. Each runs one decoder, constructor or entry point per input, chosen by the
first byte. `scripts/surfaces.py` credits a target to every surface whose input path it
exercises: an artifact format or operation boundary whose module (or a file that calls it) the
target enters, and an entry point that takes a type the target builds or decodes. Nothing lists
which target covers what.

- `formats_io`, `formats_io_core`, `formats_design`, `formats_facade` — the byte decoders of the
  artifact formats in each crate (checked and unchecked, with a retained identity where one exists)
- `mechanism_revision` — the `mechanism_revision_v1` decoders and consumer, and the partial pooling
  of a parent mechanism and one specialization from fuzzed estimates, variances and between-context
  variance, and the joint pooling from fuzzed covariance matrices of any shape
- `table_ingest` — tabular, time-series, panel, multi-environment and network data from fuzzed
  columns
- `graph_inputs` — DAG, ADMG, temporal DAG and selection diagram construction from fuzzed edges
- `study_inputs` — study build and prepare over a fuzzed table, graph and query
- `estimator_inputs`, `decision_inputs`, `handle_inputs_a`, `handle_inputs_b`, `tail_inputs_a`,
  `tail_inputs_b` — the requests, options and compiled handles the entry points take
- `raw_numeric_entries` — entry points whose inputs are plain numbers, called directly
- `entry_handles` — transport, bridge, typed-mechanism, excitation and batch entry points called on
  inputs they build
- `boundaries_kernel`, `boundaries_facade_a`, `boundaries_facade_b` — the public functions that run
  each operation boundary the adversarial campaign plants defects in
- `boundaries_compiled` — the compiled handles (intervals, scenarios, chain recovery, nested
  Markov, preference learning, propagation chains) that run the remaining boundaries

## Corpus and scope

Seed each target from a valid exported artifact of its kind (the golden fixtures
used by the artifact round-trip tests are the natural seeds), plus truncations and single-byte
flips of them. Semantic-mutation coverage (a resealed edit that must be refused on re-derivation)
is in the per-artifact tests, not the fuzzer; the fuzzer's job is the no-panic and bounded-allocation
property. Targets pass `None` for the expected identity so that decoding, not the identity
comparison, is what is exercised. These targets depend on `antecedent-io-core` and `antecedent-design`
by path; `cargo +nightly fuzz build` refreshes `assurance/fuzz/Cargo.lock`.

`arrow_metadata` fuzzes `tabular_from_record_batch` and the safe Arrow C Data Interface
constructors (`ArrowCColumn::from_arrow_array`, stream import). An exported column outlives the
source array, and a failed import or a failed stream releases the exporter. There is still no
byte-slice parser for a raw FFI pair. The per-artifact `decode` methods are not one public
dispatcher.

Targets must not import pinned external baseline source.
