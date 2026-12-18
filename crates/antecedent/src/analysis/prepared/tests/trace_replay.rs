//! Production replay of the prepared, artifact, identity, and reuse trace scopes.
//!
//! The sequences are `assurance/proofs/traces/operation_traces.json`, enumerated from
//! `PreparedReuse`, `ArtifactAuthority`, and the identity alphabet. These machines are not
//! evidence-ledger operations, so they are not scopes of `LedgerTraces.lean`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SmallRoleSet, ValueType,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, TimeSeriesData,
    ValidityBitmap,
};
use antecedent_graph::Dag;
use antecedent_io_core::{
    IoError, RetainedArtifactIdentity, artifact_identity, bind_retained_artifact, load_expecting,
};
use serde_json::Value;

use crate::Study;
use crate::analysis::builder::RefuteSuite;
use crate::strategy_table::EstimatorId;

fn traces() -> Value {
    let path = std::path::Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/proofs/traces/operation_traces.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    serde_json::from_str(&text).expect("operation trace json")
}

fn scope<'a>(root: &'a Value, name: &str) -> &'a Value {
    root["scopes"]
        .as_array()
        .expect("scopes")
        .iter()
        .find(|scope| scope["name"] == name)
        .unwrap_or_else(|| panic!("scope {name}"))
}

struct Rec {
    parent: Option<usize>,
    symbol: i64,
    outcome: String,
}

fn records(scope: &Value) -> Vec<Rec> {
    scope["records"]
        .as_array()
        .expect("records")
        .iter()
        .map(|record| {
            let fields = record.as_array().expect("record");
            let parent = fields[0].as_i64().expect("parent");
            Rec {
                parent: usize::try_from(parent).ok(),
                symbol: fields[1].as_i64().expect("symbol"),
                outcome: fields[2].as_str().expect("status").to_owned(),
            }
        })
        .collect()
}

fn expected_records(scope: &Value) -> usize {
    let alphabet = scope["alphabet"].as_array().expect("alphabet").len();
    let mut total = scope["prefix"].as_array().expect("prefix").len();
    let mut level = 1_usize;
    for _ in 0..scope["length"].as_u64().expect("length") {
        level *= alphabet;
        total += level;
    }
    total
}

fn step<'a>(scope: &'a Value, record: &Rec) -> &'a Value {
    if record.symbol < 0 {
        let position = usize::try_from(-1 - record.symbol).expect("prefix index");
        &scope["prefix"][position]
    } else {
        &scope["alphabet"][usize::try_from(record.symbol).expect("alphabet index")]
    }
}

fn assert_listed(scope: &Value) {
    let listed = records(scope);
    assert_eq!(
        listed.len(),
        expected_records(scope),
        "{}: the prefix plus every sequence",
        scope["name"]
    );
    assert_eq!(scope["counts"]["records"].as_u64().unwrap(), listed.len() as u64);
    let mut depth = vec![0_usize; listed.len()];
    for (index, record) in listed.iter().enumerate() {
        depth[index] = record.parent.map_or(1, |parent| {
            assert!(parent < index, "record {index} precedes its parent");
            depth[parent] + 1
        });
        if index > 0 {
            assert!(depth[index - 1] <= depth[index], "not shortest first");
        }
    }
}

fn u8_field(value: &Value, key: &str) -> u8 {
    u8::try_from(value[key].as_u64().unwrap_or_else(|| panic!("{key}"))).unwrap()
}

// -- prepared study ---------------------------------------------------------------------------

fn table(effect: f64, extra: bool) -> TabularData {
    let n = 40;
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("y", RoleHint::OutcomeCandidate),
        ("z", RoleHint::Context),
    ] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    if extra {
        builder
            .add_variable(
                "w",
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut columns = Vec::new();
    for (name, shift) in [("t", 0.0), ("y", effect), ("z", 0.3)] {
        let values: Vec<f64> = (0..n)
            .map(|i| {
                let ti = f64::from(u32::try_from(i % 2).unwrap());
                let zi = (f64::from(u32::try_from(i * 37 % 101).unwrap()) - 50.0) / 50.0;
                match name {
                    "t" => ti,
                    "y" => shift * ti + zi,
                    _ => zi,
                }
            })
            .collect();
        columns.push(OwnedColumn::Float64(
            Float64Column::new(
                schema.id_of(name).unwrap(),
                Arc::from(values),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ));
    }
    if extra {
        let values = vec![0.0; n];
        columns.push(OwnedColumn::Float64(
            Float64Column::new(
                schema.id_of("w").unwrap(),
                Arc::from(values),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ));
    }
    TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
}

fn prepare(
    data: &TabularData,
    estimator: EstimatorId,
    ctx: &ExecutionContext,
) -> crate::analysis::prepared::PreparedStudy {
    let graph =
        Dag::from_named_edges(data.schema(), &[("z", "t"), ("z", "y"), ("t", "y")]).unwrap();
    let query = AverageEffectQuery::with_levels(
        data.schema().id_of("t").unwrap(),
        data.schema().id_of("y").unwrap(),
        0.0,
        1.0,
    );
    Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap_or_else(|err| panic!("prepare {estimator:?}: {err}"))
}

struct Fixtures {
    ctx: ExecutionContext,
    same: TabularData,
    other: TabularData,
    bad: TabularData,
    series: TimeSeriesData,
    aipw: crate::analysis::prepared::PreparedStudy,
    linear: crate::analysis::prepared::PreparedStudy,
    original: AssumptionSet,
    changed: AssumptionSet,
    treatment: antecedent_core::VariableId,
    rows: usize,
}

impl Fixtures {
    fn new() -> Self {
        let ctx = ExecutionContext::for_tests(7);
        let same = table(2.0, false);
        let linear = prepare(&same, EstimatorId::LinearAdjustmentAte, &ctx);
        let operation = linear
            .state
            .execution
            .linear_operation()
            .expect("the default adjustment route is the linear operation");
        let original = operation.preparation.required_assumptions().clone();
        let mut changed = original.clone();
        changed.push(AssumptionRecord {
            assumption: Assumption::Custom {
                id: "trace-assumption-change".into(),
                description: "an assumption the prepared fit does not carry".into(),
            },
            source: AssumptionSource::UserDeclared,
            scope: AssumptionScope::Global,
            status: AssumptionStatus::Declared,
        });
        assert_ne!(changed, original);
        let treatment = same.schema().id_of("t").unwrap();
        let rows = same.row_count();
        Self {
            aipw: prepare(&same, EstimatorId::Aipw, &ctx),
            other: table(3.0, false),
            bad: table(2.0, true),
            series: TimeSeriesData::from_f64_columns(
                [("t", &[0.0, 1.0][..]), ("y", &[0.0, 1.0][..])],
                1,
            )
            .unwrap(),
            linear,
            original,
            changed,
            treatment,
            rows,
            same,
            ctx,
        }
    }

    fn admits(&self, assumptions: &AssumptionSet) -> Result<(), crate::error::CausalError> {
        self.linear
            .state
            .execution
            .linear_operation()
            .expect("linear")
            .admits_assumptions(assumptions)
    }
}

#[derive(Clone)]
struct Live {
    study: Option<crate::analysis::prepared::PreparedStudy>,
    source: u8,
    assumptions: u8,
    target: u8,
    fit: Option<(u8, u8, u8)>,
}

impl Live {
    fn fresh() -> Self {
        Self { study: None, source: 0, assumptions: 0, target: 0, fit: None }
    }

    fn current(&self) -> bool {
        self.fit == Some((self.source, self.assumptions, self.target))
    }

    fn word(&self) -> String {
        if self.current() { "current" } else { "stale" }.to_owned()
    }

    fn study(&self) -> &crate::analysis::prepared::PreparedStudy {
        self.study.as_ref().expect("prepare binds the study")
    }

    fn weights(&self, fx: &Fixtures) -> Vec<f64> {
        let rows = self.study().state.score_table.as_ref().map_or(fx.rows, |table| table.n_rows);
        vec![1.0; rows]
    }
}

#[derive(Clone, Copy)]
enum PrepOp {
    Prepare,
    Branch { source: u8, schema: u8 },
    Rebind,
    Retarget { target: u8, legal: bool },
    ChangeAssumption { assumptions: u8 },
    Reuse,
}

fn prep_op(value: &Value) -> PrepOp {
    match value["op"].as_str().expect("op") {
        "prepare" => PrepOp::Prepare,
        "branch" => {
            PrepOp::Branch { source: u8_field(value, "source"), schema: u8_field(value, "schema") }
        }
        "rebind" => PrepOp::Rebind,
        "retarget" => PrepOp::Retarget {
            target: u8_field(value, "target"),
            legal: value["legal"].as_bool().unwrap(),
        },
        "changeAssumption" => {
            PrepOp::ChangeAssumption { assumptions: u8_field(value, "assumptions") }
        }
        "reuse" => PrepOp::Reuse,
        other => panic!("prepared op {other}"),
    }
}

impl Live {
    #[allow(
        clippy::too_many_lines,
        reason = "the trace interpreter matches all recorded operations in one place"
    )]
    fn apply(&mut self, op: PrepOp, fx: &Fixtures) -> String {
        match op {
            PrepOp::Prepare => {
                fx.admits(&fx.original).expect("a prepared fit admits its own assumptions");
                self.study = Some(fx.aipw.clone());
                self.fit = Some((self.source, self.assumptions, self.target));
                self.word()
            }
            PrepOp::Branch { source, schema } => {
                if schema != 0 {
                    let err =
                        self.study().rebind_data(fx.bad.clone(), &fx.ctx).expect_err("schema");
                    assert!(
                        err.to_string().contains(
                            antecedent_core::reason_details::prepared_refresh::SCHEMA_CHANGED
                        ),
                        "{err}"
                    );
                    return "schemaMismatch".to_owned();
                }
                let data = if source == 0 { fx.same.clone() } else { fx.other.clone() };
                let next = self.study().rebind_data(data, &fx.ctx).expect("the schema matches");
                let keep = source == self.source;
                if !keep {
                    assert!(
                        !next.is_materialized(),
                        "a different source does not keep a fitted law"
                    );
                    self.fit = None;
                } else if self.current() {
                    assert!(
                        next.is_materialized() || next.state.retained.is_some(),
                        "the same source keeps the checked operation"
                    );
                }
                self.study = Some(next);
                self.source = source;
                if self.assumptions != 0 {
                    fx.admits(&fx.changed)
                        .expect_err("changed assumptions are not the retained fit");
                }
                self.word()
            }
            PrepOp::Rebind => {
                let err =
                    self.study().rebind_series(fx.series.clone(), &fx.ctx).expect_err("modality");
                assert!(
                    err.to_string().contains(
                        antecedent_core::reason_details::prepared_refresh::MODALITY_MISMATCH
                    ),
                    "{err}"
                );
                "modalityMismatch".to_owned()
            }
            PrepOp::Retarget { target, legal } => {
                let weights = self.weights(fx);
                let depends: &[antecedent_core::VariableId] =
                    if legal { &[] } else { &[fx.treatment] };
                let before = self.study().is_materialized();
                if let Err(err) = self.study().retarget(&weights, depends, &fx.ctx) {
                    let text = err.to_string();
                    if legal {
                        assert!(
                            text.contains("score_table_unavailable"),
                            "a legal retarget refuses only when the branch kept no score table: {err}"
                        );
                    } else {
                        assert!(!text.is_empty(), "{err}");
                    }
                    "retargetRefused".to_owned()
                } else {
                    assert!(legal, "an illegal depends_on was accepted");
                    assert_eq!(
                        self.study().is_materialized(),
                        before,
                        "retarget returns a new result and does not replace the stored fit"
                    );
                    if target != self.target {
                        self.fit = None;
                        self.target = target;
                    }
                    self.word()
                }
            }
            PrepOp::ChangeAssumption { assumptions } => {
                let set = if assumptions == 0 { &fx.original } else { &fx.changed };
                if assumptions == self.assumptions {
                    if assumptions == 0 {
                        fx.admits(set).expect("the same assumptions keep the fit");
                    } else {
                        fx.admits(set).expect_err("the changed set is not the compiled fit");
                    }
                } else {
                    fx.admits(set).expect_err("a different assumption set is not the retained fit");
                    self.fit = None;
                    self.assumptions = assumptions;
                }
                self.word()
            }
            PrepOp::Reuse => {
                if self.current() {
                    fx.admits(&fx.original).expect("reuse of the current fit");
                    return "current".to_owned();
                }
                if self.assumptions != 0 {
                    fx.admits(&fx.changed).expect_err("reuse after an assumption change");
                    return "reuseRefused".to_owned();
                }
                if self.target != 0 {
                    let weights = self.weights(fx);
                    let result = self.study().retarget(&weights, &[], &fx.ctx);
                    assert!(
                        result.is_ok(),
                        "the new target is a retarget result, not the stored fit: {result:?}"
                    );
                    return "reuseRefused".to_owned();
                }
                assert_ne!(
                    self.source, 0,
                    "a stale fit has a source, target, or assumption change"
                );
                assert!(
                    !self.study().is_materialized(),
                    "reuse after a different source is not a current fit"
                );
                "reuseRefused".to_owned()
            }
        }
    }
}

fn replay_prepared(scope: &Value, fx: &Fixtures) {
    assert_listed(scope);
    let listed = records(scope);
    let mut states = Vec::<Live>::with_capacity(listed.len());
    for (index, record) in listed.iter().enumerate() {
        let mut live = match record.parent {
            None => Live::fresh(),
            Some(parent) => states[parent].clone(),
        };
        let op = step(scope, record);
        let outcome = live.apply(prep_op(op), fx);
        assert_eq!(outcome, record.outcome, "{} record {index}: {op}", scope["name"]);
        states.push(live);
    }
}

// -- artifact -----------------------------------------------------------------------------------

fn artifact_bytes(n: u64) -> Vec<u8> {
    format!("retained-artifact-{n}").into_bytes()
}

#[derive(Clone, Copy)]
struct Artifact {
    stored: Option<u64>,
    sealed: bool,
    withdrawn: bool,
}

impl Artifact {
    fn empty() -> Self {
        Self { stored: None, sealed: false, withdrawn: false }
    }

    fn apply(&mut self, op: &Value) -> String {
        match op["op"].as_str().unwrap() {
            "exportBytes" => self.export(op["bytes"].as_u64().unwrap()),
            "sealArtifact" => self.seal(),
            "loadExpecting" => self.load(op["presented"].as_u64().unwrap(), true),
            "loadOpen" => self.load(op["presented"].as_u64().unwrap(), false),
            "replay" => self.replay(),
            "reuseCurrent" => self.reuse_current(),
            "withdraw" => self.withdraw(),
            other => panic!("artifact op {other}"),
        }
    }

    fn export(&mut self, bytes: u64) -> String {
        if self.withdrawn {
            let (mut ledger, left, right) = withdrawn_pair();
            refuse_withdrawn(&mut ledger, left, right);
            return "currentRefused".to_owned();
        }
        let raw = artifact_bytes(bytes);
        assert_eq!(RetainedArtifactIdentity::of_bytes(&raw).digest, artifact_identity(&raw));
        self.stored = Some(bytes);
        self.sealed = false;
        "ok".to_owned()
    }

    fn seal(&mut self) -> String {
        let Some(bytes) = self.stored else { return "missing".to_owned() };
        let _ = RetainedArtifactIdentity::of_bytes(&artifact_bytes(bytes));
        self.sealed = true;
        "ok".to_owned()
    }

    fn load(&self, presented: u64, expecting: bool) -> String {
        let Some(stored) = self.stored else { return "missing".to_owned() };
        if !self.sealed {
            return "notSealed".to_owned();
        }
        let stored = artifact_bytes(stored);
        let presented = artifact_bytes(presented);
        let retained = RetainedArtifactIdentity::of_bytes(&stored);
        if expecting {
            let loaded: Result<usize, IoError> =
                load_expecting(&presented, &retained, |bytes| Ok(bytes.len()));
            match loaded {
                Ok(_) => "bound".to_owned(),
                Err(IoError::Refused { code: "external_binding_mismatch", .. }) => {
                    "mismatch".to_owned()
                }
                Err(err) => panic!("load with an expected identity: {err}"),
            }
        } else if presented == stored {
            "openAdmission".to_owned()
        } else {
            "mismatch".to_owned()
        }
    }

    fn replay(&self) -> String {
        let Some(bytes) = self.stored else { return "missing".to_owned() };
        let raw = artifact_bytes(bytes);
        assert_eq!(artifact_identity(&raw), RetainedArtifactIdentity::of_bytes(&raw).digest);
        if self.withdrawn {
            let (ledger, left, _) = withdrawn_pair();
            assert!(ledger.source(left).is_some(), "withdrawal keeps the stored source");
        }
        "ok".to_owned()
    }

    fn reuse_current(&self) -> String {
        if self.withdrawn {
            let (mut ledger, left, right) = withdrawn_pair();
            refuse_withdrawn(&mut ledger, left, right);
            return "currentRefused".to_owned();
        }
        let Some(bytes) = self.stored else { return "missing".to_owned() };
        let raw = artifact_bytes(bytes);
        bind_retained_artifact(&raw, &RetainedArtifactIdentity::of_bytes(&raw))
            .expect("current bytes");
        "ok".to_owned()
    }

    fn withdraw(&mut self) -> String {
        let (ledger, left, _) = withdrawn_pair();
        let stored = ledger.source(left).expect("the stored source remains");
        assert!(matches!(
            stored.status,
            antecedent_contract::evidence_ledger::SourceStatus::Withdrawn { .. }
        ));
        self.withdrawn = true;
        "ok".to_owned()
    }
}

fn withdrawn_pair() -> (
    antecedent_contract::evidence_ledger::EvidenceLedger,
    antecedent_contract::evidence_ledger::SourceId,
    antecedent_contract::evidence_ledger::SourceId,
) {
    use antecedent_contract::evidence_ledger::{
        EvidenceLedger, ObservationId, SourceDeclaration, SourceKind,
    };
    let mut ledger = EvidenceLedger::new();
    let left = ledger
        .add_source(
            SourceDeclaration::new("artifact-left", SourceKind::ObservationSet).with_observations(
                (0..4u32)
                    .map(|i| ObservationId::from_key("cohort", &i.to_le_bytes()))
                    .collect::<Vec<_>>(),
            ),
        )
        .expect("source");
    let right = ledger
        .add_source(
            SourceDeclaration::new("artifact-right", SourceKind::ObservationSet).with_observations(
                (4..8u32)
                    .map(|i| ObservationId::from_key("cohort", &i.to_le_bytes()))
                    .collect::<Vec<_>>(),
            ),
        )
        .expect("source");
    ledger.withdraw_source(left, "consent withdrawn").expect("withdraw");
    (ledger, left, right)
}

fn refuse_withdrawn(
    ledger: &mut antecedent_contract::evidence_ledger::EvidenceLedger,
    left: antecedent_contract::evidence_ledger::SourceId,
    right: antecedent_contract::evidence_ledger::SourceId,
) {
    use antecedent_contract::evidence_ledger::{
        CombinationRequest, PoolingDependence, SynthesisOperation,
    };
    let error = ledger
        .combine(CombinationRequest {
            label: "current".to_owned(),
            operation: SynthesisOperation::StatisticalPooling {
                sources: vec![left, right],
                dependence: PoolingDependence::Independent,
            },
            replaces: None,
        })
        .expect_err("a withdrawn source is not current");
    assert_eq!(error.code, "evidence_source_withdrawn");
    assert_eq!(error.detail, antecedent_core::reason_details::evidence_ledger::SOURCE_WITHDRAWN);
}

fn replay_artifact(scope: &Value) {
    assert_listed(scope);
    let statuses = scope["counts"]["statuses"].as_array().expect("statuses");
    assert!(statuses.iter().any(|status| status == "bound"), "load with an expected identity");
    assert!(
        statuses.iter().any(|status| status == "openAdmission"),
        "load without an expected identity"
    );
    let listed = records(scope);
    let mut states = Vec::<Artifact>::with_capacity(listed.len());
    for (index, record) in listed.iter().enumerate() {
        let mut live = match record.parent {
            None => Artifact::empty(),
            Some(parent) => states[parent],
        };
        let op = step(scope, record);
        let outcome = live.apply(op);
        assert_eq!(outcome, record.outcome, "artifact record {index}: {op}");
        states.push(live);
    }
}

// -- identity -----------------------------------------------------------------------------------

fn declaration_id(order: &[u8], label: u8) -> antecedent_contract::evidence_ledger::SourceId {
    use antecedent_contract::evidence_ledger::{
        EvidenceLedger, Lineage, SourceDeclaration, SourceId, SourceKind,
    };
    let mut ledger = EvidenceLedger::new();
    let mut parents: Vec<SourceId> = Vec::new();
    for number in 0..4u8 {
        parents.push(
            ledger
                .add_source(SourceDeclaration::new(
                    format!("parent-{number}"),
                    SourceKind::ObservationSet,
                ))
                .expect("parent"),
        );
    }
    let inputs = order.iter().map(|index| parents[usize::from(*index)]).collect();
    let name = if label == 0 { "derived" } else { "derived-b" };
    ledger
        .add_source(
            SourceDeclaration::new(name, SourceKind::FittedModel)
                .with_lineage(Lineage::DerivedFromUsedData { inputs }),
        )
        .expect("derived source")
}

#[derive(Clone)]
struct Decl {
    parents: Vec<u8>,
    label: u8,
}

impl Decl {
    fn origin() -> Self {
        Self { parents: vec![0, 1, 2], label: 0 }
    }

    fn apply(&mut self, op: &Value) -> String {
        match op["op"].as_str().unwrap() {
            "swap" => {
                let index = usize::from(u8_field(op, "i"));
                self.parents.swap(index, index + 1);
            }
            "replace" => {
                let index = usize::from(u8_field(op, "i"));
                self.parents[index] = u8_field(op, "value");
            }
            "relabel" => self.label = u8_field(op, "label"),
            other => panic!("identity op {other}"),
        }
        let origin = declaration_id(&[0, 1, 2], 0);
        let now = declaration_id(&self.parents, self.label);
        if now == origin { "same" } else { "changed" }.to_owned()
    }
}

fn replay_identity(scope: &Value) {
    assert_listed(scope);
    let listed = records(scope);
    let mut states = Vec::<Decl>::with_capacity(listed.len());
    for (index, record) in listed.iter().enumerate() {
        let mut live = match record.parent {
            None => Decl::origin(),
            Some(parent) => states[parent].clone(),
        };
        let op = step(scope, record);
        let outcome = live.apply(op);
        assert_eq!(outcome, record.outcome, "identity record {index}: {op}");
        states.push(live);
    }
}

fn replay(root: &Value, name: &str, fx: Option<&Fixtures>) {
    let scope = scope(root, name);
    match name {
        "prepared" | "reuse" => replay_prepared(scope, fx.expect("prepared fixtures")),
        "artifact" => replay_artifact(scope),
        "identity" => replay_identity(scope),
        other => panic!("no replay for {other}"),
    }
}

#[test]
fn the_operation_trace_file_lists_a_scope_per_stated_area() {
    let root = traces();
    let areas: Vec<&str> = root["areas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|area| area["area"].as_str().unwrap())
        .collect();
    assert_eq!(areas, ["evidence", "prepared", "artifact", "identity", "reuse", "composition"]);
    assert_eq!(root["areas"][0]["trace"], "ledger_machine_traces.json");
    assert_eq!(root["areas"][5]["trace"], "contract/composition_acceptance.json");
    for scope in root["scopes"].as_array().unwrap() {
        assert_listed(scope);
    }
}

#[test]
fn prepared_sequences_replay_on_the_production_study() {
    let root = traces();
    let fx = Fixtures::new();
    replay(&root, "prepared", Some(&fx));
}

#[test]
fn artifact_sequences_distinguish_load_with_and_without_an_expected_identity() {
    replay(&traces(), "artifact", None);
}

#[test]
fn identity_sequences_replay_reorder_against_a_relevant_change() {
    replay(&traces(), "identity", None);
}

#[test]
fn the_shortest_identity_fault_sequence_matches() {
    let root = traces();
    let scope = scope(&root, "identity");
    let path = std::path::Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/adversarial/counterexamples/identity_reorder.json");
    let fault: Value = serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display())),
    )
    .unwrap();
    let record = usize::try_from(fault["record"].as_u64().unwrap()).unwrap();
    let listed = records(scope);
    let mut live = Decl::origin();
    let mut chain = vec![record];
    while let Some(parent) = listed[*chain.last().unwrap()].parent {
        chain.push(parent);
    }
    chain.reverse();
    for at in chain {
        let outcome = live.apply(step(scope, &listed[at]));
        assert_eq!(outcome, listed[at].outcome, "identity record {at}");
    }
}

#[test]
fn reuse_after_a_dependency_change_is_refused_in_the_scope() {
    let root = traces();
    let fx = Fixtures::new();
    let scope = scope(&root, "reuse");
    replay_prepared(scope, &fx);
    let listed = records(scope);
    for (index, record) in listed.iter().enumerate() {
        if step(scope, record)["op"] != "reuse" {
            continue;
        }
        let mut saw_stale = false;
        let mut at = Some(index);
        while let Some(current) = at {
            if current != index && listed[current].outcome == "stale" {
                saw_stale = true;
            }
            at = listed[current].parent;
        }
        if saw_stale {
            assert_eq!(
                record.outcome, "reuseRefused",
                "reuse record {index} follows a dependency change"
            );
        }
    }
}
