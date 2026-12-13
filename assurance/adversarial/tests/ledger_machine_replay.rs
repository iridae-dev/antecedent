//! Replays the operation sequences of the evidence-ledger transition system against the
//! production ledger.
//!
//! `assurance/proofs/traces/ledger_machine_traces.json` lists, shortest first, every sequence
//! of up to a stated length over a stated alphabet of ledger operations, with the outcome the
//! specification (`assurance/proofs/Antecedent/LedgerMachine.lean`) expects after each step:
//! the refusal detail or `ok`, the standing of every source and the stored and effective
//! standing of every result. Each record is one sequence, written as its parent sequence plus
//! one more operation, so a record's expected outcome after its last step is the only new
//! fact; the outcomes after its earlier steps are those of its ancestors, which are records
//! of their own.
//!
//! The specification names sources and results by small numbers. Here a source number names
//! one declaration of the file's catalogue, built into a `SourceDeclaration` whose label
//! carries the number and whose lineage parents are the catalogue's. The ledger orders the
//! sources a combination lists by their identity digests, and the specification orders them by
//! number, so each declaration's label also carries a salt chosen so that the digests sort as
//! the numbers do. A result number names the combination that the file's alphabet gives it,
//! under the label `r<number>`. A source the ledger does not hold keeps the identity of its
//! declaration, and a result it does not hold is given an identity no combination has, so an
//! operation that names either is refused as naming an unknown source or result. The statuses are compared as text in the specification's spelling; an operation
//! named in a status is its position in the ledger's log.
//!
//! The test fails on the first record whose outcome differs, which is a shortest sequence
//! that does, and prints that sequence step by step with both outcomes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use antecedent_contract::evidence_ledger::{
    CombinationRequest, EvidenceLedger, LedgerOperation, Lineage, OperationId, PoolingDependence,
    ResultId, ResultStatus, SourceDeclaration, SourceId, SourceKind, SourceStatus,
    SynthesisOperation, TransportIdentity,
};
use antecedent_core::SemanticDigest;

// -- access to the trace file -----------------------------------------------------------

type Json = serde_json::Value;

trait JsonExt {
    fn field(&self, key: &str) -> &Json;
    fn array(&self) -> &[Json];
    fn text(&self) -> &str;
    fn int(&self) -> i64;
    fn index(&self) -> usize;
    fn optional_index(&self) -> Option<usize>;
    fn flag(&self) -> bool;
    fn indices(&self) -> Vec<usize>;
}

impl JsonExt for Json {
    fn field(&self, key: &str) -> &Json {
        self.get(key).unwrap_or_else(|| panic!("trace file: no field `{key}` in {self}"))
    }

    fn array(&self) -> &[Json] {
        self.as_array().unwrap_or_else(|| panic!("trace file: expected an array, found {self}"))
    }

    fn text(&self) -> &str {
        self.as_str().unwrap_or_else(|| panic!("trace file: expected a string, found {self}"))
    }

    fn int(&self) -> i64 {
        self.as_i64().unwrap_or_else(|| panic!("trace file: expected an integer, found {self}"))
    }

    fn index(&self) -> usize {
        usize::try_from(self.int()).expect("trace file: a non-negative number")
    }

    fn optional_index(&self) -> Option<usize> {
        if self.is_null() { None } else { Some(self.index()) }
    }

    fn flag(&self) -> bool {
        self.as_bool().unwrap_or_else(|| panic!("trace file: expected a boolean, found {self}"))
    }

    fn indices(&self) -> Vec<usize> {
        self.array().iter().map(JsonExt::index).collect()
    }
}

// -- the operations and the catalogue of sources --------------------------------------------

#[derive(Clone, Debug)]
enum Combination {
    Pooling(Vec<usize>),
    Borrowing { priors: Vec<usize>, likelihood: Vec<usize> },
    Transport { transported: Vec<usize>, native: Vec<usize> },
    Reuse(usize),
    Repeated { sources: Vec<usize>, stage_stated: bool },
}

#[derive(Clone, Debug)]
enum Step {
    Add(usize),
    Update(usize, usize),
    Replace(usize, usize),
    Supersede(usize, usize),
    Withdraw(usize, bool),
    Revalidate,
    Combine { result: usize, combination: Combination, replaces: Option<usize> },
}

fn read_combination(json: &Json) -> Combination {
    match json.field("kind").text() {
        "statistical_pooling" => Combination::Pooling(json.field("sources").indices()),
        "bayesian_borrowing" => Combination::Borrowing {
            priors: json.field("priors").indices(),
            likelihood: json.field("likelihood").indices(),
        },
        "causal_transport" => Combination::Transport {
            transported: json.field("transported").indices(),
            native: json.field("native").indices(),
        },
        "evidence_reuse" => Combination::Reuse(json.field("of").index()),
        "repeated_observation_use" => Combination::Repeated {
            sources: json.field("sources").indices(),
            stage_stated: json.field("stage_stated").flag(),
        },
        other => panic!("trace file: unknown combination `{other}`"),
    }
}

fn read_step(json: &Json) -> Step {
    let target = || json.field("target").index();
    let replacement = || json.field("replacement").index();
    match json.field("op").text() {
        "add" => Step::Add(json.field("source").index()),
        "update" => Step::Update(target(), replacement()),
        "replace" => Step::Replace(target(), replacement()),
        "supersede" => Step::Supersede(target(), replacement()),
        "withdraw" => Step::Withdraw(target(), json.field("reason_stated").flag()),
        "revalidate_downstream" => Step::Revalidate,
        "combine" => Step::Combine {
            result: json.field("result").index(),
            combination: read_combination(json.field("operation")),
            replaces: json.field("replaces").optional_index(),
        },
        other => panic!("trace file: unknown operation `{other}`"),
    }
}

#[derive(Clone)]
struct CatalogueEntry {
    kind: SourceKind,
    parents: Vec<usize>,
    transported: bool,
}

struct Record {
    parent: Option<usize>,
    symbol: i64,
    outcome: String,
}

struct Scope {
    name: String,
    prefix: Vec<Step>,
    alphabet: Vec<Step>,
    length: u32,
    declared_records: usize,
    records: Vec<Record>,
}

impl Scope {
    fn step_of(&self, record: usize) -> &Step {
        let symbol = self.records[record].symbol;
        if symbol < 0 {
            let position = usize::try_from(-1 - symbol).expect("a prefix position");
            &self.prefix[position]
        } else {
            &self.alphabet[usize::try_from(symbol).expect("an alphabet position")]
        }
    }

    /// The prefix, then every sequence of up to `length` alphabet operations.
    fn expected_records(&self) -> usize {
        let mut total = self.prefix.len();
        let mut level = 1_usize;
        for _ in 0..self.length {
            level *= self.alphabet.len();
            total += level;
        }
        total
    }
}

struct Traces {
    catalogue: Vec<CatalogueEntry>,
    scopes: Vec<Scope>,
}

fn read_kind(name: &str) -> SourceKind {
    match name {
        "observation_set" => SourceKind::ObservationSet,
        "prior" => SourceKind::Prior,
        "fitted_model" => SourceKind::FittedModel,
        other => panic!("trace file: unknown source kind `{other}`"),
    }
}

fn load() -> Traces {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../proofs/traces/ledger_machine_traces.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let root: Json = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("{} is not JSON: {error}", path.display()));
    assert_eq!(root.field("format").text(), "ledger_machine_traces");
    let catalogue = root
        .field("catalogue")
        .array()
        .iter()
        .enumerate()
        .map(|(position, entry)| {
            assert_eq!(
                entry.field("id").index(),
                position,
                "the catalogue lists sources by number"
            );
            CatalogueEntry {
                kind: read_kind(entry.field("kind").text()),
                parents: entry.field("parents").indices(),
                transported: entry.field("transported").flag(),
            }
        })
        .collect();
    let scopes = root
        .field("scopes")
        .array()
        .iter()
        .map(|scope| Scope {
            name: scope.field("name").text().to_owned(),
            prefix: scope.field("prefix").array().iter().map(read_step).collect(),
            alphabet: scope.field("alphabet").array().iter().map(read_step).collect(),
            length: u32::try_from(scope.field("length").int()).expect("a length"),
            declared_records: scope.field("counts").field("records").index(),
            records: scope
                .field("records")
                .array()
                .iter()
                .map(|record| {
                    let fields = record.array();
                    Record {
                        parent: match fields[0].int() {
                            -1 => None,
                            parent => Some(usize::try_from(parent).expect("a record index")),
                        },
                        symbol: fields[1].int(),
                        outcome: fields[2].text().to_owned(),
                    }
                })
                .collect(),
        })
        .collect();
    Traces { catalogue, scopes }
}

// -- the abstract numbers as ledger values ---------------------------------------------------

struct World {
    catalogue: Vec<CatalogueEntry>,
    /// The salt in each source's label.
    salts: Vec<u32>,
    /// The identity of each catalogue source: the identity of its declaration, which holds
    /// whether or not a ledger holds the source.
    ids: Vec<SourceId>,
}

fn lineage(catalogue: &[CatalogueEntry], entry: &CatalogueEntry, ids: &[SourceId]) -> Lineage {
    let id_of = |parent: usize| ids[parent];
    match entry.parents.as_slice() {
        [] => Lineage::Original,
        [of] => Lineage::Duplicate { of: id_of(*of) },
        [prior, likelihood] if catalogue[*prior].kind == SourceKind::Prior => {
            Lineage::PriorPlusLikelihood { prior: id_of(*prior), likelihood: id_of(*likelihood) }
        }
        parents => {
            Lineage::DerivedFromUsedData { inputs: parents.iter().copied().map(id_of).collect() }
        }
    }
}

fn declaration(
    catalogue: &[CatalogueEntry],
    entry: &CatalogueEntry,
    number: usize,
    salt: u32,
    ids: &[SourceId],
) -> SourceDeclaration {
    let mut declaration = SourceDeclaration::new(format!("s{number}x{salt}"), entry.kind)
        .with_observations(Vec::new())
        .with_lineage(lineage(catalogue, entry, ids));
    if entry.transported {
        declaration = declaration.with_transport(TransportIdentity {
            source_populations: vec!["trial".to_owned()],
            target_population: "target".to_owned(),
            selection_diagram: SemanticDigest::from_bytes([7; 32]),
            assumptions: vec!["invariance".to_owned()],
        });
    }
    declaration
}

impl World {
    /// Choose each source's salt so that the identities, taken in the order of the numbers,
    /// increase. A source's identity depends on its parents', so the choice goes in order.
    fn new(catalogue: Vec<CatalogueEntry>) -> Self {
        let mut base = EvidenceLedger::new();
        let mut ids: Vec<SourceId> = Vec::new();
        let mut salts = Vec::new();
        for (number, entry) in catalogue.iter().enumerate() {
            assert!(
                entry.parents.iter().all(|parent| *parent < number),
                "catalogue source {number} names a parent that does not precede it"
            );
            let mut salt = 0_u32;
            loop {
                let mut candidate = base.clone();
                match candidate.add_source(declaration(&catalogue, entry, number, salt, &ids)) {
                    Ok(id) if ids.last().is_none_or(|last| id > *last) => {
                        base = candidate;
                        ids.push(id);
                        salts.push(salt);
                        break;
                    }
                    Ok(_) => salt += 1,
                    // A declaration production refuses (a parent named twice) never enters
                    // the ledger, so its identity is not ordered against the others.
                    Err(_) => {
                        ids.push(SourceId::from_digest(SemanticDigest::from_bytes(absent_bytes(
                            0xA5, number,
                        ))));
                        salts.push(salt);
                        break;
                    }
                }
            }
        }
        Self { catalogue, salts, ids }
    }
}

fn absent_bytes(tag: u8, number: usize) -> [u8; 32] {
    let mut bytes = [tag; 32];
    bytes[1] = u8::try_from(number).expect("a small number");
    bytes
}

#[derive(Clone)]
struct Replay<'w> {
    world: &'w World,
    ledger: EvidenceLedger,
    results: BTreeMap<usize, ResultId>,
}

impl<'w> Replay<'w> {
    fn new(world: &'w World) -> Self {
        Self { world, ledger: EvidenceLedger::new(), results: BTreeMap::new() }
    }

    /// The identity a source number stands for. A source the ledger does not hold keeps the
    /// identity of its declaration, so a ledger that does not hold it refuses it as unknown and
    /// the identities still sort as the numbers do. A number outside the catalogue has no
    /// declaration and is given an identity no declaration has.
    fn source_id(&self, number: usize) -> SourceId {
        self.world.ids.get(number).copied().unwrap_or_else(|| {
            SourceId::from_digest(SemanticDigest::from_bytes(absent_bytes(0xA5, number)))
        })
    }

    fn source_ids(&self, numbers: &[usize]) -> Vec<SourceId> {
        numbers.iter().map(|n| self.source_id(*n)).collect()
    }

    fn result_id(&self, number: usize) -> ResultId {
        self.results.get(&number).copied().unwrap_or_else(|| {
            ResultId::from_digest(SemanticDigest::from_bytes(absent_bytes(0x5A, number)))
        })
    }

    fn declaration(&self, number: usize) -> SourceDeclaration {
        let entry = &self.world.catalogue[number];
        declaration(&self.world.catalogue, entry, number, self.world.salts[number], &self.world.ids)
    }

    fn synthesis(&self, combination: &Combination) -> SynthesisOperation {
        match combination {
            Combination::Pooling(sources) => SynthesisOperation::StatisticalPooling {
                sources: self.source_ids(sources),
                dependence: PoolingDependence::Independent,
            },
            Combination::Borrowing { priors, likelihood } => {
                SynthesisOperation::BayesianBorrowing {
                    priors: self.source_ids(priors),
                    likelihood: self.source_ids(likelihood),
                }
            }
            Combination::Transport { transported, native } => SynthesisOperation::CausalTransport {
                transported: self.source_ids(transported),
                native: self.source_ids(native),
            },
            Combination::Reuse(of) => SynthesisOperation::EvidenceReuse { of: self.result_id(*of) },
            Combination::Repeated { sources, stage_stated } => {
                SynthesisOperation::RepeatedObservationUse {
                    sources: self.source_ids(sources),
                    stage: if *stage_stated { "later stage".to_owned() } else { String::new() },
                }
            }
        }
    }

    fn operation(&self, step: &Step) -> LedgerOperation {
        match step {
            Step::Add(number) => LedgerOperation::Add { source: self.declaration(*number) },
            Step::Update(target, replacement) => LedgerOperation::Update {
                target: self.source_id(*target),
                replacement: self.declaration(*replacement),
            },
            Step::Replace(target, replacement) => LedgerOperation::Replace {
                target: self.source_id(*target),
                replacement: self.declaration(*replacement),
            },
            Step::Supersede(target, replacement) => LedgerOperation::Supersede {
                target: self.source_id(*target),
                replacement: self.declaration(*replacement),
            },
            Step::Withdraw(target, reason_stated) => LedgerOperation::Withdraw {
                target: self.source_id(*target),
                reason: if *reason_stated { "retracted".to_owned() } else { String::new() },
            },
            Step::Revalidate => LedgerOperation::RevalidateDownstream,
            Step::Combine { result, combination, replaces } => LedgerOperation::Combine {
                request: CombinationRequest {
                    label: format!("r{result}"),
                    operation: self.synthesis(combination),
                    replaces: replaces.map(|r| self.result_id(r)),
                },
            },
        }
    }

    /// Apply a step; the refusal detail when the ledger refuses it.
    fn apply(&mut self, step: &Step) -> Option<&'static str> {
        let operation = self.operation(step);
        match self.ledger.apply(operation) {
            Ok(applied) => {
                let (source, result) =
                    (applied.effect.created_source, applied.effect.created_result);
                match step {
                    Step::Add(number)
                    | Step::Update(_, number)
                    | Step::Replace(_, number)
                    | Step::Supersede(_, number) => {
                        assert_eq!(
                            source,
                            Some(self.source_id(*number)),
                            "an accepted source operation creates the catalogue source"
                        );
                    }
                    Step::Combine { result: number, .. } => {
                        self.results.insert(*number, result.expect("an accepted combination"));
                    }
                    Step::Withdraw(..) | Step::Revalidate => {}
                }
                None
            }
            Err(error) => Some(error.detail),
        }
    }

    /// The ledger's state in the specification's spelling, after a step the ledger refused
    /// with `refusal` or accepted.
    fn outcome(&self, refusal: Option<&str>) -> String {
        let log: Vec<OperationId> = self.ledger.operations().iter().map(|a| a.id).collect();
        let at = |id: OperationId| {
            log.iter()
                .position(|logged| *logged == id)
                .expect("a status names an applied operation")
        };
        let source_number: BTreeMap<SourceId, usize> =
            self.world.ids.iter().enumerate().map(|(number, id)| (*id, number)).collect();
        let result_number: BTreeMap<ResultId, usize> =
            self.results.iter().map(|(number, id)| (*id, *number)).collect();
        let source = |id: &SourceId| source_number[id];
        let result = |id: &ResultId| result_number[id];
        let source_status = |status: &SourceStatus| match status {
            SourceStatus::Active => "A".to_owned(),
            SourceStatus::Withdrawn { by, .. } => format!("W{}", at(*by)),
            SourceStatus::Superseded { by, operation } => {
                format!("S{}.{}", source(by), at(*operation))
            }
            SourceStatus::Replaced { by, operation } => {
                format!("R{}.{}", source(by), at(*operation))
            }
            SourceStatus::Updated { by, operation } => {
                format!("U{}.{}", source(by), at(*operation))
            }
        };
        let result_status = |status: &ResultStatus| match status {
            ResultStatus::Valid => "V".to_owned(),
            ResultStatus::NeedsRecompute { cause } => format!("N{}", at(*cause)),
            ResultStatus::Withdrawn { cause } => format!("W{}", at(*cause)),
            ResultStatus::Replaced { by, operation } => {
                format!("P{}.{}", result(by), at(*operation))
            }
        };
        let mut sources: Vec<(usize, String)> = self
            .ledger
            .sources()
            .iter()
            .map(|held| {
                (source(&held.id), format!("s{}{}", source(&held.id), source_status(&held.status)))
            })
            .collect();
        sources.sort();
        let mut results: Vec<(usize, String)> = self
            .ledger
            .results()
            .iter()
            .map(|held| {
                let effective = self
                    .ledger
                    .effective_status(held.id)
                    .expect("a registered result has an effective status");
                let mut text = format!("r{}{}", result(&held.id), result_status(&held.status));
                if effective != held.status {
                    text.push('>');
                    text.push_str(&result_status(&effective));
                }
                (result(&held.id), text)
            })
            .collect();
        results.sort();
        let join = |parts: Vec<(usize, String)>| {
            parts.into_iter().map(|(_, text)| text).collect::<Vec<_>>().join(" ")
        };
        format!("{}|{}|{}", refusal.unwrap_or("ok"), join(sources), join(results))
    }
}

// -- the replay -------------------------------------------------------------------------------

/// The records from the first of a sequence to `record`, in order.
fn chain(scope: &Scope, record: usize) -> Vec<usize> {
    let mut records = vec![record];
    while let Some(parent) = scope.records[*records.last().expect("non-empty")].parent {
        records.push(parent);
    }
    records.reverse();
    records
}

/// Replay one sequence from an empty ledger, writing every step with both outcomes.
fn explain(world: &World, scope: &Scope, record: usize) -> String {
    let mut replay = Replay::new(world);
    let mut text = String::new();
    let mut differed = false;
    for (depth, at) in chain(scope, record).into_iter().enumerate() {
        let step = scope.step_of(at);
        let refusal = replay.apply(step);
        let actual = replay.outcome(refusal);
        let expected = &scope.records[at].outcome;
        let mark = if !differed && actual != *expected { "  <-- first difference" } else { "" };
        differed |= !mark.is_empty();
        let _ = writeln!(
            text,
            "step {depth}: {step:?}\n  expected {expected}\n  actual   {actual}{mark}"
        );
    }
    text
}

#[test]
fn the_trace_file_lists_every_sequence_of_its_scopes() {
    let traces = load();
    assert!(!traces.scopes.is_empty());
    for scope in &traces.scopes {
        assert_eq!(
            scope.records.len(),
            scope.expected_records(),
            "scope {}: the prefix plus every sequence of up to {} of {} operations",
            scope.name,
            scope.length,
            scope.alphabet.len()
        );
        assert_eq!(scope.records.len(), scope.declared_records, "scope {}", scope.name);
        let mut depth = vec![0_usize; scope.records.len()];
        for (index, record) in scope.records.iter().enumerate() {
            depth[index] = record.parent.map_or(1, |parent| {
                assert!(parent < index, "scope {}: record {index} precedes its parent", scope.name);
                depth[parent] + 1
            });
            if index > 0 {
                assert!(
                    depth[index - 1] <= depth[index],
                    "scope {}: not shortest first",
                    scope.name
                );
            }
        }
    }
}

#[test]
fn the_shortest_seeded_fault_sequences_match_the_specification() {
    let traces = load();
    let world = World::new(traces.catalogue.clone());
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("counterexamples/ledger_faults.json");
    let faults: Vec<serde_json::Value> = serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display())),
    )
    .unwrap();
    for fault in faults {
        let name = fault["scope"].as_str().unwrap();
        let scope = traces.scopes.iter().find(|scope| scope.name == name).expect(name);
        let record = usize::try_from(fault["record"].as_u64().unwrap()).unwrap();
        let mut replay = Replay::new(&world);
        for at in chain(scope, record) {
            let refusal = replay.apply(scope.step_of(at));
            let actual = replay.outcome(refusal);
            assert_eq!(
                actual,
                scope.records[at].outcome,
                "{} record {at}",
                fault["id"].as_str().unwrap_or(name)
            );
        }
    }
}

#[test]
fn the_production_ledger_follows_every_enumerated_sequence() {
    let traces = load();
    let world = World::new(traces.catalogue);
    for scope in &traces.scopes {
        let mut held: Option<(Option<usize>, Replay)> = None;
        for index in 0..scope.records.len() {
            let parent = scope.records[index].parent;
            if held.as_ref().is_none_or(|(at, _)| *at != parent) {
                let mut replay = Replay::new(&world);
                if let Some(parent) = parent {
                    for at in chain(scope, parent) {
                        replay.apply(scope.step_of(at));
                    }
                }
                held = Some((parent, replay));
            }
            let mut replay = held.as_ref().expect("a replay is held").1.clone();
            let refusal = replay.apply(scope.step_of(index));
            let actual = replay.outcome(refusal);
            assert!(
                actual == scope.records[index].outcome,
                "scope {}: the ledger departs from the specification on record {index}, a sequence of {} operation(s)\n{}",
                scope.name,
                chain(scope, index).len(),
                explain(&world, scope, index)
            );
        }
    }
}
