//! Fuzz the mechanism revision entries and the `mechanism_revision_v1` artifact. The first byte
//! selects one entry: the artifact decoders, a partial pooling of a parent mechanism and one
//! specialization whose estimates, variances and between-context variance come from the input
//! (any float, finite or not), a joint pooling of the same with covariance matrices of any shape
//! from the input (an admitted one has a symmetric posterior and is drawn from, sealed and
//! consumed again), a stacking of two alternatives on validation rows built from the
//! input (any float, ragged or missing columns, finite level rows against a Gaussian stack,
//! any replicate count), or each session entry (refit, specialize, merge, supersede, retire,
//! revalidate) with numbers and version choices from the input, or the proposals of a structure
//! discovered over the session's variables (marks, lags, an unknown variable, sources and
//! passes from the input), accepted with fitted numbers from the input. Every input is refused
//! with a typed refusal or admitted; a pooling or stack that is admitted is queried, sealed and
//! consumed again. A stack may also be scored on rows observed under declared interventions,
//! with regimes of any count and any fixed variable.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent::analysis::mechanism_revision::{
    DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    FiniteValidationRows, JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    StackedDecisionState, StackedPriorConfig, StackedQueryWire, StateUncertainty,
    consume_mechanism_revision_artifact,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRefit, MechanismRevisionSession, MechanismSource,
    PoolingMemberSpec, RevisionOptions, StackCandidate, StackValidation,
    StackedMechanismComposition, StackingConfig, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole, RevisionContext};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::mechanism_revision_artifact::MechanismRevisionArtifactWire;
use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismUncertainty, ParameterTerm, SampleTable,
    UncertaintyMeaning,
};
use libfuzzer_sys::fuzz_target;

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    /// The next eight bytes as a float: any bit pattern, so NaN and the infinities occur.
    fn float(&mut self) -> f64 {
        let (head, rest) = self.0.split_at(self.0.len().min(8));
        self.0 = rest;
        let mut bytes = [0_u8; 8];
        bytes[..head.len()].copy_from_slice(head);
        f64::from_le_bytes(bytes)
    }

    fn byte(&mut self) -> u8 {
        let (head, rest) = self.0.split_at(self.0.len().min(1));
        self.0 = rest;
        head.first().copied().unwrap_or(0)
    }
}

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
        units: "u".into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .expect("declared rows are admitted")
}

fn outcome(
    population: &str,
    intercept: f64,
    coefficient: f64,
    variance: f64,
    artifact: &str,
    evidence: SourceId,
) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity("Y", population),
            parents: vec![quantity("X", population)],
            conditioning_variable_ids: vec!["X".into()],
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept,
            sigma: 1.0,
            coefficients: vec![("X".into(), coefficient)],
        },
        output_support: Domain::Real,
        parent_domains: vec![("X".into(), Domain::Real)].into_iter().collect(),
        uncertainty: Some(MechanismUncertainty {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            covariance: vec![variance, 0.0, 0.0, variance],
        }),
        latent_loadings: Vec::new(),
    }
}

fn root(evidence: SourceId) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity("X", "pop"),
            parents: Vec::new(),
            conditioning_variable_ids: Vec::new(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: "fit:X".into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept: 0.0,
            sigma: 1.0,
            coefficients: Vec::new(),
        },
        output_support: Domain::Real,
        parent_domains: Vec::new().into_iter().collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn pooling(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mut ledger = antecedent::StudyBuilder::evidence_ledger();
    let parent_rows = add(&mut ledger, "parent rows", 0..50);
    let child_rows = add(&mut ledger, "context rows", 50..100);
    let root_rows = add(&mut ledger, "root rows", 100..150);
    let parent = outcome("pop", r.float(), r.float(), r.float(), "fit:Y", parent_rows);
    let child = outcome("pop_b", r.float(), r.float(), r.float(), "fit:Y:b", child_rows);
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![root(root_rows), parent],
        edges: vec![("X".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    };
    let Ok(composition) = StudyBuilder::mechanism_composition(request, &ctx) else {
        return;
    };
    let Ok(mut session) = MechanismRevisionSession::introduce(composition) else {
        return;
    };
    let Some(parent_version) = session.version_of("Y") else {
        return;
    };
    let context =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let Ok(report) = session.specialize("Y", context, child, &RevisionOptions::default()) else {
        return;
    };
    let Some(&child_version) = report.versions().first() else {
        return;
    };
    let member = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let flags = r.byte();
    let tau = match flags % 4 {
        0 => TauTreatment::Reml,
        1 => TauTreatment::DerSimonianLaird,
        _ => TauTreatment::Fixed(r.float()),
    };
    let pooling = MechanismPoolingRequest {
        parent: member(parent_version, parent_rows),
        children: vec![member(child_version, child_rows)],
        exchangeability: if flags & 4 == 0 {
            Exchangeability::ParentAndChildren
        } else {
            Exchangeability::ChildrenAroundParent
        },
        assumption_id: (flags & 8 == 0).then(|| "exchangeable".to_owned()),
        tau,
        continuity: ContinuityHandling::Refuse,
        joint: None,
    };
    let Ok(pooled) = session.pool(&pooling, &ledger, &ctx) else {
        return;
    };
    let _ = pooled.parent_input();
    let _ = pooled.child_input(0);
    if let Ok(export) = pooled.export(&ctx) {
        let _ = consume_mechanism_revision_artifact(
            &export.bytes,
            Some(&export.premises_digest),
            Some(&ledger),
            &ctx,
        );
    }
}

/// A joint pooling of a parent mechanism and one specialization whose estimates, covariances and
/// between-context covariance come from the input (any float, any shape of covariance), with the
/// treatment and exchangeability from the flags. A pooling that is admitted is read, drawn from,
/// sealed and consumed again; its posterior must be symmetric.
fn joint_pooling(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let mut ledger = antecedent::StudyBuilder::evidence_ledger();
    let parent_rows = add(&mut ledger, "parent rows", 0..50);
    let child_rows = add(&mut ledger, "context rows", 50..100);
    let root_rows = add(&mut ledger, "root rows", 100..150);
    let flags = r.byte();
    let covariance = |r: &mut Reader| {
        let length = if flags & 16 == 0 { 4 } else { usize::from(r.byte() % 7) };
        (0..length).map(|_| r.float()).collect::<Vec<f64>>()
    };
    let (within_parent, within_child) = (covariance(r), covariance(r));
    let mut with_law = |population: &str, artifact: &str, rows, within: &[f64]| {
        let mut input = outcome(population, r.float(), r.float(), 1.0, artifact, rows);
        if let Some(law) = input.uncertainty.as_mut()
            && within.len() == 4
        {
            law.covariance = within.to_vec();
        }
        input
    };
    let parent = with_law("pop", "fit:Y", parent_rows, &within_parent);
    let child = with_law("pop_b", "fit:Y:b", child_rows, &within_child);
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![root(root_rows), parent],
        edges: vec![("X".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    };
    let Ok(composition) = StudyBuilder::mechanism_composition(request, &ctx) else {
        return;
    };
    let Ok(mut session) = MechanismRevisionSession::introduce(composition) else {
        return;
    };
    let Some(parent_version) = session.version_of("Y") else {
        return;
    };
    let context =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let Ok(report) = session.specialize("Y", context, child, &RevisionOptions::default()) else {
        return;
    };
    let Some(&child_version) = report.versions().first() else {
        return;
    };
    let member = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let between = covariance(r);
    let joint_member = |within: Vec<f64>| JointMemberSpec {
        more_versions: Vec::new(),
        within: JointWithinSpec::Supplied(within),
        evidence_dependence: (flags & 32 != 0).then(|| "shared protocol".to_owned()),
    };
    let pooling = MechanismPoolingRequest {
        parent: member(parent_version, parent_rows),
        children: vec![member(child_version, child_rows)],
        exchangeability: if flags & 4 == 0 {
            Exchangeability::ParentAndChildren
        } else {
            Exchangeability::ChildrenAroundParent
        },
        assumption_id: (flags & 8 == 0).then(|| "exchangeable".to_owned()),
        tau: TauTreatment::Reml,
        continuity: ContinuityHandling::Refuse,
        joint: Some(JointPoolingSpec {
            coordinates: None,
            between: match flags % 4 {
                0 | 3 => JointBetweenSpec::Fixed(between),
                1 => JointBetweenSpec::EstimatedReml,
                _ => JointBetweenSpec::EstimatedDersimonianLaird,
            },
            covariance_id: "between".into(),
            members: vec![joint_member(within_parent), joint_member(within_child)],
        }),
    };
    let Ok(pooled) = session.pool(&pooling, &ledger, &ctx) else {
        return;
    };
    for member in 0..2 {
        if let Some((_, covariance)) = pooled.joint().expect("a joint pooling").posterior(member) {
            assert!((covariance[1] - covariance[2]).abs() <= 1e-9 * (1.0 + covariance[1].abs()));
        }
    }
    let _ = pooled.member_mechanisms(0);
    let _ = pooled.joint_law(&[0], usize::from(r.byte()), &ctx);
    if let Ok(export) = pooled.export(&ctx) {
        let _ = consume_mechanism_revision_artifact(
            &export.bytes,
            Some(&export.premises_digest),
            Some(&ledger),
            &ctx,
        );
    }
}

/// A session over a root and an outcome mechanism whose numbers come from the input, with the
/// ledger that holds its evidence: fit rows, a second fit, held-out rows and the root's rows.
struct Session {
    ledger: EvidenceLedgerSession,
    session: MechanismRevisionSession,
    fit: SourceId,
    second: SourceId,
    held_out: SourceId,
}

fn session(r: &mut Reader) -> Option<Session> {
    let ctx = ExecutionContext::production_default(0);
    let mut ledger = antecedent::StudyBuilder::evidence_ledger();
    let fit = add(&mut ledger, "fit rows", 0..50);
    let second = add(&mut ledger, "second fit rows", 50..100);
    let held_out = add(&mut ledger, "held-out rows", 100..150);
    let root_rows = add(&mut ledger, "root rows", 150..200);
    let request = MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms: vec![
            root(root_rows),
            outcome("pop", r.float(), r.float(), r.float(), "fit:Y", fit),
        ],
        edges: vec![("X".into(), "Y".into())],
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    };
    let composition = StudyBuilder::mechanism_composition(request, &ctx).ok()?;
    let session = MechanismRevisionSession::introduce(composition).ok()?;
    Some(Session { ledger, session, fit, second, held_out })
}

fn at_one() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] }],
    }
}

/// Stack two alternatives on validation rows from the input, and query what was admitted.
fn stacking(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let flags = r.byte();
    let Some(mut s) = session(r) else {
        return;
    };
    let Ok(report) = s.session.add_alternative(
        "Y",
        outcome("pop", r.float(), r.float(), r.float(), "fit:Y:alt", s.second),
        &RevisionOptions::default(),
    ) else {
        return;
    };
    let Some(&alt) = report.versions().first() else {
        return;
    };
    let Some(current) = s.session.version_of("Y") else {
        return;
    };
    let Ok(first) = s.session.composition().cloned() else {
        return;
    };
    let Ok(second) = s.session.composition_with(&[alt], &ctx) else {
        return;
    };
    let mut candidates = vec![
        StackCandidate { label: "first".into(), composition: first, version: Some(current) },
        StackCandidate { label: "second".into(), composition: second, version: Some(alt) },
    ];
    if flags & 1 != 0 {
        candidates.truncate(1 + usize::from(flags >> 6 & 1));
    }
    if flags & 2 != 0 {
        candidates[0].label.clear();
        candidates.last_mut().expect("a candidate").label.clear();
    }
    let rows = usize::from(r.byte() % 9);
    let ragged = usize::from(flags >> 2 & 3);
    let x: Vec<f64> = (0..rows).map(|_| r.float()).collect();
    let y: Vec<f64> = (0..rows + ragged).map(|_| r.float()).collect();
    // Regimes from the input: a count that may differ from the rows, a variable the models do
    // not have, one that fixes every variable, and any value.
    let regimes: Vec<Vec<(String, f64)>> = (0..rows + usize::from(r.byte() % 3 == 0))
        .map(|_| match r.byte() % 4 {
            0 => Vec::new(),
            1 => vec![("X".to_owned(), r.float())],
            2 => vec![("X".to_owned(), r.float()), ("Y".to_owned(), r.float())],
            _ => vec![("W".to_owned(), r.float())],
        })
        .collect();
    let validation = match flags >> 4 & 3 {
        0 if flags & 64 != 0 && flags & 1 == 0 => StackValidation::GaussianInterventional {
            table: SampleTable { variables: vec!["X".into(), "Y".into()], columns: vec![x, y] },
            regimes,
        },
        0 => StackValidation::Gaussian(SampleTable {
            variables: vec!["X".into(), "Y".into()],
            columns: vec![x, y],
        }),
        1 => StackValidation::Gaussian(SampleTable {
            variables: vec!["X".into(), "Y".into()],
            columns: vec![x],
        }),
        2 => {
            let level = |v: f64| format!("{}", v.to_bits() % 3);
            let body = x.iter().zip(&y).map(|(a, b)| vec![level(*a), level(*b)]).collect();
            match FiniteValidationRows::new(vec!["X".into(), "Y".into()], body) {
                Ok(rows) => StackValidation::Finite(rows),
                Err(_) => return,
            }
        }
        _ => StackValidation::Gaussian(SampleTable {
            variables: vec!["Y".into(), "Z".into()],
            columns: vec![y, x],
        }),
    };
    let memberships = if flags & 128 == 0 {
        vec![
            EvidenceMembership::new(EvidenceRole::Fit, [s.fit, s.second]),
            EvidenceMembership::new(EvidenceRole::Validation, [s.held_out]),
        ]
    } else {
        vec![EvidenceMembership::new(EvidenceRole::Validation, [s.fit])]
    };
    let config = StackingConfig::new(usize::from(r.byte() % 5), u64::from(r.byte()));
    let Ok(stacked) = s.session.stack(candidates, validation, memberships, &s.ledger, config, &ctx)
    else {
        return;
    };
    let _ = stacked.weights();
    let _ = stacked.mixture_mean_contrast(&at_one());
    invariants::checked(stacked.contrast_interval(&at_one(), f64::from(r.byte()) / 255.0));
    let _ = stacked.sample(&[("X", r.float())], usize::from(r.byte() % 5), &ctx);
    let state = StackedDecisionState::MeanContrast {
        contrast: at_one(),
        uncertainty: StateUncertainty::PointOnly,
    };
    let _ = StackedMechanismComposition::decision_prior(
        &stacked,
        &state,
        StackedPriorConfig::new(usize::from(r.byte() % 4)),
        &ctx,
    );
    let query = StackedQueryWire::ContrastInterval {
        outcome: "Y".into(),
        arms: vec![(1.0, vec![("X".into(), r.float())])],
        level: 0.9,
    };
    if let Ok(export) = stacked.export(query, &ctx) {
        let _ = consume_mechanism_revision_artifact(
            &export.bytes,
            Some(&export.premises_digest),
            Some(&s.ledger),
            &ctx,
        );
    }
}

/// Each session entry with numbers, versions and contexts from the input.
fn session_entries(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(0);
    let flags = r.byte();
    let Some(mut s) = session(r) else {
        return;
    };
    let options = RevisionOptions::default();
    let refit = MechanismRefit {
        variable_id: if flags & 1 == 0 { "Y".into() } else { "Z".into() },
        source: MechanismSource::FittedLinear {
            intercept: r.float(),
            sigma: r.float(),
            coefficients: vec![("X".into(), r.float())],
        },
        artifact_id: "fit:Y:again".into(),
        evidence_id: s.second.to_hex(),
        uncertainty: None,
    };
    let _ = s.session.refit(vec![refit], None, &options, &ctx);
    let context = RevisionContext {
        population_id: if flags & 2 == 0 { "pop_b".into() } else { "pop".into() },
        regime_id: "observational".into(),
    };
    let child = s
        .session
        .specialize(
            if flags & 4 == 0 { "Y" } else { "X" },
            context,
            outcome("pop_b", r.float(), r.float(), r.float(), "fit:Y:b", s.second),
            &options,
        )
        .ok()
        .and_then(|report| report.versions().first().copied());
    let alt = s
        .session
        .add_alternative(
            "Y",
            outcome("pop", r.float(), r.float(), r.float(), "fit:Y:alt", s.held_out),
            &options,
        )
        .ok()
        .and_then(|report| report.versions().first().copied());
    let live = s.session.version_of("Y");
    let pick = |choice: u8| match choice % 4 {
        0 => live,
        1 => child,
        2 => alt,
        _ => None,
    };
    if let (Some(a), Some(b)) = (pick(flags >> 3), pick(flags >> 5)) {
        let _ = s.session.supersede(a, b, &options, &ctx);
        let _ = s.session.merge(
            vec![a, b],
            outcome("pop", r.float(), r.float(), r.float(), "fit:Y:merged", s.fit),
            &options,
            &ctx,
        );
    }
    if let Some(target) = pick(flags >> 1) {
        let _ = s.session.retire(target, &options);
    }
    let _ = s.session.composition();
    let _ = s.session.scene(Vec::new());
}

/// The proposals of a structure whose variables, marks, lags and sources come from the input, and
/// the acceptance of each with numbers from the input.
fn proposals(r: &mut Reader) {
    let Some(mut s) = session(r) else { return };
    let ctx = ExecutionContext::production_default(0);
    let names = ["X", "Y", "W"];
    let marks = [
        DiscoveredMark::Tail,
        DiscoveredMark::Arrow,
        DiscoveredMark::Circle,
        DiscoveredMark::Conflict,
    ];
    let flags = r.byte();
    let count = usize::from(r.byte() % 5);
    let mut edges = Vec::new();
    for _ in 0..count {
        let end = |r: &mut Reader| DiscoveredEndpoint {
            variable_id: names[usize::from(r.byte() % 3)].to_owned(),
            lag: u32::from(r.byte() % 3),
            mark: marks[usize::from(r.byte() % 4)],
        };
        let (a, b) = (end(r), end(r));
        edges.push(DiscoveredEdge { a, b, settled: r.byte() % 2 == 0 });
    }
    let structure = DiscoveredStructureView {
        variables: vec!["X".into(), "Y".into()],
        edges,
        search_incomplete: flags & 1 == 1,
        orientation_conflict: flags & 2 == 2,
        population_id: (flags & 4 == 4).then(|| "other".to_owned()),
    };
    let sources: Vec<SourceId> = match flags >> 3 & 3 {
        0 => vec![s.fit],
        1 => vec![s.second, s.held_out],
        2 => Vec::new(),
        _ => vec![s.held_out, s.held_out],
    };
    let passes = u32::from(r.byte());
    let Ok(report) =
        s.session.propose_from_discovery(&structure, &sources, passes, &s.ledger, &ctx)
    else {
        return;
    };
    for proposal in report.proposals() {
        let _ = (proposal.id(), proposal.obligations(), proposal.equivalent());
        let inputs: Vec<MechanismInput> = proposal
            .changes()
            .iter()
            .map(|_| outcome("pop", r.float(), r.float(), r.float(), "fit:proposal", s.fit))
            .collect();
        let options = RevisionOptions { ledger: Some(&s.ledger), ..RevisionOptions::default() };
        let _ = s.session.accept_proposal(proposal, inputs, &options, &ctx);
    }
    let _ = report.refusals();
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    match selector % 7 {
        0 => {
            if let Ok(wire) = MechanismRevisionArtifactWire::decode(body) {
                let _ = wire.export();
                let _ = wire.consume(None, &ctx);
            }
        }
        1 => {
            let _ = consume_mechanism_revision_artifact(body, None, None, &ctx);
        }
        2 => pooling(&mut Reader(body)),
        3 => stacking(&mut Reader(body)),
        4 => joint_pooling(&mut Reader(body)),
        5 => proposals(&mut Reader(body)),
        _ => session_entries(&mut Reader(body)),
    }
});
