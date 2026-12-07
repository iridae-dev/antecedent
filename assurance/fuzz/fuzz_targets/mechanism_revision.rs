//! Fuzz the mechanism revision entries and the `mechanism_revision_v1` artifact. The first byte
//! selects one entry: the artifact decoders, or a partial pooling of a parent mechanism and one
//! specialization whose estimates, variances and between-context variance come from the input
//! (any float, finite or not). Every input is refused with a typed refusal or admitted; a
//! pooling that is admitted is sealed and consumed again.
#![no_main]

use antecedent::analysis::mechanism_revision::consume_mechanism_revision_artifact;
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRevisionSession, MechanismSource, PoolingMemberSpec,
    RevisionOptions, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::RevisionContext;
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::mechanism_revision_artifact::MechanismRevisionArtifactWire;
use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
use antecedent_model::compose::{Domain, MechanismUncertainty, ParameterTerm, UncertaintyMeaning};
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

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    match selector % 3 {
        0 => {
            if let Ok(wire) = MechanismRevisionArtifactWire::decode(body) {
                let _ = wire.export();
                let _ = wire.consume(None, &ctx);
            }
        }
        1 => {
            let _ = consume_mechanism_revision_artifact(body, None, None, &ctx);
        }
        _ => pooling(&mut Reader(body)),
    }
});
