//! Hand-derived oracles for the joint partial pooling of related mechanisms over ordered
//! parameter coordinates.
//!
//! The model: context `u` reports an estimate vector `y_u` with known covariance `V_u`; the
//! context's parameters are `theta_u ~ N(mu, T)` with a flat prior on the common mean `mu`.
//! With own weight `B_u = T (V_u + T)^-1` the posterior of `theta_u` has mean
//! `B_u y_u + (I - B_u) mu_hat`, where `mu_hat = (sum_u (V_u + T)^-1)^-1 sum_u (V_u + T)^-1 y_u`
//! has covariance `(sum_u (V_u + T)^-1)^-1`, and the covariance between the parameters of
//! contexts `u` and `w` is created by the common mean.
//!
//! Every expected number below is written from these formulas (rational values worked by hand,
//! the correlated example derived independently by inverting the `4 x 4` joint precision
//! `[[A, C], [C, A]]`); nothing is read back from the library.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent::analysis::mechanism_revision::{
    ConsumedRevisionPayload, JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    consume_mechanism_revision_artifact,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRefit, MechanismRevisionSession, MechanismSource,
    PoolingMemberSpec, RevisionOptions, RevisionVerification, SourceRevision, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{MechanismVersionId, RevisionContext};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::reason_details::mechanism_revision as reason;
use antecedent_design::decision_artifact::contract_to_json;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::design_ranking_artifact::AlignedDecisionPriorWire;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::distribution_artifact::DistributionArtifact;
use antecedent_io_core::retained_artifact::RetainedArtifactIdentity;
use serde_json::json;

use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io_core::mechanism_revision_artifact::{
    MechanismRevisionArtifactWire, RevisionPayloadWire, mechanism_revision_identity,
};
use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
use antecedent_model::compose::{
    ContrastArm, CrossCovarianceBlock, Domain, MeanContrast, MechanismUncertainty, ParameterTerm,
    TabularRow, UncertaintyMeaning,
};

const TOL: f64 = 1e-9;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn near_all(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        near(*x, *y);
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

/// A fitted linear-Gaussian mechanism with the reported covariance over its parameters.
fn mechanism(
    variable: &str,
    population: &str,
    parents: &[(&str, f64)],
    intercept: f64,
    covariance: Option<Vec<f64>>,
    evidence: SourceId,
    artifact: &str,
) -> MechanismInput {
    let mut terms = vec![ParameterTerm::Intercept];
    terms.extend(parents.iter().map(|(p, _)| ParameterTerm::Coefficient((*p).to_owned())));
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable, population),
            parents: parents.iter().map(|(p, _)| quantity(p, population)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept,
            sigma: 1.0,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: covariance.map(|covariance| MechanismUncertainty {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: terms,
            covariance,
        }),
        latent_loadings: Vec::new(),
    }
}

/// A binary table `P(Y = 1) = p_one` with no parents.
fn table(population: &str, p_one: f64, artifact: &str, evidence: SourceId) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let mut declaration = MechanismDeclaration {
        output: quantity("Y", population),
        parents: Vec::new(),
        conditioning_variable_ids: Vec::new(),
        origin: MechanismOriginKind::Declared,
        artifact_id: artifact.into(),
        evidence_id: evidence.to_hex(),
        latent_causes: Vec::new(),
    };
    declaration.output.units = "category".into();
    MechanismInput {
        declaration,
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: vec![TabularRow {
                parent_levels: Vec::new(),
                probabilities: vec![("0".into(), 1.0 - p_one), ("1".into(), p_one)],
            }],
        },
        output_support: Domain::Levels(levels),
        parent_domains: Vec::default(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn composition_request(
    mechanisms: Vec<MechanismInput>,
    population: &str,
    dependence: DependenceInput,
) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for parent in &m.declaration.parents {
            edges.push((parent.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    MechanismCompositionRequest {
        target_population_id: population.into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence,
        admit_declared_mechanisms: false,
    }
}

fn independent() -> DependenceInput {
    DependenceInput::IndependentByDesign {
        justification: "estimated from disjoint evidence".into(),
    }
}

/// Seal the premises digest over an edited artifact, as a hostile producer would.
fn reseal(wire: &mut MechanismRevisionArtifactWire) {
    wire.premises_digest = mechanism_revision_identity(
        &wire.lineage,
        &wire.lineage_identity,
        &wire.memberships,
        &wire.payload,
    )
    .unwrap();
}

fn details(refusal: &antecedent::MechanismCompositionRefusal) -> Vec<&str> {
    refusal.details()
}

// ------------------------------------------------------------------------------- the ledger

struct Fixture {
    ledger: EvidenceLedgerSession,
    /// Disjoint sources: one per context, then one for the root mechanism.
    disjoint: Vec<SourceId>,
    /// Rows shared with the first two sources.
    overlap: SourceId,
    /// A source whose rows were never listed.
    undeclared: SourceId,
}

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

fn fixture() -> Fixture {
    let mut ledger = StudyBuilder::evidence_ledger();
    let disjoint: Vec<SourceId> = (0..5_u64)
        .map(|i| add(&mut ledger, &format!("context {i} rows"), i * 100..(i + 1) * 100))
        .collect();
    let overlap = add(&mut ledger, "rows shared with contexts 0 and 1", 50..150);
    let undeclared = ledger
        .add_source(SourceDeclaration::new("rows never listed", SourceKind::ObservationSet))
        .unwrap();
    Fixture { ledger, disjoint, overlap, undeclared }
}

// ------------------------------------------------------------------- one pooled mechanism, Y

/// A session whose live `Y` is context 0, with one specialization per further context. Every
/// context reports the parameter vector `(intercept, coefficient on X)` and its covariance.
struct Contexts {
    session: MechanismRevisionSession,
    parent: MechanismVersionId,
    children: Vec<MechanismVersionId>,
    covariances: Vec<Vec<f64>>,
}

fn contexts(fx: &Fixture, estimates: &[[f64; 2]], covariances: &[Vec<f64>]) -> Contexts {
    let root = mechanism("X", "pop", &[], 0.0, None, fx.disjoint[4], "fit:X");
    let y0 = mechanism(
        "Y",
        "pop",
        &[("X", estimates[0][1])],
        estimates[0][0],
        Some(covariances[0].clone()),
        fx.disjoint[0],
        "fit:Y",
    );
    let composition = StudyBuilder::mechanism_composition(
        composition_request(vec![root, y0], "pop", independent()),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let mut children = Vec::new();
    for i in 1..estimates.len() {
        let population = format!("pop_{i}");
        let input = mechanism(
            "Y",
            &population,
            &[("X", estimates[i][1])],
            estimates[i][0],
            Some(covariances[i].clone()),
            fx.disjoint[i],
            &format!("fit:Y:{i}"),
        );
        let context =
            RevisionContext { population_id: population, regime_id: "observational".into() };
        children.push(
            session
                .specialize("Y", context, input, &RevisionOptions::default())
                .unwrap()
                .versions()[0],
        );
    }
    Contexts { session, parent, children, covariances: covariances.to_vec() }
}

fn spec(version: MechanismVersionId, evidence: SourceId) -> PoolingMemberSpec {
    PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    }
}

impl Contexts {
    fn joint(&self, between: JointBetweenSpec) -> JointPoolingSpec {
        JointPoolingSpec {
            coordinates: None,
            between,
            covariance_id: "between_context_covariance".into(),
            members: self
                .covariances
                .iter()
                .map(|v| JointMemberSpec {
                    more_versions: Vec::new(),
                    within: JointWithinSpec::Supplied(v.clone()),
                    evidence_dependence: None,
                })
                .collect(),
        }
    }

    fn request(
        &self,
        fx: &Fixture,
        exchangeability: Exchangeability,
        joint: JointPoolingSpec,
    ) -> MechanismPoolingRequest {
        MechanismPoolingRequest {
            parent: spec(self.parent, fx.disjoint[0]),
            children: self
                .children
                .iter()
                .enumerate()
                .map(|(i, version)| spec(*version, fx.disjoint[i + 1]))
                .collect(),
            exchangeability,
            assumption_id: Some("regions_are_exchangeable".into()),
            tau: TauTreatment::Reml,
            continuity: ContinuityHandling::Refuse,
            joint: Some(joint),
        }
    }

    fn pool(
        &self,
        fx: &Fixture,
        exchangeability: Exchangeability,
        between: JointBetweenSpec,
    ) -> antecedent::PooledMechanismSet {
        self.session
            .pool(&self.request(fx, exchangeability, self.joint(between)), &fx.ledger, &ctx())
            .expect("independent contexts under a declared assumption pool")
    }
}

fn diag2(a: f64, b: f64) -> Vec<f64> {
    vec![a, 0.0, 0.0, b]
}

fn correlated() -> Vec<f64> {
    vec![2.0, 1.0, 1.0, 2.0]
}

// ----------------------------------------------------------------------------------- item 1

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_diagonal_covariance_reduces_to_the_scalar_pooling_of_each_coordinate() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = contexts(&fx, &[[1.0, 10.0], [3.0, 6.0]], &[diag2(1.0, 4.0), diag2(3.0, 4.0)]);
    let pooled =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(1.0, 4.0)));
    // Coordinate 1: weights (1/2, 1/4), common mean 5/3, own weights (1/2, 1/4).
    // Coordinate 2: weights (1/8, 1/8), common mean 8, own weight 1/2.
    let (mean0, cov0) = pooled.joint().expect("a joint pooling").posterior(0).unwrap();
    let (mean1, cov1) = pooled.joint().expect("a joint pooling").posterior(1).unwrap();
    near_all(&mean0, &[4.0 / 3.0, 9.0]);
    near_all(&mean1, &[2.0, 7.0]);
    near_all(&cov0, &[5.0 / 6.0, 0.0, 0.0, 3.0]);
    near_all(&cov1, &[3.0 / 2.0, 0.0, 0.0, 3.0]);
    near_all(
        &pooled.joint().expect("a joint pooling").cross_covariance(0, 1).unwrap(),
        &[0.5, 0.0, 0.0, 1.0],
    );
    let (common, common_covariance) = pooled.joint().expect("a joint pooling").common_mean();
    near_all(common, &[5.0 / 3.0, 8.0]);
    near_all(common_covariance, &[4.0 / 3.0, 0.0, 0.0, 4.0]);
    near_all(
        pooled.joint().expect("a joint pooling").own_weights(0).unwrap(),
        &[0.5, 0.0, 0.0, 0.5],
    );
    near_all(
        pooled.joint().expect("a joint pooling").own_weights(1).unwrap(),
        &[0.25, 0.0, 0.0, 0.5],
    );
}

// ----------------------------------------------------------------------------------- item 2, 3

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_correlated_two_parameter_example_has_the_independently_derived_posterior() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = contexts(&fx, &[[1.0, 0.0], [0.0, 1.0]], &[correlated(), correlated()]);
    let pooled =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    let (common, common_covariance) = pooled.joint().expect("a joint pooling").common_mean();
    near_all(common, &[0.5, 0.5]);
    near_all(common_covariance, &[2.0, 0.5, 0.5, 2.0]);
    let weights = [8.0 / 15.0, -2.0 / 15.0, -2.0 / 15.0, 8.0 / 15.0];
    near_all(pooled.joint().expect("a joint pooling").own_weights(0).unwrap(), &weights);
    let (mean0, cov0) = pooled.joint().expect("a joint pooling").posterior(0).unwrap();
    let (mean1, cov1) = pooled.joint().expect("a joint pooling").posterior(1).unwrap();
    near_all(&mean0, &[5.0 / 6.0, 1.0 / 6.0]);
    near_all(&mean1, &[1.0 / 6.0, 5.0 / 6.0]);
    let within = [22.0 / 15.0, 19.0 / 30.0, 19.0 / 30.0, 22.0 / 15.0];
    near_all(&cov0, &within);
    near_all(&cov1, &within);
    near_all(
        &pooled.joint().expect("a joint pooling").cross_covariance(0, 1).unwrap(),
        &[8.0 / 15.0, 11.0 / 30.0, 11.0 / 30.0, 8.0 / 15.0],
    );
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn evidence_about_one_parameter_informs_another() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = contexts(&fx, &[[1.0, 0.0], [-1.0, 0.0]], &[correlated(), correlated()]);
    let pooled =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    // Both contexts observed the second coordinate at 0; the scalar route gives (1/2, 0).
    let (mean0, cov0) = pooled.joint().expect("a joint pooling").posterior(0).unwrap();
    let (mean1, _) = pooled.joint().expect("a joint pooling").posterior(1).unwrap();
    near_all(&mean0, &[8.0 / 15.0, -2.0 / 15.0]);
    near_all(&mean1, &[-8.0 / 15.0, 2.0 / 15.0]);
    near_all(&cov0, &[22.0 / 15.0, 19.0 / 30.0, 19.0 / 30.0, 22.0 / 15.0]);
}

// ----------------------------------------------------------------------------------- item 5

/// The decision contract (hold: 0, act: `x_a x_b`) over the first member's two pooled parameters,
/// the pooled joint law as its retained belief, and the ranking request that names them.
struct DecisionOverLaw {
    decision: serde_json::Value,
    state: serde_json::Value,
    prior_id: String,
    rows: Vec<[f64; 2]>,
}

fn decision_over(law: &DistributionArtifact) -> DecisionOverLaw {
    let columns: Vec<ScientificQuantity> = law
        .quantities()
        .iter()
        .cloned()
        .map(|q| ScientificQuantity::try_from(q).unwrap())
        .collect();
    let action = |id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs,
        utility,
    };
    let product =
        UtilityExpr::Mul(Box::new(UtilityExpr::Input(0)), Box::new(UtilityExpr::Input(1)));
    let contract = DecisionContract {
        actions: vec![
            action(
                "hold",
                vec![columns[0].clone()],
                UtilityExpr::Mul(
                    Box::new(UtilityExpr::Input(0)),
                    Box::new(UtilityExpr::Const(0.0)),
                ),
            ),
            action("act", columns.clone(), product),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: columns[0].population_id.clone(),
        horizon: columns[0].horizon,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let bytes = law.to_bytes("design-ranking-prior").unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes).to_hex();
    let aligned = AlignedDecisionPriorWire {
        contract: contract_to_json(&contract).unwrap(),
        retained_identity: retained.clone(),
        artifact: bytes,
        identity: law.metadata().identity.clone(),
    };
    let state = serde_json::to_value(ScientificQuantityWire::from(&columns[0])).unwrap();
    let rows: Vec<[f64; 2]> = law.draws().chunks_exact(2).map(|r| [r[0], r[1]]).collect();
    let states: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    DecisionOverLaw {
        decision: json!({
            "contract_identity": contract.identity().unwrap(),
            "state_quantity": state,
            "utility_unit": "utility",
            "action_ids": ["hold", "act"],
            "aligned_prior": serde_json::to_value(&aligned).unwrap(),
            "prior": {"kind": "draws", "states": states},
        }),
        state,
        prior_id: retained,
        rows,
    }
}

fn ranking_request(
    over: &DecisionOverLaw,
    provider: &serde_json::Value,
    sample_size: u64,
) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": over.decision,
        "candidates": [{
            "semantic_id": "study",
            "sample_size": sample_size,
            "cost": {"amount": 0.0, "unit": "utility"},
            "signal": {
                "prior_id": over.prior_id,
                "state_quantity": over.state,
                "observation_quantity": over.state,
                "rng_seed": 7,
                "evidence_lineage": ["follow-up"],
                "conditional_independence": "iid_given_state",
            },
            "provider": provider,
        }],
        "cost_map": {"cost_unit": "utility", "utility_unit": "utility", "utility_per_cost": 1.0},
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "monte_carlo": {
            "min_batches": 4,
            "max_batches": 4,
            "batch_size": 8,
            "rank_uncertainty_threshold": 0.0,
        },
    }))
    .unwrap()
}

/// The value of acting on a belief over the rows, written out directly: `hold` pays 0 and `act`
/// pays `x_a x_b`, so the best action is worth `max(0, sum_k w_k a_k b_k)`.
fn best_of(weights: &[f64], rows: &[[f64; 2]]) -> f64 {
    weights.iter().zip(rows).map(|(w, r)| w * r[0] * r[1]).sum::<f64>().max(0.0)
}

/// A two-valued finite signal about the rows: the provider attests `P(y = 1 | row)` as
/// `chance[row]`, so the ranking updates the retained masses over the two enumerated outcomes.
fn finite_signal(rows: &[[f64; 2]], chance: &[f64]) -> serde_json::Value {
    json!({
        "kind": "external",
        "provider_id": "design-engine",
        "object_id": "finite-likelihood",
        "version_id": "v1",
        "snapshot_id": "snapshot",
        "attestor": "lab-qa",
        "law": {
            "mode": "likelihood",
            "states": rows.iter().map(|r| r[0]).collect::<Vec<f64>>(),
            "statistics": [0.0, 1.0],
            "probabilities": [
                chance.iter().map(|c| 1.0 - c).collect::<Vec<f64>>(),
                chance.to_vec(),
            ],
        },
    })
}

/// EVSI of that signal by enumeration: each outcome's unnormalised best value, with the row
/// masses reweighted by hand, less the prior value.
fn enumerated_evsi(rows: &[[f64; 2]], chance: &[f64]) -> f64 {
    let n = rows.len() as f64;
    let high: Vec<f64> = chance.iter().map(|c| c / n).collect();
    let low: Vec<f64> = chance.iter().map(|c| (1.0 - c) / n).collect();
    best_of(&high, rows) + best_of(&low, rows) - best_of(&vec![1.0 / n; rows.len()], rows)
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_nonlinear_decision_depends_on_the_retained_covariance() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    // The contract (hold: 0, act: `x_a x_b`) has expected value E[a b] = m_a m_b + Cov(a, b); the
    // decision is made through the design ranking entry, the route a user calls.
    for (sign, act) in [(1.0_f64, 8.0_f64 / 15.0), (-1.0, -11.0 / 15.0)] {
        let v = vec![2.0, sign, sign, 2.0];
        let c = contexts(&fx, &[[1.0, -0.1], [1.0, -0.1]], &[v.clone(), v]);
        let pooled = c.pool(
            &fx,
            Exchangeability::ParentAndChildren,
            JointBetweenSpec::Fixed(diag2(2.0, 2.0)),
        );
        let (mean, covariance) = pooled.joint().expect("a joint pooling").posterior(0).unwrap();
        near_all(&mean, &[1.0, -0.1]);
        near(covariance[0], 22.0 / 15.0);
        near(covariance[3], 22.0 / 15.0);
        near(covariance[1], sign * 19.0 / 30.0);
        let law = pooled.joint_law(&[0], 4000, &ctx()).unwrap();
        // A constraint on x_a + x_b has variance 22/15 + 22/15 + 2 Cov.
        let variance = law.covariance(0, 0).unwrap()
            + law.covariance(1, 1).unwrap()
            + 2.0 * law.covariance(0, 1).unwrap();
        assert!((variance - (44.0 / 15.0 + 2.0 * sign * 19.0 / 30.0)).abs() < 1e-6);
        let over = decision_over(&law);
        let chance = vec![0.5; over.rows.len()];
        let evaluated =
            evaluate(ranking_request(&over, &finite_signal(&over.rows, &chance), 1), &ctx())
                .unwrap();
        let report = evaluated.report();
        // Acting is worth E[a b] = m_a m_b + Cov(a, b) now, and holding 0 when that is negative.
        assert!((report.prior_expected_utility - act.max(0.0)).abs() < 1e-6);
        // Perfect information picks the better action on every row.
        let n = over.rows.len() as f64;
        let perfect: f64 = over.rows.iter().map(|r| (r[0] * r[1]).max(0.0)).sum::<f64>() / n;
        let evpi = perfect - act.max(0.0);
        assert!(
            (report.candidates[0].evpi - evpi).abs() < 1e-6,
            "{} vs {evpi}",
            report.candidates[0].evpi
        );
    }
}

/// The belief of the first correlated example, five equally weighted rows of the pooled joint
/// law, ranks a two-valued finite signal about `x_a` by the enumerated EVSI, and the covariance
/// matters: the rows of the opposite correlation value the same signal differently.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn design_ranking_values_the_pooled_joint_law_as_its_belief() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let mut evsi = Vec::new();
    for sign in [1.0, -1.0] {
        let v = vec![2.0, sign, sign, 2.0];
        let c = contexts(&fx, &[[1.0, -0.1], [1.0, -0.1]], &[v.clone(), v]);
        let pooled = c.pool(
            &fx,
            Exchangeability::ParentAndChildren,
            JointBetweenSpec::Fixed(diag2(2.0, 2.0)),
        );
        let law = pooled.joint_law(&[0], 5, &ctx()).unwrap();
        let over = decision_over(&law);
        // The signal reports 1 with probability 0.9 on a row where acting pays (`x_a x_b > 0`)
        // and 0.1 where it does not, so it is informative about the decision whichever rows the
        // joint law's stream supplies.
        let chance: Vec<f64> =
            over.rows.iter().map(|r| if r[0] * r[1] > 0.0 { 0.9 } else { 0.1 }).collect();
        let provider = finite_signal(&over.rows, &chance);
        let evaluated = evaluate(ranking_request(&over, &provider, 1), &ctx()).unwrap();
        let row = &evaluated.report().candidates[0];
        let hand = enumerated_evsi(&over.rows, &chance);
        assert!((row.evsi - hand).abs() < 1e-9, "{} vs {hand}", row.evsi);
        let weights = vec![1.0 / over.rows.len() as f64; over.rows.len()];
        assert!(
            (evaluated.report().prior_expected_utility - best_of(&weights, &over.rows)).abs()
                < 1e-9
        );
        let perfect: f64 =
            over.rows.iter().map(|r| (r[0] * r[1]).max(0.0)).sum::<f64>() / over.rows.len() as f64;
        assert!((row.evpi - (perfect - best_of(&weights, &over.rows))).abs() < 1e-9);
        // A signal that does not name the retained belief is refused.
        let mut foreign = ranking_request(&over, &provider, 1);
        foreign.candidates[0].signal.prior_id = "another-belief".into();
        let refused = evaluate(foreign, &ctx()).expect_err("refused");
        assert!(
            matches!(
                &refused,
                antecedent::analysis::design_ranking::DesignRankingError::SignalBeliefMismatch(_)
            ),
            "{refused:?}"
        );
        assert_eq!(
            refused.refusal().map(|refusal| refusal.detail),
            Some(
                antecedent_core::reason_details::design_ranking::SIGNAL_BELIEF_MISMATCH.to_owned()
            )
        );
        evsi.push(row.evsi);
    }
    assert!((evsi[0] - evsi[1]).abs() > 1e-3, "{evsi:?}");
}

// ----------------------------------------------------------------------------------- item 6

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
#[allow(clippy::too_many_lines, reason = "each refusal is named beside the input that triggers it")]
fn incompatible_coordinates_invalid_covariance_and_overlapping_evidence_are_refused() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let mut c = contexts(&fx, &[[1.0, 0.0], [0.0, 1.0]], &[correlated(), correlated()]);
    // Contexts fitted on rows the parent shares, and on rows that were never listed: a pooling
    // names the evidence its members were fitted on, so these are made with that evidence.
    let mut extra_context = |population: &str, evidence: SourceId| {
        let input = mechanism(
            "Y",
            population,
            &[("X", 1.0)],
            0.0,
            Some(correlated()),
            evidence,
            &format!("fit:Y:{population}"),
        );
        let context = RevisionContext {
            population_id: population.to_owned(),
            regime_id: "observational".into(),
        };
        c.session.specialize("Y", context, input, &RevisionOptions::default()).unwrap().versions()
            [0]
    };
    let overlapping_version = extra_context("pop_shared", fx.overlap);
    let unlisted_version = extra_context("pop_unlisted", fx.undeclared);
    let refused = |request: MechanismPoolingRequest, ledger: &EvidenceLedgerSession| {
        c.session.pool(&request, ledger, &ctx()).expect_err("a refused joint pooling")
    };
    let base = |between: JointBetweenSpec| {
        c.request(&fx, Exchangeability::ParentAndChildren, c.joint(between))
    };
    let fixed = |values: Vec<f64>| base(JointBetweenSpec::Fixed(values));

    // The between-context covariance: shape, non-finite, asymmetric, indefinite.
    let r = refused(fixed(vec![2.0, 0.0, 2.0]), &fx.ledger);
    assert!(details(&r).contains(&reason::JOINT_POOLING_COVARIANCE_SHAPE));
    let r = refused(fixed(vec![2.0, 0.0, 0.0, f64::NAN]), &fx.ledger);
    assert!(details(&r).contains(&reason::JOINT_POOLING_COVARIANCE_NOT_FINITE));
    let r = refused(fixed(vec![2.0, 0.1, 0.0, 2.0]), &fx.ledger);
    assert!(details(&r).contains(&reason::JOINT_POOLING_COVARIANCE_NOT_SYMMETRIC));
    let r = refused(fixed(vec![1.0, 1.1, 1.1, 1.0]), &fx.ledger);
    assert!(details(&r).contains(&reason::JOINT_POOLING_COVARIANCE_NOT_PSD));

    // Coordinates repeated.
    let mut repeated = c.joint(JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    let coordinate = antecedent_model::compose::ParameterId {
        mechanism: "Y".into(),
        term: ParameterTerm::Intercept,
    };
    repeated.coordinates = Some(vec![coordinate.clone(), coordinate]);
    let r = refused(c.request(&fx, Exchangeability::ParentAndChildren, repeated), &fx.ledger);
    assert!(details(&r).contains(&reason::JOINT_POOLING_COORDINATES_INCOMPATIBLE));

    // A declared dependence between the contexts' evidence.
    let mut dependent = c.joint(JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    dependent.members[1].evidence_dependence = Some("the contexts share a protocol".into());
    let r = refused(c.request(&fx, Exchangeability::ParentAndChildren, dependent), &fx.ledger);
    assert!(details(&r).contains(&reason::JOINT_POOLING_DEPENDENCE_UNSUPPORTED));

    // Undeclared exchangeability.
    let mut undeclared = base(JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    undeclared.assumption_id = None;
    let r = refused(undeclared, &fx.ledger);
    assert!(details(&r).contains(&reason::POOLING_EXCHANGEABILITY_UNDECLARED));

    // A shared observation and an undecidable overlap.
    let mut shared = base(JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    shared.children = vec![spec(overlapping_version, fx.overlap)];
    let r = refused(shared, &fx.ledger);
    assert!(details(&r).contains(&reason::POOLING_EVIDENCE_DOUBLE_COUNTED));
    let mut unknown = base(JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    unknown.children = vec![spec(unlisted_version, fx.undeclared)];
    let r = refused(unknown, &fx.ledger);
    assert!(details(&r).contains(&reason::POOLING_EVIDENCE_OVERLAP_UNKNOWN));

    // The sum of the within-context and between-context covariances is singular.
    let singular = contexts(
        &fx,
        &[[1.0, 0.0], [0.0, 1.0]],
        &[vec![1.0, 1.0, 1.0, 1.0], vec![1.0, 1.0, 1.0, 1.0]],
    );
    let r = singular
        .session
        .pool(
            &singular.request(
                &fx,
                Exchangeability::ParentAndChildren,
                singular.joint(JointBetweenSpec::Fixed(vec![0.0; 4])),
            ),
            &fx.ledger,
            &ctx(),
        )
        .expect_err("a singular covariance sum");
    assert!(details(&r).contains(&reason::JOINT_POOLING_COVARIANCE_SINGULAR));

    // A tabular mechanism is not a linear-Gaussian one.
    let mut tabular =
        composition_request(vec![table("pop", 0.3, "fit:Y", fx.disjoint[0])], "pop", independent());
    tabular.admit_declared_mechanisms = true;
    let mut tabular_session = MechanismRevisionSession::introduce(
        StudyBuilder::mechanism_composition(tabular, &ctx()).unwrap(),
    )
    .unwrap();
    let tabular_parent = tabular_session.version_of("Y").unwrap();
    let tabular_child = tabular_session
        .specialize(
            "Y",
            RevisionContext { population_id: "pop_1".into(), regime_id: "observational".into() },
            table("pop_1", 0.4, "fit:Y:1", fx.disjoint[1]),
            &RevisionOptions::default(),
        )
        .unwrap()
        .versions()[0];
    let one = |value: f64| JointMemberSpec {
        more_versions: Vec::new(),
        within: JointWithinSpec::Supplied(vec![value]),
        evidence_dependence: None,
    };
    let r = tabular_session
        .pool(
            &MechanismPoolingRequest {
                parent: spec(tabular_parent, fx.disjoint[0]),
                children: vec![spec(tabular_child, fx.disjoint[1])],
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("regions_are_exchangeable".into()),
                tau: TauTreatment::Reml,
                continuity: ContinuityHandling::Refuse,
                joint: Some(JointPoolingSpec {
                    coordinates: None,
                    between: JointBetweenSpec::Fixed(vec![1.0]),
                    covariance_id: "between_context_covariance".into(),
                    members: vec![one(1.0), one(1.0)],
                }),
            },
            &fx.ledger,
            &ctx(),
        )
        .expect_err("a tabular mechanism is not pooled jointly");
    assert!(details(&r).contains(&reason::JOINT_POOLING_FAMILY_UNSUPPORTED));

    // A child that lacks a coefficient the parent has has another parent set: it is another
    // mechanism, not another context of the parent's, so the members are not comparable.
    let lacking = {
        let root = mechanism("X", "pop", &[], 0.0, None, fx.disjoint[4], "fit:X");
        let y0 =
            mechanism("Y", "pop", &[("X", 0.5)], 0.0, Some(correlated()), fx.disjoint[0], "fit:Y");
        let mut session = MechanismRevisionSession::introduce(
            StudyBuilder::mechanism_composition(
                composition_request(vec![root, y0], "pop", independent()),
                &ctx(),
            )
            .unwrap(),
        )
        .unwrap();
        let parent = session.version_of("Y").unwrap();
        let child = session
            .specialize(
                "Y",
                RevisionContext {
                    population_id: "pop_1".into(),
                    regime_id: "observational".into(),
                },
                mechanism("Y", "pop_1", &[], 0.0, Some(vec![1.0]), fx.disjoint[1], "fit:Y:1"),
                &RevisionOptions::default(),
            )
            .unwrap()
            .versions()[0];
        session
            .pool(
                &MechanismPoolingRequest {
                    parent: spec(parent, fx.disjoint[0]),
                    children: vec![spec(child, fx.disjoint[1])],
                    exchangeability: Exchangeability::ParentAndChildren,
                    assumption_id: Some("regions_are_exchangeable".into()),
                    tau: TauTreatment::Reml,
                    continuity: ContinuityHandling::Refuse,
                    joint: Some(JointPoolingSpec {
                        coordinates: None,
                        between: JointBetweenSpec::Fixed(diag2(2.0, 2.0)),
                        covariance_id: "between_context_covariance".into(),
                        members: vec![
                            JointMemberSpec {
                                more_versions: Vec::new(),
                                within: JointWithinSpec::Supplied(correlated()),
                                evidence_dependence: None,
                            },
                            one(1.0),
                        ],
                    }),
                },
                &fx.ledger,
                &ctx(),
            )
            .expect_err("a child lacking a coefficient")
    };
    assert!(details(&lacking).contains(&reason::POOLING_MEMBERS_NOT_COMPARABLE));

    // A refused request leaves the session and ledger as they were.
    let before = c.session.version_of("Y");
    let again =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    assert_eq!(c.session.version_of("Y"), before);
    near_all(
        &again.joint().expect("a joint pooling").posterior(0).unwrap().0,
        &[5.0 / 6.0, 1.0 / 6.0],
    );
}

// ----------------------------------------------------------------------------------- item 7

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_sealed_joint_pooling_replays_in_a_fresh_consumer_and_an_altered_covariance_is_detected() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = contexts(&fx, &[[1.0, 0.0], [0.0, 1.0]], &[correlated(), correlated()]);
    let pooled =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    let export = pooled.export(&ctx()).unwrap();
    let consumed = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
    )
    .unwrap();
    assert_eq!(consumed.premises_digest, export.premises_digest);
    let ConsumedRevisionPayload::JointPooling { result } = consumed.payload else {
        panic!("a joint pooling payload");
    };
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(result.units, 2);
    assert_eq!(result.between_bits, bits(&diag2(2.0, 2.0)));
    assert_eq!(result.common_mean_bits, bits(&[0.5, 0.5]));
    near_all(
        &result.mean_bits.iter().map(|b| f64::from_bits(*b)).collect::<Vec<_>>(),
        &[5.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 5.0 / 6.0],
    );

    // A digest the consumer holds that is not the artifact's is refused.
    let refusal = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&"0".repeat(export.premises_digest.len())),
        None,
        &ctx(),
    )
    .expect_err("another digest");
    assert!(details(&refusal).contains(&reason::ARTIFACT_PREMISES_MISMATCH));

    // An edited between-context covariance entry: the premises digest held refuses it; resealed,
    // the stored result is no longer the replay of the premises.
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::JointPooling { premises, .. } = &mut wire.payload else {
        panic!("a joint pooling payload");
    };
    premises.between_bits[3] ^= 1;
    let edited = wire.export().unwrap();
    let refusal =
        consume_mechanism_revision_artifact(&edited, Some(&export.premises_digest), None, &ctx())
            .expect_err("an edited covariance");
    assert!(details(&refusal).contains(&reason::ARTIFACT_PREMISES_MISMATCH));
    reseal(&mut wire);
    let edited = wire.export().unwrap();
    let refusal = consume_mechanism_revision_artifact(&edited, None, None, &ctx())
        .expect_err("a resealed covariance");
    assert!(details(&refusal).contains(&reason::ARTIFACT_POOLING_MISMATCH));

    // An edited estimate, and an edited stored result.
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::JointPooling { premises, .. } = &mut wire.payload else {
        panic!("a joint pooling payload");
    };
    premises.estimate_bits[0][0] ^= 1;
    reseal(&mut wire);
    let edited = wire.export().unwrap();
    let refusal = consume_mechanism_revision_artifact(&edited, None, None, &ctx())
        .expect_err("a resealed estimate");
    assert!(details(&refusal).contains(&reason::ARTIFACT_POOLING_MISMATCH));
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::JointPooling { result, .. } = &mut wire.payload else {
        panic!("a joint pooling payload");
    };
    result.joint_covariance_bits[0] ^= 1;
    let forged = wire.export().unwrap();
    let refusal =
        consume_mechanism_revision_artifact(&forged, Some(&export.premises_digest), None, &ctx())
            .expect_err("a forged result");
    assert!(details(&refusal).contains(&reason::ARTIFACT_POOLING_MISMATCH));

    // Bytes that do not decode are refused.
    let refusal =
        consume_mechanism_revision_artifact(&export.bytes[..16], None, None, &ctx()).unwrap_err();
    assert!(details(&refusal).contains(&reason::ARTIFACT_UNREPLAYABLE));

    // The ledger is asked again: a pooled source withdrawn since the export is refused.
    let mut withdrawn = fx.ledger.clone();
    withdrawn
        .revise_source(SourceRevision::Withdraw {
            target: fx.disjoint[1],
            reason: "retracted".into(),
        })
        .unwrap();
    assert!(
        consume_mechanism_revision_artifact(
            &export.bytes,
            Some(&export.premises_digest),
            Some(&withdrawn),
            &ctx(),
        )
        .is_err()
    );
}

// ----------------------------------------------------------------------------------- item 8

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn claims_on_a_joint_pooling_are_recomputed_or_withdrawn_when_evidence_changes() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let mut c = contexts(&fx, &[[1.0, 0.0], [0.0, 1.0]], &[correlated(), correlated()]);
    let pooled =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    let claims = |session: &MechanismRevisionSession| {
        vec![
            pooled.claim("pooled", digest(1)),
            session.graph_identified_claim("graph_effect", digest(3), digest(4)),
        ]
    };
    let previous = c.session.scene(claims(&c.session));
    let same =
        RevisionVerification::verify(&previous, &c.session.scene(claims(&c.session)), &fx.ledger)
            .unwrap();
    assert_eq!(same.classify("pooled").unwrap().class.as_str(), "still_valid");

    // A member's source is withdrawn.
    let mut withdrawn = fx.ledger.clone();
    withdrawn
        .revise_source(SourceRevision::Withdraw {
            target: fx.disjoint[1],
            reason: "retracted".into(),
        })
        .unwrap();
    let after = c.session.revalidate(&previous, claims(&c.session), &withdrawn).unwrap();
    assert_eq!(after.classify("pooled").unwrap().class.as_str(), "withdrawn");
    assert_eq!(after.classify("graph_effect").unwrap().class.as_str(), "still_valid");

    // A refit supersedes the parent version the pooling rests on.
    let refit = MechanismRefit {
        variable_id: "Y".into(),
        source: MechanismSource::FittedLinear {
            intercept: 0.0,
            sigma: 1.0,
            coefficients: vec![("X".into(), 2.0)],
        },
        artifact_id: "fit:Y:refit".into(),
        evidence_id: fx.disjoint[0].to_hex(),
        uncertainty: None,
    };
    c.session.refit(vec![refit], None, &RevisionOptions::default(), &ctx()).unwrap();
    let after = c.session.revalidate(&previous, claims(&c.session), &fx.ledger).unwrap();
    assert_eq!(after.classify("pooled").unwrap().class.as_str(), "recompute");
    assert_eq!(after.classify("graph_effect").unwrap().class.as_str(), "still_valid");
}

// ----------------------------------------------------------------------------------- item 9, 10

fn three_contexts(fx: &Fixture, first: [f64; 3], second: [f64; 3]) -> Contexts {
    let quarter = diag2(0.25, 0.25);
    contexts(
        fx,
        &[[first[0], second[0]], [first[1], second[1]], [first[2], second[2]]],
        &[quarter.clone(), quarter.clone(), quarter],
    )
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn an_estimated_diagonal_between_covariance_is_the_scalar_estimate_per_coordinate() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = three_contexts(&fx, [0.0, 1.0, 2.0], [1.0, 1.0, 1.0]);
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::EstimatedReml);
    // Coordinate 1: sample variance 1 less 1/4 is 3/4; coordinate 2 has none and pools fully.
    near_all(pooled.joint().expect("a joint pooling").between_covariance(), &[0.75, 0.0, 0.0, 0.0]);
    let (mean0, cov0) = pooled.joint().expect("a joint pooling").posterior(0).unwrap();
    let (mean1, _) = pooled.joint().expect("a joint pooling").posterior(1).unwrap();
    let (mean2, _) = pooled.joint().expect("a joint pooling").posterior(2).unwrap();
    near_all(&mean0, &[0.25, 1.0]);
    near_all(&mean1, &[1.0, 1.0]);
    near_all(&mean2, &[1.75, 1.0]);
    near(cov0[0], 5.0 / 24.0);
    near(cov0[3], 1.0 / 12.0);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn contexts_around_the_parent_take_the_parent_as_the_prior_of_the_common_mean_jointly() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = contexts(
        &fx,
        &[[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]],
        &[correlated(), correlated(), correlated()],
    );
    let pooled = c.pool(
        &fx,
        Exchangeability::ChildrenAroundParent,
        JointBetweenSpec::Fixed(diag2(2.0, 2.0)),
    );
    let (common, common_covariance) = pooled.joint().expect("a joint pooling").common_mean();
    near_all(common, &[0.0, 0.0]);
    near_all(common_covariance, &[54.0 / 55.0, 21.0 / 55.0, 21.0 / 55.0, 54.0 / 55.0]);
    let (parent, parent_covariance) =
        pooled.joint().expect("a joint pooling").posterior(0).unwrap();
    near_all(&parent, &[0.0, 0.0]);
    near_all(&parent_covariance, &correlated());
    let (child, child_covariance) = pooled.joint().expect("a joint pooling").posterior(1).unwrap();
    near_all(&child, &[8.0 / 15.0, -2.0 / 15.0]);
    near_all(&child_covariance, &[40.0 / 33.0, 79.0 / 165.0, 79.0 / 165.0, 40.0 / 33.0]);
    near_all(
        &pooled.joint().expect("a joint pooling").cross_covariance(1, 2).unwrap(),
        &[46.0 / 165.0, 7.0 / 33.0, 7.0 / 33.0, 46.0 / 165.0],
    );
}

// ----------------------------------------------------------------------------------- item 11

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_joint_law_has_the_pooled_moments_and_the_members_requested() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    let c = contexts(&fx, &[[1.0, 0.0], [0.0, 1.0]], &[correlated(), correlated()]);
    let pooled =
        c.pool(&fx, Exchangeability::ParentAndChildren, JointBetweenSpec::Fixed(diag2(2.0, 2.0)));
    let law = pooled.joint_law(&[0, 1], 3000, &ctx()).unwrap();
    assert_eq!(law.shape(), [3000, 4]);
    // The columns are context 0's and context 1's coordinates; the rows' mean and 1/n covariance
    // are the pooled ones.
    let expected_mean = [5.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 5.0 / 6.0];
    for (column, value) in expected_mean.iter().enumerate() {
        assert!((law.mean(column).unwrap() - value).abs() < 1e-9);
    }
    let within = [22.0 / 15.0, 19.0 / 30.0, 19.0 / 30.0, 22.0 / 15.0];
    let cross = [8.0 / 15.0, 11.0 / 30.0, 11.0 / 30.0, 8.0 / 15.0];
    for r in 0..2 {
        for s in 0..2 {
            assert!((law.covariance(r, s).unwrap() - within[r * 2 + s]).abs() < 1e-9);
            assert!((law.covariance(2 + r, 2 + s).unwrap() - within[r * 2 + s]).abs() < 1e-9);
            assert!((law.covariance(r, 2 + s).unwrap() - cross[r * 2 + s]).abs() < 1e-9);
        }
    }
    // The same seed gives the same rows, and a draw count not above the columns is refused.
    assert_eq!(law.draws(), pooled.joint_law(&[0, 1], 3000, &ctx()).unwrap().draws());
    let refusal = pooled.joint_law(&[0, 1], 4, &ctx()).expect_err("draws not above the columns");
    assert!(details(&refusal).contains(&reason::JOINT_POOLING_DRAWS_INVALID));
}

// ----------------------------------------------------------------------------------- item 4

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_covariance_survives_a_composed_contrast() {
    antecedent::evidence_unit!("capability", "structural.mechanism_joint_partial_pooling");
    let fx = fixture();
    // The chain X -> M -> Y; M and Y are pooled over (M.intercept, M.X, Y.intercept, Y.M).
    let root = mechanism("X", "pop", &[], 0.0, None, fx.disjoint[4], "fit:X");
    let m0 =
        mechanism("M", "pop", &[("X", 1.0)], 0.0, Some(diag2(1.0, 2.0)), fx.disjoint[0], "fit:M");
    let y0 =
        mechanism("Y", "pop", &[("M", 0.0)], 0.0, Some(diag2(1.0, 2.0)), fx.disjoint[0], "fit:Y");
    let cross = CrossCovarianceBlock {
        first: "M".into(),
        second: "Y".into(),
        first_parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
        second_parameters: vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("M".into())],
        values: vec![0.0, 0.0, 0.0, 1.0],
    };
    // M and Y are estimated on the same rows, so their dependence is declared, never independent.
    let composition = StudyBuilder::mechanism_composition(
        composition_request(
            vec![root, m0, y0],
            "pop",
            DependenceInput::CrossCovariance { blocks: vec![cross.clone()] },
        ),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let (parent_m, parent_y) = (session.version_of("M").unwrap(), session.version_of("Y").unwrap());
    let context =
        RevisionContext { population_id: "pop_1".into(), regime_id: "observational".into() };
    let m1 = mechanism(
        "M",
        "pop_1",
        &[("X", 0.0)],
        0.0,
        Some(diag2(1.0, 2.0)),
        fx.disjoint[1],
        "fit:M:1",
    );
    let y1 = mechanism(
        "Y",
        "pop_1",
        &[("M", 1.0)],
        0.0,
        Some(diag2(1.0, 2.0)),
        fx.disjoint[1],
        "fit:Y:1",
    );
    let child_m = session
        .specialize("M", context.clone(), m1, &RevisionOptions::default())
        .unwrap()
        .versions()[0];
    let child_y =
        session.specialize("Y", context, y1, &RevisionOptions::default()).unwrap().versions()[0];
    let member = || JointMemberSpec {
        more_versions: Vec::new(),
        within: JointWithinSpec::Derived {
            cross: vec![cross.clone()],
            independent_by_design: None,
        },
        evidence_dependence: None,
    };
    let (mut first, mut second) = (member(), member());
    first.more_versions = vec![parent_y];
    second.more_versions = vec![child_y];
    let request = MechanismPoolingRequest {
        parent: spec(parent_m, fx.disjoint[0]),
        children: vec![spec(child_m, fx.disjoint[1])],
        exchangeability: Exchangeability::ParentAndChildren,
        assumption_id: Some("regions_are_exchangeable".into()),
        tau: TauTreatment::Reml,
        continuity: ContinuityHandling::Refuse,
        joint: Some(JointPoolingSpec {
            coordinates: None,
            between: JointBetweenSpec::Fixed(vec![
                0.0, 0.0, 0.0, 0.0, //
                0.0, 2.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 2.0,
            ]),
            covariance_id: "between_context_covariance".into(),
            members: vec![first, second],
        }),
    };
    let pooled = session.pool(&request, &fx.ledger, &ctx()).unwrap();
    assert_composed_contrast(&pooled, &fx);
}

/// Composes the pooled `M` and `Y` with the root `X` and checks the contrast of `X` on `Y`.
fn assert_composed_contrast(
    pooled: &antecedent::analysis::mechanism_revision::PooledMechanismSet,
    fx: &Fixture,
) {
    // The slopes are item 2: pooled (5/6, 1/6) with covariance 22/15 and cross 19/30.
    // X is fitted on separate rows, so its independence of the pooled M and Y is declared.
    let dependence = pooled
        .dependence_for(
            0,
            &["X".to_owned(), "M".to_owned(), "Y".to_owned()],
            &[("X".to_owned(), vec![ParameterTerm::Intercept])],
        )
        .unwrap();
    let inputs = pooled.member_mechanisms(0).unwrap();
    let root = mechanism("X", "pop", &[], 0.0, None, fx.disjoint[4], "fit:X");
    let mut mechanisms = vec![root];
    mechanisms.extend(inputs);
    let composed = StudyBuilder::mechanism_composition(
        composition_request(mechanisms, "pop", dependence),
        &ctx(),
    )
    .unwrap();
    let contrast = MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    };
    near(composed.mean_contrast_in(&contrast, &ctx()).unwrap(), 5.0 / 36.0);
    let interval = composed.mean_contrast_uncertainty_in(&contrast, &ctx()).unwrap();
    near(interval.variance, 667.0 / 540.0);
}
