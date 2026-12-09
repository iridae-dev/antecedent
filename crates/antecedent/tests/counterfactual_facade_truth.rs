//! The compiled counterfactual routes publish the kernel checks' independent truths.
//!
//! * `Study::compile_sampled_counterfactual_transport` on the unconfounded chain
//!   `X -> M -> Y` (the `chain_unread_coordinate` case of
//!   `crates/antecedent-estimate/tests/counterfactual_transport_sampled.rs`), sampled with the
//!   same generator and seed: the factor of `Y` reads `M` only, so its conditional is pooled
//!   over `X`, and the plug-in equals the hand computation
//!   `sum_m N(x=1,m)/N(x=1) * N(m,y=1)/N(m)` from the same counts and the enumerated truth of
//!   the finite SCM within the kernel's large-sample tolerance.
//! * `Study::compile_sampled_counterfactual_transport_interval` on frozen count tables of that
//!   chain: the plug-in, the delta-method standard error and the clamped 95% Wald interval equal
//!   the 50-digit reference `sampled_transport_delta_reference.json` the kernel check reads,
//!   including both clamping cases.
//! * `TransportedCounterfactual::compile` on the affine additive model of
//!   `crates/antecedent-counterfactual/tests/transported_path_specific.rs`: the natural direct
//!   and indirect target contrasts equal an enumeration over the noise space of the structural
//!   model written here, so the noise cancels.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    dead_code,
    reason = "test fixtures shared with the identifier's tests; counts are small integers"
)]

#[path = "../../antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::transported_counterfactual::{
    AffineWire, AssignmentWire, EvidenceWire, LawWire, ModelWire, PremisesWire, SelectionWire,
    SupportPointWire, TransportedCounterfactual, TransportedCounterfactualRequestWire,
};
use antecedent_core::ExecutionContext;
use antecedent_estimate::counterfactual_transport_sampled::{
    OverlapDeclaration, SampledAxis, SampledCounterfactualTransportEstimate, SampledRegimeCounts,
    SampledRegimeCountsParts, SampledTransportLimits, SampledTransportRequest, SamplingDesign,
    UnseenCellRule,
};
use antecedent_expr::{ExactDiscreteLaw, ExactTransportData};
use antecedent_identify::{
    COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS, CounterfactualTransportDecision,
    CounterfactualTransportDerivation, identify_counterfactual_transport,
};
use antecedent_io::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportConsumeLimits;
use antecedent_io::transported_counterfactual_artifact::TransportedCounterfactualMechanismWire;
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, CaseGraph, ExpectedClass, Target};
use finite_scm_oracle::{
    Atom, CfVar, EvidenceSpec, FiniteScm, Mechanism, Population, TargetQuery, bern,
};

/// The kernel's absolute tolerance of a plug-in at a large sample.
const PLUG_IN_TOLERANCE: f64 = 0.01;

fn assert_bound(view: &antecedent::planner::PlanView, route: &str, unit: &str) {
    assert_eq!(view.route().as_str(), route);
    let decision = view.unit_support().expect("the route is bound to a unit");
    assert_eq!(decision.unit(), unit);
}

// ---------------------------------------------------------------------------
// Sampled counterfactual transport
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn multinomial(probabilities: &[f64], n: u64, rng: &mut Rng) -> Vec<u64> {
    let mut cumulative = Vec::with_capacity(probabilities.len());
    let mut running = 0.0;
    for p in probabilities {
        running += p;
        cumulative.push(running);
    }
    let last_positive = probabilities.iter().rposition(|p| *p > 0.0).expect("a law has mass");
    let mut counts = vec![0u64; probabilities.len()];
    for _ in 0..n {
        let u = rng.unit();
        counts[cumulative.partition_point(|c| *c <= u).min(last_positive)] += 1;
    }
    counts
}

fn table_of(law: &ExactDiscreteLaw, counts: Vec<u64>, structural: bool) -> SampledRegimeCounts {
    let zeros: Vec<usize> = if structural {
        law.probabilities()
            .iter()
            .enumerate()
            .filter(|(_, p)| p.abs().to_bits() == 0)
            .map(|(i, _)| i)
            .collect()
    } else {
        Vec::new()
    };
    SampledRegimeCounts::try_new(SampledRegimeCountsParts {
        population: Arc::from(law.population()),
        regime: law.regime(),
        interventions: law
            .interventions()
            .iter()
            .map(|a| (a.variable, a.value.as_f64().expect("a finite level")))
            .collect(),
        axes: law
            .axes()
            .iter()
            .map(|a| SampledAxis {
                variable: a.variable,
                levels: a.values.iter().map(|v| v.as_f64().expect("a finite level")).collect(),
            })
            .collect(),
        counts,
        snapshot_identity: Arc::from(law.snapshot_identity()),
        design: SamplingDesign::IndependentUnits,
        structural_zeros: zeros,
    })
    .expect("a sampled table of an enumerated law is valid")
}

/// `X -> M -> Y` without confounding: `P(y | do(x)) = sum_m P(m | x) P(y | m)`.
fn chain_case() -> Case {
    let scm = FiniteScm::new()
        .exo("Ux", bern(0.5))
        .exo("Um", bern(0.25))
        .exo("Uy", bern(0.125))
        .endo("X", 2, Mechanism::new(|_, u| u[0]))
        .endo("M", 2, Mechanism::new(|v, u| v[0] ^ u[1]))
        .endo("Y", 2, Mechanism::new(|v, u| v[1] ^ u[2]));
    let populations = vec![Population::new("pop", scm)];
    let query = TargetQuery::new("pop", vec![Atom::new(CfVar::under("Y", &[("X", 1)]), 1)], vec![]);
    let expected_value = query.value(&populations);
    Case {
        name: "chain_unread_coordinate",
        derivation: "X -> M -> Y without confounding: P(y | do(x)) = sum_m P(m | x) P(y | m)",
        graph: CaseGraph {
            observed: vec!["X", "M", "Y"],
            directed: vec![("X", "M"), ("M", "Y")],
            bidirected: vec![],
            selection: vec![],
        },
        populations,
        target_population: "pop",
        evidence: vec![EvidenceSpec::new("pop", &[], &["X", "M", "Y"])],
        targets: vec![Target {
            label: "Y_{x1}=1",
            query,
            expected_value,
            class: ExpectedClass::Identified,
        }],
        alternative: None,
    }
}

fn derive(case: &Case) -> CounterfactualTransportDerivation {
    let problem = adapter::problem(case);
    let catalog = adapter::catalog(case);
    let sources = adapter::sources(case, &adapter::evidence_controllable(case));
    let query = adapter::query(case, &case.targets[0].query, sources);
    match identify_counterfactual_transport(
        &problem,
        &query,
        &catalog.catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(1),
    )
    .expect("a fixture is a valid request")
    {
        CounterfactualTransportDecision::Identified(derivation) => *derivation,
        other => panic!("expected a derivation, got {other:?}"),
    }
}

fn laws_of(case: &Case) -> ExactTransportData {
    let adapted = adapter::catalog(case);
    adapter::laws(case, &adapted)
}

/// The tables a derivation cites; the route refuses evidence it does not read.
fn cited_only(
    derivation: &CounterfactualTransportDerivation,
    tables: &[SampledRegimeCounts],
) -> Vec<SampledRegimeCounts> {
    tables
        .iter()
        .filter(|t| {
            derivation
                .cited
                .iter()
                .any(|c| c.regime == t.regime() && c.population.as_ref() == t.population())
        })
        .cloned()
        .collect()
}

fn request(tables: Vec<SampledRegimeCounts>) -> SampledTransportRequest {
    SampledTransportRequest {
        tables,
        overlap: OverlapDeclaration::all_independent(),
        unseen_rule: UnseenCellRule::Refuse,
        limits: SampledTransportLimits::default(),
    }
}

fn point(estimate: &SampledCounterfactualTransportEstimate) -> f64 {
    estimate.point.as_ref().expect("a plug-in point").probability
}

#[test]
fn compiled_sampled_transport_pools_an_unread_coordinate_to_the_hand_computed_plug_in() {
    antecedent::evidence_unit!("capability", "structural.sampled_counterfactual_transport");
    let case = chain_case();
    let data = laws_of(&case);
    let derivation = derive(&case);
    let truth = case.targets[0].expected_value.unwrap();
    let mut rng = Rng(404);
    let sampled: Vec<SampledRegimeCounts> = data
        .laws()
        .iter()
        .map(|law| table_of(law, multinomial(law.probabilities(), 20_000, &mut rng), true))
        .collect();
    let tables = cited_only(&derivation, &sampled);
    let counts = tables[0].counts().to_vec();
    let ctx = ExecutionContext::for_tests(7);
    let compiled = Study::compile_sampled_counterfactual_transport(
        derivation,
        request(tables),
        Vec::new(),
        &ctx,
    )
    .unwrap();
    assert_bound(
        &compiled.plan_view(),
        "SampledCounterfactualTransport",
        "structural.sampled_counterfactual_transport",
    );
    let (_, result) = compiled.estimate(&ctx).unwrap();
    // Cells are ordered X (slowest), M, Y. The independent hand computation of
    // sum_m N(x=1,m)/N(x=1) * N(m,y=1)/N(m) from the same counts.
    let n = |x: usize, m: usize, y: usize| counts[x * 4 + m * 2 + y] as f64;
    let n_x1: f64 = (0..2).flat_map(|m| (0..2).map(move |y| (m, y))).map(|(m, y)| n(1, m, y)).sum();
    let mut by_hand = 0.0;
    for m in 0..2 {
        let n_x1m: f64 = (0..2).map(|y| n(1, m, y)).sum();
        let n_m: f64 =
            (0..2).flat_map(|x| (0..2).map(move |y| (x, y))).map(|(x, y)| n(x, m, y)).sum();
        let n_my1: f64 = (0..2).map(|x| n(x, m, 1)).sum();
        by_hand += (n_x1m / n_x1) * (n_my1 / n_m);
    }
    assert!(
        (point(&result) - by_hand).abs() <= 1e-9,
        "pooled factor {} against the hand computation {by_hand}",
        point(&result)
    );
    assert!(result.repairs.averaged_factors > 0, "the unread coordinate was averaged and reported");
    assert!((point(&result) - truth).abs() <= PLUG_IN_TOLERANCE, "{} vs {truth}", point(&result));
}

#[test]
fn compiled_sampled_transport_interval_equals_the_multiprecision_delta_wald_reference() {
    antecedent::evidence_unit!(
        "capability",
        "structural.sampled_counterfactual_transport_interval"
    );
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/sampled_transport_delta_reference.json"
    ))
    .unwrap();
    let case = chain_case();
    let data = laws_of(&case);
    let derivation = derive(&case);
    let ctx = ExecutionContext::for_tests(7);
    let mut clamped = (false, false);
    for reference in &cases {
        let name = reference["name"].as_str().unwrap();
        let counts: Vec<u64> =
            reference["counts"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap()).collect();
        let tables = cited_only(
            &derivation,
            &data.laws().iter().map(|law| table_of(law, counts.clone(), false)).collect::<Vec<_>>(),
        );
        let want_point = reference["point"].as_f64().unwrap();
        let want_se = reference["se"].as_f64().unwrap();
        let (lower, upper) =
            (reference["lower"].as_f64().unwrap(), reference["upper"].as_f64().unwrap());
        let tolerance = 1e-6 * want_se.max(1e-3);

        let compiled = Study::compile_sampled_counterfactual_transport(
            derivation.clone(),
            request(tables),
            Vec::new(),
            &ctx,
        )
        .unwrap();
        let (artifact, estimate) = compiled.estimate(&ctx).unwrap();
        assert!((point(&estimate) - want_point).abs() <= 1e-12, "{name} point");
        let se = estimate.inference.standard_error.as_ref().unwrap().value;
        assert!((se - want_se).abs() <= 1e-6 * want_se, "{name} se {se} vs {want_se}");

        let bytes = artifact.export().unwrap();
        let interval = Study::compile_sampled_counterfactual_transport_interval(
            &bytes,
            artifact.identity(),
            SampledCounterfactualTransportConsumeLimits::default(),
            &ctx,
        )
        .unwrap();
        assert_bound(
            &interval.plan_view(),
            "SampledCounterfactualTransportInterval",
            "structural.sampled_counterfactual_transport_interval",
        );
        let measured = interval.measure(&ctx).unwrap();
        let scalar = &measured.report().scalars[0];
        assert_eq!(scalar.name, "target_probability");
        assert!((scalar.level - 0.95).abs() < 1e-15);
        assert!((scalar.point - want_point).abs() <= 1e-12, "{name} point {}", scalar.point);
        assert!(
            (scalar.lower - lower).abs() <= tolerance,
            "{name} lower {} vs {lower}",
            scalar.lower
        );
        assert!(
            (scalar.upper - upper).abs() <= tolerance,
            "{name} upper {} vs {upper}",
            scalar.upper
        );
        assert!(scalar.lower >= 0.0 && scalar.upper <= 1.0);
        clamped.0 |=
            reference["lower_clamped"].as_bool().unwrap() && scalar.lower.abs().to_bits() == 0;
        clamped.1 |= reference["upper_clamped"].as_bool().unwrap()
            && scalar.upper.to_bits() == 1.0_f64.to_bits();
    }
    assert_eq!(clamped, (true, true), "both clamps are exercised");
}

// ---------------------------------------------------------------------------
// Transported additive path-specific contrast
// ---------------------------------------------------------------------------

fn aff(constant: f64, slopes: &[(&str, f64)]) -> AffineWire {
    AffineWire {
        constant,
        covariate_slopes: slopes.iter().map(|(n, s)| ((*n).to_owned(), *s)).collect(),
    }
}

fn law(points: &[(f64, f64)]) -> LawWire {
    LawWire {
        points: points
            .iter()
            .map(|(z, w)| SupportPointWire { values: vec![("z".into(), *z)], weight: *w })
            .collect(),
    }
}

/// `m = 0.5 z + (2 - 0.5 z) a + u_m`, `y = (3 + 0.75 z) a + 4 m + 1.5 z + u_y`, `a1 = 2`,
/// `a0 = 0.5`, source law `{0: 0.4, 1: 0.4, 2: 0.2}` and target law `{0: 0.25, 1: 0.75}`.
fn transported(plus: &[&str], minus: &[&str]) -> TransportedCounterfactualRequestWire {
    TransportedCounterfactualRequestWire {
        model: ModelWire {
            treatment: "a".into(),
            covariates: vec!["z".into()],
            mechanisms: vec![
                TransportedCounterfactualMechanismWire {
                    node: "m".into(),
                    intercept: aff(0.0, &[]),
                    parents: vec![
                        ("z".into(), aff(0.5, &[])),
                        ("a".into(), aff(2.0, &[("z", -0.5)])),
                    ],
                },
                TransportedCounterfactualMechanismWire {
                    node: "y".into(),
                    intercept: aff(0.0, &[]),
                    parents: vec![
                        ("a".into(), aff(3.0, &[("z", 0.75)])),
                        ("m".into(), aff(4.0, &[])),
                        ("z".into(), aff(1.5, &[])),
                    ],
                },
            ],
        },
        source_law: law(&[(0.0, 0.4), (1.0, 0.4), (2.0, 0.2)]),
        target_law: law(&[(0.0, 0.25), (1.0, 0.75)]),
        selections: vec![SelectionWire { label: "S".into(), target: "z".into() }],
        assignment: AssignmentWire {
            outcome: "y".into(),
            treated_value: 2.0,
            control_value: 0.5,
            plus: plus.iter().map(|s| (*s).into()).collect(),
            minus: minus.iter().map(|s| (*s).into()).collect(),
        },
        premises: PremisesWire {
            additive_noise: true,
            noise_laws_shared: true,
            cross_world_independence: true,
        },
        evidence: ["source", "target"]
            .iter()
            .map(|role| EvidenceWire {
                role: (*role).into(),
                regime: "observational".into(),
                label: "evidence".into(),
            })
            .collect(),
    }
}

#[test]
fn compiled_transported_contrasts_equal_the_noise_space_enumeration_of_the_target_model() {
    antecedent::evidence_unit!("capability", "structural.transported_path_specific");
    // An enumeration over the target covariate law and a two-point noise law per mechanism of
    // the structural model itself, with its own nested counterfactuals.
    let m_fn = |z: f64, a: f64, u: f64| 0.5 * z + (2.0 - 0.5 * z) * a + u;
    let y_fn = |z: f64, a: f64, m: f64, u: f64| (3.0 + 0.75 * z) * a + 4.0 * m + 1.5 * z + u;
    let (a1, a0) = (2.0, 0.5);
    let (mut nde_sum, mut nie_sum) = (0.0, 0.0);
    for (z, pz) in [(0.0, 0.25), (1.0, 0.75)] {
        for (um, pm) in [(-1.0, 0.5), (1.0, 0.5)] {
            for (uy, py) in [(0.0, 0.5), (2.0, 0.5)] {
                let p = pz * pm * py;
                let (m1, m0) = (m_fn(z, a1, um), m_fn(z, a0, um));
                nde_sum += p * (y_fn(z, a1, m0, uy) - y_fn(z, a0, m0, uy));
                nie_sum += p * (y_fn(z, a1, m1, uy) - y_fn(z, a1, m0, uy));
            }
        }
    }
    let ctx = ExecutionContext::for_tests(3);
    let direct = TransportedCounterfactual::compile(&transported(&["y"], &[]), &ctx).unwrap();
    assert_bound(
        &direct.plan_view(),
        "TransportedPathSpecific",
        "structural.transported_path_specific",
    );
    assert!(
        (direct.target_contrast() - nde_sum).abs() < 1e-12,
        "{} vs {nde_sum}",
        direct.target_contrast()
    );
    let indirect =
        TransportedCounterfactual::compile(&transported(&["m", "y"], &["y"]), &ctx).unwrap();
    assert!(
        (indirect.target_contrast() - nie_sum).abs() < 1e-12,
        "{} vs {nie_sum}",
        indirect.target_contrast()
    );
    assert_eq!(direct.counterfactual().result().derivation.claim, "point_only");
}

// ---------------------------------------------------------------------------
// Cross-world edge contrast on a fixed Markovian DAG
// ---------------------------------------------------------------------------

/// `M = 0.8 X + U_M`, `Y = 1.7 X + 4 M` with `U_M` orthogonal to the constant and `X`, so every
/// structural coefficient is recovered exactly by least squares and the edge-set effects are
/// exact.
fn linear_mediation_table(n: usize) -> antecedent_data::TabularData {
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let raw: Vec<f64> = (0..n).map(|i| (i as f64 * 0.91).cos()).collect();
    let count = n as f64;
    let (mean_raw, mean_x) = (raw.iter().sum::<f64>() / count, x.iter().sum::<f64>() / count);
    let sxx: f64 = x.iter().map(|a| (a - mean_x).powi(2)).sum();
    let sxr: f64 = x.iter().zip(&raw).map(|(a, b)| (a - mean_x) * (b - mean_raw)).sum();
    let slope = sxr / sxx;
    let u: Vec<f64> =
        x.iter().zip(&raw).map(|(a, b)| (b - mean_raw) - slope * (a - mean_x)).collect();
    let m: Vec<f64> = x.iter().zip(&u).map(|(x, u)| 0.8 * x + u).collect();
    let y: Vec<f64> = x.iter().zip(&m).map(|(x, m)| 1.7 * x + 4.0 * m).collect();
    antecedent_data::TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

/// linear mediation SCM (`M=0.8X+U`, `Y=1.7X+4M`): compiled edge contrast over all eight edge sets
/// equals `1.7d*[X->Y]` + `3.2d*[X->M` and M->Y]
#[test]
fn compiled_cross_world_edge_contrast_equals_the_exact_linear_truth_for_every_edge_set() {
    use antecedent_core::{CrossWorldQuery, VariableId};
    use antecedent_graph::{Dag, DenseNodeId};
    antecedent::evidence_unit!("capability", "structural.cross_world_edge_contrast");
    let edges: [(u32, u32); 3] = [(0, 1), (0, 2), (1, 2)];
    let (control, active) = (-1.0, 2.0);
    let delta = active - control;
    let ctx = ExecutionContext::for_tests(11);
    let data = linear_mediation_table(400);
    for mask in 0_u32..8 {
        let mut graph = Dag::with_variables(3);
        for (a, b) in edges {
            graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        let all = edges.map(|(a, b)| (VariableId::from_raw(a), VariableId::from_raw(b)));
        let chosen: Vec<_> = edges
            .iter()
            .enumerate()
            .filter(|(i, _)| (mask >> i) & 1 == 1)
            .map(|(_, &(a, b))| (VariableId::from_raw(a), VariableId::from_raw(b)))
            .collect();
        let has = |edge: (u32, u32)| {
            chosen.contains(&(VariableId::from_raw(edge.0), VariableId::from_raw(edge.1)))
        };
        // The direct edge contributes 1.7 delta; the mediator path 0.8 * 4 delta only when the
        // treatment reaches the mediator and the mediator reaches the outcome through edges that
        // both see the intervened world.
        let truth = 1.7 * delta * f64::from(u8::from(has((0, 2))))
            + 4.0 * 0.8 * delta * f64::from(u8::from(has((0, 1)) && has((1, 2))));
        let query = CrossWorldQuery::path_specific(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            control,
            active,
            &all,
            &chosen,
        )
        .unwrap();
        let compiled = antecedent::cross_world::compile_cross_world_effect(
            graph,
            data.clone(),
            query,
            antecedent::cross_world::CrossWorldOptions::default(),
            &ctx,
        )
        .unwrap();
        assert_eq!(compiled.plan_view().route().as_str(), "CrossWorldEdgeContrast");
        let got = compiled.execute(&ctx).unwrap().point;
        assert!((got - truth).abs() < 1e-9, "edge set {chosen:?}: {got} vs exact {truth}");
    }
}

/// `Study::compile_general_temporal_counterfactual` on a three-slice linear additive-noise SCM
/// (nodes `L0 = 0, A0 = 1, L1 = 2, A1 = 3, L2 = 4, A2 = 5, Y = 6`):
/// `L0 = 2 + U0`, `L1 = 0.5 + 0.8 L0 + 1.5 A0 + U1`, `L2 = -0.3 + 0.4 L0 + 0.6 L1 - A1 + U2`,
/// `Y = 1 + 0.7 A0 + 0.5 L1 + 2 L2 + 1.2 A2 + U3`.
mod general_temporal {
    use antecedent::Study;
    use antecedent::analysis::temporal_counterfactual::{
        GeneralFactualUnitWire, GeneralFitWire, GeneralMechanismWire, GeneralTemporalRequestWire,
        GeneralWorldWire,
    };
    use antecedent_core::ExecutionContext;

    /// Outcomes are of magnitude about ten: abduction then prediction is a few rounding steps.
    const TOL: f64 = 1e-11;

    fn simulate(noise: [f64; 4], a: [f64; 3]) -> [f64; 7] {
        let l0 = 2.0 + noise[0];
        let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
        let l2 = -0.3 + 0.4 * l0 + 0.6 * l1 - a[1] + noise[2];
        let y = 1.0 + 0.7 * a[0] + 0.5 * l1 + 2.0 * l2 + 1.2 * a[2] + noise[3];
        [l0, a[0], l1, a[1], l2, a[2], y]
    }

    const NOISE: [[f64; 4]; 3] =
        [[0.3, -0.2, 0.5, 0.1], [-0.4, 0.6, -0.1, -0.8], [1.1, -0.7, -0.3, 0.4]];
    const FACTUAL_ACTIONS: [[f64; 3]; 3] = [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
    const WORLDS: [(&str, [f64; 3]); 3] =
        [("always", [1.0, 1.0, 1.0]), ("never", [0.0, 0.0, 0.0]), ("late", [0.0, 1.0, 1.0])];

    /// The total effect of each action on `Y` with every exogenous term held fixed, by the path
    /// sums of the linear SCM: `A0 -> Y` 0.7, `A0 -> L1 -> Y` 1.5 * 0.5, `A0 -> L1 -> L2 -> Y`
    /// 1.5 * 0.6 * 2, so 3.25; `A1 -> L2 -> Y` -1 * 2 = -2; `A2 -> Y` 1.2.
    const GRADIENT: [f64; 3] = [3.25, -2.0, 1.2];

    fn request() -> GeneralTemporalRequestWire {
        let mechanism =
            |node: u32, intercept: f64, parents: Vec<(u32, f64)>| GeneralMechanismWire {
                node,
                intercept,
                parent_coefficients: parents,
                noise_halfwidth: None,
            };
        let units: Vec<String> = (0..NOISE.len()).map(|i| format!("u{i}")).collect();
        GeneralTemporalRequestWire {
            horizon: 3,
            latent_confounding: false,
            fit: GeneralFitWire {
                fit_id: "three-slice-linear".to_owned(),
                mechanisms: vec![
                    mechanism(0, 2.0, vec![]),
                    mechanism(2, 0.5, vec![(0, 0.8), (1, 1.5)]),
                    mechanism(4, -0.3, vec![(0, 0.4), (2, 0.6), (3, -1.0)]),
                    mechanism(6, 1.0, vec![(1, 0.7), (2, 0.5), (4, 2.0), (5, 1.2)]),
                ],
            },
            snapshot: "three-slice-snapshot".to_owned(),
            factual: units
                .iter()
                .enumerate()
                .map(|(i, unit)| GeneralFactualUnitWire {
                    unit: unit.clone(),
                    history: format!("{unit}-history"),
                    times: vec![0, 1, 2],
                    values: simulate(NOISE[i], FACTUAL_ACTIONS[i]).to_vec(),
                })
                .collect(),
            worlds: WORLDS
                .iter()
                .map(|(name, actions)| GeneralWorldWire {
                    name: (*name).to_owned(),
                    times: vec![0, 1, 2],
                    actions: actions.to_vec(),
                    units: units.clone(),
                })
                .collect(),
        }
    }

    /// Each unit's counterfactual outcome under every action history equals the hand
    /// abduction-action-prediction of the linear SCM: with the unit's exogenous terms fixed by
    /// its factual history, `Y_a = Y_factual + 3.25 (a0 - f0) - 2 (a1 - f1) + 1.2 (a2 - f2)` (the
    /// path sums), which also equals re-simulating the planted noise under `a`; the world means
    /// are their averages and the always-versus-never contrast is `3.25 - 2 + 1.2 = 2.45`.
    #[test]
    fn compiled_general_temporal_outcomes_are_the_hand_abduction_action_prediction() {
        let ctx = ExecutionContext::for_tests(21);
        let evaluated = Study::compile_general_temporal_counterfactual(request(), &ctx)
            .unwrap()
            .evaluate(&ctx)
            .unwrap();
        antecedent::evidence_unit!("capability", "temporal.general_temporal_counterfactual");
        let result = evaluated.result();
        assert_eq!(result.units.len(), NOISE.len());
        let mut sums = [0.0; 3];
        for (i, row) in result.units.iter().enumerate() {
            assert_eq!(row.unit.as_str(), format!("u{i}"));
            let factual = simulate(NOISE[i], FACTUAL_ACTIONS[i])[6];
            assert!((row.factual_outcome - factual).abs() < TOL);
            assert_eq!(row.outcomes.len(), WORLDS.len());
            for (w, (_, actions)) in WORLDS.iter().enumerate() {
                let shift: f64 =
                    (0..3).map(|k| GRADIENT[k] * (actions[k] - FACTUAL_ACTIONS[i][k])).sum();
                let truth = factual + shift;
                assert!((truth - simulate(NOISE[i], *actions)[6]).abs() < TOL);
                assert!(
                    (row.outcomes[w] - truth).abs() < TOL,
                    "unit {i} world {w}: {} vs {truth}",
                    row.outcomes[w]
                );
                sums[w] += truth;
            }
        }
        for (w, sum) in sums.iter().enumerate() {
            let mean = sum / NOISE.len() as f64;
            assert!((result.world_means[w] - mean).abs() < TOL, "world {w}");
        }
        let contrast = result.mean_contrast(0, 1).expect("both worlds exist");
        assert!((contrast - 2.45).abs() < TOL, "always vs never {contrast}");
    }
}
