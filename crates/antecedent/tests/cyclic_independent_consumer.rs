//! Independent CPU consumers of cyclic family artifacts.
//!
//! Every test builds its request, prepares and exports it in process, then consumes the
//! exported bytes with the identity the export reports. Each runs on its own CPU execution
//! context (scalar kernels, another seed than the producer). The consumer verifies the
//! version-two contract from bytes, re-derives every payload from the request, replays the
//! answer, and must reproduce the exported report bit for bit. New diagnostics recomputed
//! during replay are checked separately. The analytic truths below are written out here.
//! The one retained input is the version-one golden under `antecedent-io/tests/fixtures`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::Study;
use antecedent_core::{ExecutionContext, KernelPolicy};
use antecedent_estimate::cyclic_dynamic_inference::{
    DynamicBootstrapMethod, DynamicQuantity, OuInferenceProblem,
};
use antecedent_estimate::cyclic_dynamics::OuParameter;
use antecedent_estimate::cyclic_likelihood::{CyclicBootstrapDesign, CyclicFitOptions};
use antecedent_io::contract_section::cyclic::{
    CYCLIC_CONTRACT_SECTION, CyclicContractWire, CyclicIdentificationWire, CyclicUnresolvedWire,
};
use antecedent_io::cyclic_family_artifact::{
    CertificateDemandWire, CyclicComponentWire, CyclicFamilyRequest, CyclicInterventionWire,
    CyclicWorldWire, LinearCyclicWire,
};
use antecedent_io::cyclic_family_artifact::{
    CompiledCyclicFamilyProgram, DynamicMethodWire, DynamicProblemWire, ExperimentRegimeWire,
    ExperimentalFitOptionsWire, RecoveryInferenceWire, RegimeClampWire, RegimeSampleWire,
    ResamplingRuleWire, SamplingDesignWire, UnitColumnWire,
};
use antecedent_io::cyclic_family_artifact::{
    CyclicFamilyAnswer, CyclicFamilyReport, CyclicWorldOutcomeAnswer, DynamicInferenceAnswer,
    RecoveredDrawOriginWire, RecoveredDrawStatusWire, consume_cyclic_family,
    consume_cyclic_family_contract,
};
use antecedent_io::cyclic_system_artifact::{CyclicArtifactError, MAX_CYCLIC_ARTIFACT_BYTES};
use antecedent_io::{
    ArtifactContainer, CONTENT_BYTES, CONTENT_CBOR, OutSection, decode_container, encode_container,
    from_cbor, to_cbor,
};
use antecedent_model::continuous_cyclic::OrnsteinUhlenbeck;
use antecedent_model::nonlinear_equilibrium::RegimeRow;

/// Record section of a version-two family artifact.
const RECORD_SECTION: &str = "cyclic_family_v2";

/// A CPU execution context unrelated to the producer's: scalar kernels and another seed.
fn cpu() -> ExecutionContext {
    let mut ctx = ExecutionContext::production(0, 1);
    ctx.kernel_policy = KernelPolicy::scalar_only();
    ctx
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected} (±{tolerance})");
}

/// Bytes, expected identity and report of one exported artifact.
struct Committed {
    bytes: Vec<u8>,
    identity: String,
    report: String,
}

fn pretty(report: &CyclicFamilyReport) -> String {
    // The committed v1/v2 records predate block diagnostics. Replay recomputes
    // them from the request, but their presence must not change the historical
    // report bytes or conceal changes to any other field.
    let mut legacy = report.clone();
    if let CyclicFamilyAnswer::Worlds(worlds) = &mut legacy.answer {
        for world in worlds {
            if let CyclicWorldOutcomeAnswer::GaussianLaw { block_diagnostics, .. } =
                &mut world.outcome
            {
                *block_diagnostics = None;
            }
        }
    }
    serde_json::to_string_pretty(&legacy).unwrap() + "\n"
}

fn set(variable: u32, value: f64) -> CyclicInterventionWire {
    CyclicInterventionWire::Set { variable, value }
}

fn world_of(id: u32, interventions: Vec<CyclicInterventionWire>) -> CyclicWorldWire {
    CyclicWorldWire { world: id, interventions, initial_states: Vec::new() }
}

/// A linear cyclic system with independent centred unit-variance disturbances.
fn specified(
    variables: Vec<u32>,
    coefficients: Vec<f64>,
    component_id: &str,
    worlds: Vec<CyclicWorldWire>,
    certificate: CertificateDemandWire,
) -> CyclicFamilyRequest {
    let n = variables.len();
    let mut covariance = vec![0.0; n * n];
    for i in 0..n {
        covariance[i * n + i] = 1.0;
    }
    CyclicFamilyRequest::LinearWorlds {
        variables,
        model: LinearCyclicWire {
            coefficients,
            intercept: vec![0.0; n],
            noise_mean: vec![0.0; n],
            noise_covariance: covariance,
        },
        component: CyclicComponentWire {
            component_id: component_id.into(),
            source_id: "specification".into(),
            certifying_evidence: vec!["independent-bench-test".into()],
        },
        worlds,
        certificate,
    }
}

/// `A = 0.4 B + U_A`, `B = 0.5 A + U_B`: as specified, `do(A = 0)`, `do(A = 1)`, and a unit
/// shift of `U_A`.
fn specified_feedback_pair() -> CyclicFamilyRequest {
    specified(
        vec![0, 1],
        vec![0.0, 0.4, 0.5, 0.0],
        "feedback-pair",
        vec![
            world_of(0, vec![]),
            world_of(1, vec![set(0, 0.0)]),
            world_of(2, vec![set(0, 1.0)]),
            world_of(3, vec![CyclicInterventionWire::Shift { variable: 0, delta: 1.0 }]),
        ],
        CertificateDemandWire::Required,
    )
}

/// `A = B + C + U_A`, `B = A + U_B`, `C = A + U_C`: as specified and under `do(C = 1)`.
fn overlapping_loops() -> CyclicFamilyRequest {
    specified(
        vec![0, 1, 2],
        vec![0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "overlapping-loops",
        vec![world_of(0, vec![]), world_of(1, vec![set(2, 1.0)])],
        CertificateDemandWire::ReportUncertified,
    )
}

/// Rows per simulated clamp-experiment regime.
const REGIME_ROWS: usize = 250;

/// Deterministic xorshift normal stream; no library random state.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// One regime of the feedback pair: passive, A randomized around 2, or B around 3.
fn simulate(clamped: Option<u32>, stream: &mut Stream) -> Vec<Vec<f64>> {
    let mut a = Vec::with_capacity(REGIME_ROWS);
    let mut b = Vec::with_capacity(REGIME_ROWS);
    for _ in 0..REGIME_ROWS {
        let (ua, ub) = (stream.normal(), stream.normal());
        let (x, y) = match clamped {
            None => {
                let x = (ua + 0.4 * ub) / 0.8;
                (x, 0.5 * x + ub)
            }
            Some(0) => {
                let x = 2.0 + 1.5 * stream.normal();
                (x, 0.5 * x + ub)
            }
            Some(_) => {
                let y = 3.0 + 1.5 * stream.normal();
                (0.4 * y + ua, y)
            }
        };
        a.push(x);
        b.push(y);
    }
    vec![a, b]
}

/// Clamp experiments on the feedback pair, recovered under `inference`; worlds 1
/// (as recovered) and 2 (`do(A = 2)`).
fn recovery(designs: &[Option<u32>], inference: RecoveryInferenceWire) -> CyclicFamilyRequest {
    let mut stream = Stream(0x9e37_79b9_7f4a_7c15);
    let mut regimes = Vec::new();
    let mut samples = Vec::new();
    for (index, clamped) in designs.iter().enumerate() {
        let source = u64::try_from(index).unwrap() + 1;
        regimes.push(ExperimentRegimeWire {
            clamps: clamped
                .map(|unit| RegimeClampWire { unit, value: if unit == 0 { 2.0 } else { 3.0 } })
                .into_iter()
                .collect(),
            units: vec![0, 1],
            population: 0,
            dependent: false,
            source,
        });
        samples.push(RegimeSampleWire {
            source,
            columns: simulate(*clamped, &mut stream)
                .into_iter()
                .enumerate()
                .map(|(unit, values)| UnitColumnWire { unit: u32::try_from(unit).unwrap(), values })
                .collect(),
            sampling_units: None,
        });
    }
    CyclicFamilyRequest::ExperimentalRecovery {
        regimes,
        dropped: vec![],
        samples,
        options: ExperimentalFitOptionsWire::default(),
        inference,
        worlds: vec![world_of(1, vec![]), world_of(2, vec![set(0, 2.0)])],
        outcome: 1,
        source_id: "clamp-experiments".into(),
        certifying_evidence: vec!["held-out-regime".into()],
    }
}

const COMPLETE: &[Option<u32>] = &[None, Some(0), Some(1)];

fn recovered_asymptotic_normal() -> CyclicFamilyRequest {
    recovery(COMPLETE, RecoveryInferenceWire::AsymptoticNormal { draws: 64, seed: 7 })
}

fn recovered_bootstrap() -> CyclicFamilyRequest {
    recovery(
        COMPLETE,
        RecoveryInferenceWire::Bootstrap {
            replicates: 12,
            seed: 4,
            design: SamplingDesignWire::IndependentSubjectTrajectories,
            rule: ResamplingRuleWire::RowSubjectIid,
            block_length: None,
        },
    )
}

/// No regime clamps B, so the row into A is not covered.
fn recovered_unresolved_direction() -> CyclicFamilyRequest {
    recovery(&[None, Some(0)], RecoveryInferenceWire::AsymptoticNormal { draws: 16, seed: 9 })
}

/// Stationary OU fit of `dx = -(x - 0.5) dt + 2 dW`, with a seeded bootstrap sampling law
/// of its stationary mean.
fn dynamic_inference_ou() -> CyclicFamilyRequest {
    let mut stream = Stream(0x5eed_0f00);
    CyclicFamilyRequest::DynamicInference {
        problem: DynamicProblemWire::Ou(OuInferenceProblem {
            template: OrnsteinUhlenbeck {
                drift: vec![-1.0],
                center: vec![0.0],
                diffusion: vec![4.0],
            },
            parameters: vec![
                OuParameter::Drift { row: 0, column: 0 },
                OuParameter::Center { variable: 0 },
            ],
            rows: (0..300)
                .map(|_| RegimeRow { values: vec![0.5 + stream.normal()], clamps: vec![] })
                .collect(),
            options: CyclicFitOptions::default(),
        }),
        method: DynamicMethodWire::Bootstrap {
            kind: DynamicBootstrapMethod::Nonparametric,
            replicates: 20,
            design: SamplingDesignWire::IndependentSubjectTrajectories,
            resampling: ResamplingRuleWire::RowSubjectIid,
            stratification: CyclicBootstrapDesign::FixedAssignments,
            seed: 11,
        },
        quantities: vec![DynamicQuantity::OuStationaryMean { clamps: vec![], variable: 0 }],
    }
}

/// The request the version-one golden of `antecedent-io` was written from.
fn previous_record_request() -> CyclicFamilyRequest {
    specified(
        vec![10, 11],
        vec![0.0, 0.4, 0.5, 0.0],
        "feedback",
        vec![
            world_of(7, vec![]),
            world_of(8, vec![set(10, 2.0)]),
            world_of(9, vec![CyclicInterventionWire::Shift { variable: 10, delta: 1.0 }]),
        ],
        CertificateDemandWire::Required,
    )
}

/// Prepare and export a request in process: the bytes, the identity and the report it writes.
fn produced(request: &CyclicFamilyRequest) -> Committed {
    let producer = ExecutionContext::for_tests(1);
    let prepared = Study::prepare_cyclic_family(request, &producer).expect("prepares");
    let (report, bytes) = prepared.export(&producer).expect("exports");
    Committed { bytes, identity: report.identity.clone(), report: pretty(&report) }
}

/// Verify the contract, replay on the CPU context, and compare bit for bit.
fn replay_fixture(name: &str, fixture: Committed) -> (CyclicContractWire, CyclicFamilyReport) {
    let (contract, report) =
        consume_cyclic_family_contract(&fixture.bytes, &fixture.identity, &cpu())
            .unwrap_or_else(|e| panic!("{name}: the committed record does not replay: {e}"));
    assert_eq!(report.identity, fixture.identity);
    assert_eq!(contract.request_identity, fixture.identity);
    assert_eq!(pretty(&report), fixture.report, "{name}: replay differs from the committed report");
    assert!(report.lowered_program_identity().is_none(), "a replay is not a prepared execution");
    (contract, report)
}

fn worlds(
    report: &CyclicFamilyReport,
) -> &[antecedent_io::cyclic_family_artifact::CyclicWorldAnswer] {
    let CyclicFamilyAnswer::Worlds(worlds) = &report.answer else {
        panic!("typed worlds expected, got {:?}", report.answer);
    };
    worlds
}

fn gaussian(answer: &antecedent_io::cyclic_family_artifact::CyclicWorldAnswer) -> (&[f64], &[f64]) {
    match &answer.outcome {
        CyclicWorldOutcomeAnswer::GaussianLaw { mean, covariance, .. } => {
            (mean.as_slice(), covariance.as_slice())
        }
        other => panic!("world {} was {other:?}", answer.world),
    }
}

#[test]
fn the_specified_feedback_pair_replays_its_three_distinct_quantities() {
    let (contract, report) =
        replay_fixture("specified-feedback-pair", produced(&specified_feedback_pair()));
    assert!(matches!(
        contract.identification,
        CyclicIdentificationWire::SpecifiedModelConditional { .. }
    ));
    let worlds = worlds(&report);
    assert_eq!(worlds.iter().map(|w| w.world).collect::<Vec<_>>(), [0, 1, 2, 3]);
    // Replay adds diagnostics absent from the v1/v2 report. Check the actual
    // feedback and clamped blocks against their closed-form condition numbers.
    for (world, members, kappa) in [
        (&worlds[0], &[0, 1][..], 2.8125),
        (&worlds[1], &[1][..], 1.0),
        (&worlds[2], &[1][..], 1.0),
        (&worlds[3], &[0, 1][..], 2.8125),
    ] {
        let CyclicWorldOutcomeAnswer::GaussianLaw { block_diagnostics: Some(blocks), .. } =
            &world.outcome
        else {
            panic!("world {} must retain its recomputed block diagnostics", world.world);
        };
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].members.as_slice(), members);
        close(blocks[0].residual_inf, 0.0, 1e-12);
        close(blocks[0].kappa_inf, kappa, 1e-12);
        assert!(blocks[0].exact);
    }
    for world in worlds {
        assert!(world.certificate.certified, "{world:?}");
        close(world.failed_mass, 0.0, 0.0);
        assert_eq!(world.physical_stability, "unclaimed");
    }
    // Observational association of B on A: Cov(A, B) / Var(A) = 1.40625 / 1.8125.
    let (_, covariance) = gaussian(&worlds[0]);
    let association = covariance[1] / covariance[0];
    close(association, 1.40625 / 1.8125, 1e-12);
    close(association, 0.776, 5e-4);
    // Hard-clamp derivative of B in A.
    close(gaussian(&worlds[2]).0[1] - gaussian(&worlds[1]).0[1], 0.5, 1e-12);
    // A unit mean shift of U_A keeps the feedback active.
    let (shifted, _) = gaussian(&worlds[3]);
    close(shifted[0], 1.25, 1e-12);
    close(shifted[1], 0.625, 1e-12);
    assert_eq!(worlds[1].actions[0].kind, "hard_clamp");
    assert_eq!(worlds[3].actions[0].kind, "additive_shock");
}

#[test]
fn the_overlapping_loop_clamp_is_retained_as_failed_mass() {
    let (_, report) = replay_fixture("overlapping-loops", produced(&overlapping_loops()));
    let worlds = worlds(&report);
    // The full system solves; the determinant alone does not certify uniqueness.
    assert!(!worlds[0].certificate.certified);
    assert!(worlds[0].certificate.next_attempt.is_some());
    // do(C = 1) leaves 0 = 1 + U_A + U_B: no unique solution, kept as failed mass.
    assert!(matches!(worlds[1].outcome, CyclicWorldOutcomeAnswer::NoSolution { .. }));
    close(worlds[1].failed_mass, 1.0, 0.0);
}

fn recovered(
    report: &CyclicFamilyReport,
) -> &antecedent_io::cyclic_family_artifact::ExperimentalRecoveryReport {
    let CyclicFamilyAnswer::ExperimentalRecovery(recovered) = &report.answer else {
        panic!("experimental recovery expected, got {:?}", report.answer);
    };
    recovered
}

/// Whether this platform's math library is the one that produced the committed fixtures.
///
#[test]
fn recovered_laws_keep_their_draw_origin_through_an_independent_replay() {
    for (name, request, draws) in [
        ("recovered-asymptotic-normal", recovered_asymptotic_normal(), 64),
        ("recovered-bootstrap", recovered_bootstrap(), 12),
    ] {
        let (contract, report) = replay_fixture(name, produced(&request));
        let CyclicIdentificationWire::ExperimentalRecovery { unresolved, .. } =
            &contract.identification
        else {
            panic!("{name}: experimental recovery identification expected");
        };
        assert!(unresolved.is_empty(), "{name}: the complete design leaves nothing unresolved");
        assert!(contract.recovery.is_some());
        let law = recovered(&report);
        assert_eq!(law.law_meaning.as_deref(), Some("sampling_law"), "{name}");
        assert_eq!(law.law.draws.len(), draws, "{name}");
        let origin = &law.law.origin;
        let expected = if draws == 64 {
            matches!(origin, RecoveredDrawOriginWire::AsymptoticNormal { draws: 64, seed: 7 })
        } else {
            matches!(origin, RecoveredDrawOriginWire::Bootstrap { replicates: 12, seed: 4, .. })
        };
        assert!(expected, "{name}: origin {origin:?}");
        assert_eq!(law.worlds.iter().map(|w| w.world).collect::<Vec<_>>(), [1, 2]);
        // do(A = 2) on simulated data from B = 0.5 A + U_B.
        let clamped = &law.worlds[1].answer;
        close(clamped.mixture_mean.unwrap(), 1.0, 0.25);
        close(clamped.withheld_mass, 0.0, 1e-12);
    }
}

#[test]
fn an_unresolved_direction_stays_unresolved_and_withholds_its_mass() {
    let (contract, report) = replay_fixture(
        "recovered-unresolved-direction",
        produced(&recovered_unresolved_direction()),
    );
    let CyclicIdentificationWire::ExperimentalRecovery { unresolved, .. } =
        &contract.identification
    else {
        panic!("experimental recovery identification expected");
    };
    assert_eq!(unresolved, &[CyclicUnresolvedWire { target: 0, missing_clamps: vec![1] }]);
    let law = recovered(&report);
    assert!(
        law.law
            .draw_status
            .iter()
            .all(|status| matches!(status, RecoveredDrawStatusWire::Unresolved { .. }))
    );
    let clamped = &law.worlds[1].answer;
    assert!(clamped.mixture_mean.is_none());
    close(clamped.withheld_mass, 1.0, 1e-12);
}

#[test]
fn the_dynamic_inference_family_replays_its_seeded_sampling_law() {
    let (contract, report) =
        replay_fixture("dynamic-inference-ou", produced(&dynamic_inference_ou()));
    assert!(matches!(
        contract.identification,
        CyclicIdentificationWire::SpecifiedModelConditional { .. }
    ));
    let CyclicFamilyAnswer::DynamicInference { inference, .. } = &report.answer else {
        panic!("dynamic inference expected");
    };
    let DynamicInferenceAnswer::SamplingLaw(law) = inference.as_ref() else {
        panic!("bootstrap sampling law expected");
    };
    assert_eq!(law.replicates.len(), 20);

    // Independent closed form. The rows are iid draws of the stationary OU law
    // N(center, diffusion / (2 * |drift|)), so the maximum-likelihood fit is the sample mean and
    // |drift| = diffusion / (2 * variance) with the maximum-likelihood (divide by n) variance.
    let request = serde_json::to_value(dynamic_inference_ou()).unwrap();
    let rows: Vec<f64> = request["problem"]["problem"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["values"][0].as_f64().unwrap())
        .collect();
    let n = rows.len() as f64;
    let mean = rows.iter().sum::<f64>() / n;
    let variance = rows.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    let diffusion = request["problem"]["problem"]["template"]["diffusion"][0].as_f64().unwrap();
    let wire = serde_json::to_value(&report).unwrap();
    let model = &wire["answer"]["result"]["fit"]["fit"]["model"];
    close(model["center"][0].as_f64().unwrap(), mean, 1e-4);
    close(model["drift"][0].as_f64().unwrap(), -diffusion / (2.0 * variance), 1e-4);
    // The bootstrap replicates of the stationary mean scatter about the sample mean with
    // standard error sd / sqrt(n): every replicate within six of them, and their mean within one.
    let standard_error = (variance / n).sqrt();
    let replicates: Vec<f64> = wire["answer"]["result"]["inference"]["result"]["replicates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|replicate| replicate["quantities"][0].as_f64().unwrap())
        .collect();
    assert_eq!(replicates.len(), 20);
    for replicate in &replicates {
        close(*replicate, mean, 6.0 * standard_error);
    }
    close(replicates.iter().sum::<f64>() / 20.0, mean, standard_error);
}

#[test]
fn the_previous_record_format_still_replays_and_carries_no_contract() {
    let golden: &[u8] = include_bytes!("../../antecedent-io/tests/fixtures/cyclic_family_v1.bin");
    let identity = CompiledCyclicFamilyProgram::compile(&previous_record_request(), &cpu())
        .unwrap()
        .identity()
        .to_owned();
    // The bare earlier-layout bytes are an old save: refused as the retired format.
    let bare = consume_cyclic_family(golden, &identity, &cpu()).unwrap_err().to_string();
    assert!(
        bare.contains(antecedent_core::reason_details::compiled_study::RETIRED_FORMAT),
        "{bare}"
    );
    // The earlier layout's encoding, held in the container an export writes, keeps replaying.
    let held = antecedent_io::compiled_study::export_family_artifact(
        "cyclic_family",
        &[&identity],
        golden,
    )
    .unwrap();
    let report = consume_cyclic_family(&held, &identity, &cpu()).unwrap();
    assert_eq!(report.identity, identity);
    // Hand values: world 7 as specified, world 8 `do(A = 2)` gives B = 0.5 * 2 = 1,
    // world 9 a unit shift of U_A gives A = 1.25 and B = 0.625.
    let worlds = worlds(&report);
    assert_eq!(worlds.iter().map(|w| w.world).collect::<Vec<_>>(), [7, 8, 9]);
    close(gaussian(&worlds[1]).0[1], 1.0, 1e-12);
    close(gaussian(&worlds[2]).0[0], 1.25, 1e-12);
    close(gaussian(&worlds[2]).0[1], 0.625, 1e-12);
    let refused = consume_cyclic_family_contract(&held, &identity, &cpu())
        .expect_err("a version-one record carries no contract");
    assert!(
        matches!(&refused, CyclicArtifactError::Invalid(m) if m.starts_with(antecedent_core::reason_details::cyclic_family::CONTRACT_ABSENT)),
        "{refused:?}"
    );
}

/// Decode the two sections of a version-two record.
fn sections(bytes: &[u8]) -> (serde_json::Value, CyclicContractWire) {
    let family = antecedent_io::compiled_study::open_family_artifact(bytes, "cyclic_family")
        .expect("a saved-study container of the cyclic family");
    let parts = decode_container(
        "cyclic_family",
        MAX_CYCLIC_ARTIFACT_BYTES,
        &[RECORD_SECTION, CYCLIC_CONTRACT_SECTION],
        &family.bytes,
    )
    .expect("a version-two container");
    (serde_json::from_slice(&parts[0]).unwrap(), from_cbor(&parts[1]).unwrap())
}

/// Re-encode a record and contract in a well-formed family container, sealed again under the
/// family's own identity inside the saved-study container.
fn reencode(record: &serde_json::Value, contract: &CyclicContractWire, identity: &str) -> Vec<u8> {
    let record = serde_json::to_vec(record).unwrap();
    let contract = to_cbor(contract).unwrap();
    let family = encode_container(
        &ArtifactContainer {
            kind: "cyclic_family",
            note: "specified_dynamic_or_constraint_model",
            max_bytes: Some(MAX_CYCLIC_ARTIFACT_BYTES),
            artifact_id: "cyclic_family",
            library_version: env!("CARGO_PKG_VERSION"),
        },
        &[
            OutSection { id: RECORD_SECTION, content_type: CONTENT_BYTES, bytes: &record },
            OutSection {
                id: CYCLIC_CONTRACT_SECTION,
                content_type: CONTENT_CBOR,
                bytes: &contract,
            },
        ],
    )
    .unwrap();
    antecedent_io::compiled_study::export_family_artifact("cyclic_family", &[identity], family)
        .unwrap()
}

/// Perturb the first floating-point number under `value`.
fn perturb_first_float(value: &mut serde_json::Value) -> bool {
    match value {
        serde_json::Value::Number(number) if number.is_f64() => {
            let shifted = number.as_f64().unwrap() + 1e-9;
            *value = serde_json::json!(shifted);
            true
        }
        serde_json::Value::Array(items) => items.iter_mut().any(perturb_first_float),
        serde_json::Value::Object(fields) => fields.values_mut().any(perturb_first_float),
        _ => false,
    }
}

#[test]
fn identity_report_contract_and_version_tampering_are_refused() {
    let fixture = produced(&specified_feedback_pair());
    let other = produced(&overlapping_loops());
    let ctx = cpu();

    // A wrong expected identity: a malformed one, and another fixture's.
    assert!(consume_cyclic_family(&fixture.bytes, &"0".repeat(64), &ctx).is_err());
    assert!(matches!(
        consume_cyclic_family(&fixture.bytes, &other.identity, &ctx),
        Err(CyclicArtifactError::Mismatch)
    ));
    // A corrupted byte inside the checksummed body fails the container checks.
    let mut flipped = fixture.bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0x01;
    assert!(consume_cyclic_family(&flipped, &fixture.identity, &ctx).is_err());

    // Re-encoding the unchanged sections still replays, so each refusal below is
    // caused by its own edit.
    let (record, contract) = sections(&fixture.bytes);
    let control = reencode(&record, &contract, &fixture.identity);
    assert_eq!(
        pretty(&consume_cyclic_family(&control, &fixture.identity, &ctx).unwrap()),
        fixture.report
    );

    // A tampered report: the replay no longer equals the stored answer.
    let mut tampered = record.clone();
    assert!(perturb_first_float(&mut tampered["report"]["answer"]));
    assert!(matches!(
        consume_cyclic_family(
            &reencode(&tampered, &contract, &fixture.identity),
            &fixture.identity,
            &ctx
        ),
        Err(CyclicArtifactError::Mismatch)
    ));

    // A tampered contract: the byte-level verification fails.
    let mut edited = contract.clone();
    edited.observation.variables.push(99);
    assert!(
        consume_cyclic_family(
            &reencode(&record, &edited, &fixture.identity),
            &fixture.identity,
            &ctx
        )
        .is_err()
    );
    // Another fixture's self-consistent contract does not bind this request.
    let (_, foreign) = sections(&other.bytes);
    assert!(
        consume_cyclic_family(
            &reencode(&record, &foreign, &fixture.identity),
            &fixture.identity,
            &ctx
        )
        .is_err()
    );

    // An unknown record version is refused before the request is interpreted.
    let mut newer = record;
    newer["version"] = serde_json::json!(3);
    let refused = consume_cyclic_family(
        &reencode(&newer, &contract, &fixture.identity),
        &fixture.identity,
        &ctx,
    )
    .expect_err("an unknown version");
    assert!(
        matches!(&refused, CyclicArtifactError::Invalid(m) if m.starts_with(antecedent_core::reason_details::cyclic_family::VERSION_UNSUPPORTED)),
        "{refused:?}"
    );
}
