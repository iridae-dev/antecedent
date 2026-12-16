// SPDX-License-Identifier: MIT OR Apache-2.0
extern crate serde;
use antecedent_contract::CoverageRecord;
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::{IoError, decode_with_version, predictive_assessment_artifact, to_cbor};
use antecedent_stats::{conformal::ConformalPremise, result_law::*};
use antecedent_validate::{conformal_interval, predictive_assessment::*};
use artifact::{ConformalIntervalArtifact, ConformalIntervalRecord};
use conformal_admission::{Admission, admit, premise_obligation};
use conformal_interval::*;
mod artifact;
mod conformal_admission;
struct ConformalIntervalSpec {
    calibration: Vec<DeclaredLaw>,
    test: Vec<DeclaredLaw>,
    method: ConformalMethod,
    alpha: f64,
    fit: FitDeclaration,
    calibration_keys: Vec<ObservationKey>,
    outcomes: Vec<f64>,
    target: PredictiveTarget,
}
fn main() {
    let ctx = ExecutionContext::for_tests(5);
    for mode in ["repeat", "vary", "distinct"] {
        let n = 1024usize;
        let target = PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "units");
        let mut predictor = PredictorLaws {
            name: "m".into(),
            source: LawSource::Native { model: "m".into() },
            target: target.clone(),
            laws: vec![ForecastLaw::gaussian(0., 1.)],
            fit: FitDeclaration::NotFitted,
        };
        let make = |i: usize, p: &mut PredictorLaws| {
            if mode == "distinct" {
                p.source = LawSource::Native { model: i.to_string() };
            }
            let law = ForecastLaw::gaussian(if mode == "repeat" { 0. } else { i as f64 }, 1.);
            DeclaredLaw::new(
                forecast_law_to_result_law(&law).unwrap(),
                predictor_law_declaration(p).unwrap(),
                OperationOrigin::Form,
            )
            .unwrap()
        };
        let mut spec = ConformalIntervalSpec {
            calibration: (0..n).map(|i| make(i, &mut predictor)).collect(),
            test: vec![make(0, &mut predictor)],
            method: ConformalMethod::Split,
            alpha: 0.1,
            fit: FitDeclaration::NotFitted,
            calibration_keys: (0..n)
                .map(|i| {
                    let mut b = [0; 32];
                    b[..8].copy_from_slice(&i.to_le_bytes());
                    ObservationKey::from_bytes(b)
                })
                .collect(),
            outcomes: vec![2.; n],
            target,
        };
        if mode == "distinct" {
            spec.test = conformal_admission::declare_assumption(
                conformal_admission::ConformalAssumption::CommonPredictor,
                &spec.calibration,
                &spec.test,
            )
            .unwrap();
        }
        assert_eq!(
            spec.calibration[0].identity() == spec.calibration[1].identity(),
            mode != "distinct"
        );
        let mut edge = vec![];
        for mean in [0.0, -0.0, -0.0, 1.0, 0.0] {
            let law = ResultLaw::Gaussian(
                GaussianLaw::new(vec![mean], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
            );
            edge.push(
                DeclaredLaw::new(
                    law,
                    spec.calibration[0].declaration().clone(),
                    OperationOrigin::Form,
                )
                .unwrap(),
            );
        }
        let original = std::mem::replace(&mut spec.calibration, edge);
        let edge_admission = admit(spec.method.variant(), &spec.calibration, &spec.test).unwrap();
        let direct: Vec<_> = spec.calibration.iter().map(DeclaredLaw::content_digest).collect();
        assert_ne!(direct[0], direct[1]);
        assert_eq!(declared_record(&spec, &edge_admission, None).calibration_law_digests, direct);
        spec.calibration = original;
        let s = &spec;
        let admission = || admit(s.method.variant(), &s.calibration, &s.test).unwrap();
        let a = admission();
        let record = || declared_record(s, &a, None);
        let mut r = record();
        let q = r.program_question().unwrap();
        r.calibration = law_values(&s.calibration, &s.method, &ctx).unwrap();
        r.test = law_values(&s.test, &s.method, &ctx).unwrap();
        let result =
            calibrate(&s.method, s.alpha, &r.calibration, &s.outcomes, &r.test, &ctx).unwrap();
        let seal = || ConformalIntervalArtifact::seal(r.clone(), result.clone()).unwrap();
        let art = seal();
        let bytes = art.to_bytes("example").unwrap();
        ConformalIntervalArtifact::from_bytes(&bytes, Some(art.identity()), &ctx).unwrap();
        println!("{q:?} {}", art.identity());
        std::io::Write::write_all(&mut std::io::stdout(), &bytes).unwrap();
        macro_rules! bench {
            ($label:expr,$body:expr) => {{
                let start = std::time::Instant::now();
                for _ in 0..8 {
                    std::hint::black_box($body);
                }
                eprintln!("{}-{mode},{}", $label, start.elapsed().as_micros());
            }};
        }
        bench!("identity", conformal_admission::set_identity(&s.calibration));
        bench!("admit", admission());
        bench!("record", record());
        bench!("question", r.program_question().unwrap());
        bench!("seal", seal());
        bench!("export", art.to_bytes("example").unwrap());
        bench!("combined", {
            check_calibration_disjoint(&s.fit, &s.calibration_keys).unwrap();
            let mut r = declared_record(s, &admission(), None);
            std::hint::black_box(r.program_question().unwrap());
            r.calibration = law_values(&s.calibration, &s.method, &ctx).unwrap();
            r.test = law_values(&s.test, &s.method, &ctx).unwrap();
            let result =
                calibrate(&s.method, s.alpha, &r.calibration, &s.outcomes, &r.test, &ctx).unwrap();
            ConformalIntervalArtifact::seal(r, result).unwrap()
        });
    }
}
