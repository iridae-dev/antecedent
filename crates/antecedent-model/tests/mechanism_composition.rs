//! Composition of independently fitted mechanisms against closed-form and
//! enumerated truth, with the refusals that individually valid mechanisms owe.
//!
//! Hand-computed oracle (linear-Gaussian chain), with
//!   X = 1 + 2 `e_X`
//!   M = 0.5 + 2 X + 1 `e_M`
//!   Y = -1 + 0.5 X + 3 M + 0.5 `e_Y`
//! so that Y = 0.5 + 6.5 X + 3 `e_M` + `e_Y`:
//!   E[X]=1, E[M]=2.5, E[Y]=7
//!   Var X=4, Var M=17, Var Y=178.25
//!   Cov(X,M)=8, Cov(X,Y)=26, Cov(M,Y)=55
//!   do(X=2): E[M]=4.5, E[Y]=13.5, Var M=1, Var Y=9.25, Cov(M,Y)=3
//!   do(M=1): E[Y]=2.5, Var Y=1.25, Cov(X,Y)=2
//!   E[Y|do(X=1)] - E[Y|do(X=0)] = 6.5

#![allow(
    clippy::needless_range_loop,
    reason = "enumerated finite-SCM oracles index their tables by the level of each variable"
)]

use antecedent_model::compose::{
    ComposedLinearGaussian, ComposedModelSpec, ContrastArm, Domain, MeanContrast, MechanismContext,
    MechanismDescriptor, MechanismForm, MechanismOrigin, MechanismProvenance, ParentBinding,
    PosteriorDependence,
};

const TOL: f64 = 1e-12;

fn provenance(var: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{var}"),
        evidence_id: format!("data:{var}"),
    }
}

fn binding(var: &str) -> ParentBinding {
    ParentBinding {
        variable: var.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    }
}

fn lg(var: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: var.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        parents: parents.iter().map(|(p, _)| binding(p)).collect(),
        conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: provenance(var),
        latents: Vec::new(),
        uncertainty: None,
    }
}

fn spec_of(mechanisms: Vec<MechanismDescriptor>) -> ComposedModelSpec {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.parents {
            edges.push((p.variable.clone(), m.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    }
}

fn chain() -> Vec<MechanismDescriptor> {
    vec![
        lg("X", 1.0, 2.0, &[]),
        lg("M", 0.5, 1.0, &[("X", 2.0)]),
        lg("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ]
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

#[test]
fn composition_matches_the_hand_computed_gaussian_scm() {
    let model = ComposedLinearGaussian::compile(&spec_of(chain())).unwrap();
    let obs = model.law(&[]).unwrap();
    near(obs.mean_of("X").unwrap(), 1.0);
    near(obs.mean_of("M").unwrap(), 2.5);
    near(obs.mean_of("Y").unwrap(), 7.0);
    near(obs.variance_of("X").unwrap(), 4.0);
    near(obs.variance_of("M").unwrap(), 17.0);
    near(obs.variance_of("Y").unwrap(), 178.25);
    near(obs.covariance_of("X", "M").unwrap(), 8.0);
    near(obs.covariance_of("X", "Y").unwrap(), 26.0);
    near(obs.covariance_of("M", "Y").unwrap(), 55.0);

    let do_x = model.law(&[("X", 2.0)]).unwrap();
    near(do_x.mean_of("M").unwrap(), 4.5);
    near(do_x.mean_of("Y").unwrap(), 13.5);
    near(do_x.variance_of("X").unwrap(), 0.0);
    near(do_x.variance_of("M").unwrap(), 1.0);
    near(do_x.variance_of("Y").unwrap(), 9.25);
    near(do_x.covariance_of("M", "Y").unwrap(), 3.0);

    let do_m = model.law(&[("M", 1.0)]).unwrap();
    near(do_m.mean_of("Y").unwrap(), 2.5);
    near(do_m.variance_of("Y").unwrap(), 1.25);
    near(do_m.mean_of("X").unwrap(), 1.0);
    near(do_m.covariance_of("X", "Y").unwrap(), 2.0);

    let ate = MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    };
    let effect = model.mean_contrast(&ate).unwrap();
    near(effect, 6.5);
    assert_eq!(effect.to_bits(), full_law_mean_contrast(&model, &ate).to_bits());
}

fn full_law_mean_contrast(model: &ComposedLinearGaussian, contrast: &MeanContrast) -> f64 {
    let mut total = 0.0;
    for arm in &contrast.arms {
        let pairs: Vec<_> = arm.interventions.iter().map(|(v, x)| (v.as_str(), *x)).collect();
        total += arm.weight * model.law(&pairs).unwrap().mean_of(&contrast.outcome).unwrap();
    }
    total
}

fn wide_chain(width: usize) -> (Vec<String>, ComposedLinearGaussian) {
    let names: Vec<_> = (0..width).map(|i| format!("v{i:03}")).collect();
    let mechanisms = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let parents: Vec<_> =
                (i.saturating_sub(2)..i).map(|p| (names[p].as_str(), 0.4)).collect();
            lg(name, 0.7, 1.0, &parents)
        })
        .collect();
    let model = ComposedLinearGaussian::compile(&spec_of(mechanisms)).unwrap();
    (names, model)
}

#[test]
#[ignore = "comparative release performance probe"]
fn measure_gaussian_mean_contrast() {
    use std::{hint::black_box, time::Instant};

    for (width, arms, iterations) in [(4, 2, 1_000), (16, 8, 200), (64, 8, 20), (128, 8, 5)] {
        let (names, model) = wide_chain(width);
        let contrast = MeanContrast {
            outcome: names[width - 1].clone(),
            arms: (0..arms)
                .map(|i| ContrastArm {
                    weight: if i % 2 == 0 { 0.3 } else { -0.5 },
                    interventions: vec![(names[width / 2].clone(), f64::from(i) / 3.0 - 1.0)],
                })
                .collect(),
        };
        let reference = || full_law_mean_contrast(black_box(&model), black_box(&contrast));
        let optimized = || black_box(&model).mean_contrast(black_box(&contrast)).unwrap();
        assert_eq!(reference().to_bits(), optimized().to_bits());
        let mut samples = [Vec::new(), Vec::new()];
        for i in 0..10 {
            for j in [i % 2, 1 - i % 2] {
                let run = if j == 0 { &reference as &dyn Fn() -> f64 } else { &optimized };
                let start = Instant::now();
                for _ in 0..iterations {
                    black_box(run());
                }
                samples[j].push(start.elapsed().as_nanos() / iterations);
            }
        }
        println!("GAUSSIAN_MEAN width={width} arms={arms} samples_ns={samples:?}");
    }
}

#[test]
#[ignore = "comparative release performance probe"]
fn measure_retained_gaussian_conditioning() {
    use antecedent_stats::result_law::{GaussianLaw, NormalityBasis};
    use std::{hint::black_box, time::Instant};

    for (width, iterations) in [(16, 200), (64, 30), (128, 10)] {
        let (names, model) = wide_chain(width);
        let interventions = [(names[1].as_str(), 1.3)];
        let joint = model.law(&interventions).unwrap();
        let retained = GaussianLaw::new(
            joint.mean().to_vec(),
            joint.covariance_matrix(),
            NormalityBasis::DeclaredModelLaw,
        )
        .unwrap();
        let observe = [(names[width / 2].as_str(), -0.75), (names[width / 4].as_str(), 0.1)];
        let reference =
            || black_box(&model).law(&interventions).unwrap().condition(&observe).unwrap();
        let reuse =
            || black_box(&model).condition_retained_law(black_box(&retained), &observe).unwrap();
        let old = reference();
        let new = reuse();
        let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(old.variables(), new.variables());
        assert_eq!(old.observed(), new.observed());
        assert_eq!(bits(old.mean()), bits(new.mean()));
        assert_eq!(bits(old.covariance_matrix()), bits(new.covariance_matrix()));
        assert_eq!(old.evidence_log_density().to_bits(), new.evidence_log_density().to_bits());

        let mut samples = [Vec::new(), Vec::new()];
        for trial in 0..10 {
            for j in [trial % 2, 1 - trial % 2] {
                let start = Instant::now();
                for _ in 0..iterations {
                    black_box(if j == 0 { reference() } else { reuse() });
                }
                samples[j].push(start.elapsed().as_nanos() / iterations);
            }
        }
        println!("GAUSSIAN_CONDITION width={width} samples_ns={samples:?}");
    }
}
