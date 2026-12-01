//! Engineering tests of the surface `compiled_twins_sensitivity_ranges.rs` covers. `compiled_twins_sensitivity_ranges.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "bits are compared exactly; the fixtures are small and use model notation"
)]

use antecedent::analysis::sensitivity_range::{SensitivityRangeOutcome, SensitivityRangeRequest};
use antecedent::analysis::target_validation::result_refutation_target;
use antecedent::{InferenceMode, PreparedStudy, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, MediationContrast, MediationQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_validate::target_native::TargetFamily;
use antecedent_validate::{
    AssumptionRange, EffectInterval, EffectScale, benchmark_bound, evalue_range, linear_adjustment_fit, mediation_range,
    mediation_sensitivity_fit,
    ovb_range,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x5345_4E53)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Run `body` on a thread with the stack a prepared study result needs in a debug build.
fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

/// `SplitMix64` uniform stream.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * w).cos()
    }

    fn bernoulli(&mut self, p: f64) -> f64 {
        if self.next() < p { 1.0 } else { 0.0 }
    }
}

fn dag(variables: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(variables);
    for &(a, b) in edges {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph
}

/// Prepare `query` on `data` under `graph` and estimate it once on the same table.
fn prepared(data: &TabularData, graph: Dag, query: CausalQuery) -> (PreparedStudy, StudyResult) {
    let context = ctx();
    let prepared = Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&context)
        .unwrap();
    let result = prepared.estimate(data, &context).unwrap();
    (prepared, result)
}

fn same_range(compiled: &AssumptionRange, direct: &AssumptionRange) {
    assert_eq!(compiled.target.identity(), direct.target.identity(), "target");
    assert_eq!(compiled.assumption, direct.assumption);
    assert_eq!(compiled.parameter, direct.parameter);
    assert_eq!(compiled.tested.len(), direct.tested.len());
    for (a, b) in compiled.tested.iter().zip(direct.tested.iter()) {
        assert_eq!(a.parameter.to_bits(), b.parameter.to_bits());
        assert_eq!(a.target.to_bits(), b.target.to_bits(), "target at {}", a.parameter);
        assert_eq!(a.test.map(f64::to_bits), b.test.map(f64::to_bits), "test at {}", a.parameter);
    }
    assert_eq!(compiled.break_even.map(f64::to_bits), direct.break_even.map(f64::to_bits));
    assert_eq!(
        compiled.break_even_significance.map(f64::to_bits),
        direct.break_even_significance.map(f64::to_bits)
    );
    assert_eq!(compiled.identity, direct.identity);
}

// ------------------------------------------------------------------ hand-written least squares

// ------------------------------------------------------------------ fixtures

/// `t` (0/1), `y`, `z1`, `z2`: both covariates confound the treatment and the outcome.
struct Confounded {
    t: Vec<f64>,
    y: Vec<f64>,
    z1: Vec<f64>,
    z2: Vec<f64>,
}

impl Confounded {
    fn new(n: usize, seed: u64) -> Self {
        let mut s = Stream(seed);
        let (mut t, mut y, mut z1, mut z2) = (vec![], vec![], vec![], vec![]);
        for _ in 0..n {
            let a = s.normal();
            let b = s.normal();
            let treated = s.bernoulli(1.0 / (1.0 + (-(0.6 * a + 0.5 * b)).exp()));
            t.push(treated);
            y.push(0.7 * treated + 0.8 * a + 0.6 * b + s.normal());
            z1.push(a);
            z2.push(b);
        }
        Self { t, y, z1, z2 }
    }

    fn table(&self) -> TabularData {
        TabularData::from_f64_columns([
            ("t", self.t.as_slice()),
            ("y", self.y.as_slice()),
            ("z1", self.z1.as_slice()),
            ("z2", self.z2.as_slice()),
        ])
        .unwrap()
    }

    /// The study adjusting for both covariates.
    fn full(&self) -> (PreparedStudy, StudyResult) {
        prepared(
            &self.table(),
            dag(4, &[(2, 0), (2, 1), (3, 0), (3, 1), (0, 1)]),
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v(0), v(1))),
        )
    }

    /// The study whose graph omits `z2`'s edges, so it adjusts for `z1` alone.
    fn short(&self) -> (PreparedStudy, StudyResult) {
        prepared(
            &self.table(),
            dag(4, &[(2, 0), (2, 1), (0, 1)]),
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v(0), v(1))),
        )
    }

    fn column(&self, id: VariableId) -> &[f64] {
        match id.raw() {
            0 => &self.t,
            1 => &self.y,
            2 => &self.z1,
            _ => &self.z2,
        }
    }
}

/// `t` (0/1), `m`, `y`: `t -> m -> y` and `t -> y`.
struct Mediated {
    t: Vec<f64>,
    m: Vec<f64>,
    y: Vec<f64>,
}

impl Mediated {
    fn new(n: usize, seed: u64) -> Self {
        let mut s = Stream(seed);
        let (mut t, mut m, mut y) = (vec![], vec![], vec![]);
        for _ in 0..n {
            let treated = s.bernoulli(0.5);
            let mediator = 0.7 * treated + s.normal();
            t.push(treated);
            m.push(mediator);
            y.push(0.2 * treated + 0.9 * mediator + s.normal());
        }
        Self { t, m, y }
    }

    fn study(&self) -> (PreparedStudy, StudyResult) {
        let data = TabularData::from_f64_columns([
            ("t", self.t.as_slice()),
            ("m", self.m.as_slice()),
            ("y", self.y.as_slice()),
        ])
        .unwrap();
        prepared(
            &data,
            dag(3, &[(0, 1), (0, 2), (1, 2)]),
            CausalQuery::Mediation(MediationQuery::binary(
                v(0),
                v(2),
                [v(1)],
                MediationContrast::NaturalIndirect,
            )),
        )
    }
}

// ------------------------------------------------------------------ twins

#[test]
fn compiled_omitted_variable_bias_equals_the_direct_fit_range_and_benchmarks() {
    on_large_stack(|| {
        let fixture = Confounded::new(400, 11);
        let (study, result) = fixture.full();
        let adjustment: Vec<VariableId> = result.estimand.adjustment_set.to_vec();
        let covariates: Vec<Vec<f64>> =
            adjustment.iter().map(|&id| fixture.column(id).to_vec()).collect();
        let request = SensitivityRangeRequest::omitted_variable_bias();
        let outcome = study.sensitivity_range(&result, &request, &ctx()).unwrap();
        let SensitivityRangeOutcome::OmittedVariableBias {
            fit,
            covariates: read,
            benchmarks,
            range,
        } = outcome
        else {
            panic!("an omitted-variable-bias outcome");
        };

        let direct = linear_adjustment_fit(&fixture.y, &fixture.t, &covariates).unwrap();
        assert_eq!(read, adjustment);
        assert_eq!(fit.summary.estimate.to_bits(), direct.summary.estimate.to_bits());
        assert_eq!(fit.summary.standard_error.to_bits(), direct.summary.standard_error.to_bits());
        assert_eq!(fit.summary.dof.to_bits(), direct.summary.dof.to_bits());
        assert_eq!(fit, direct);
        let target = result_refutation_target(&result).unwrap();
        same_range(&range, &ovb_range(target, &direct.summary, 1.0, 0.05, 1.0).unwrap());
        assert_eq!(benchmarks.len(), covariates.len());
        for (j, bound) in benchmarks.iter().enumerate() {
            let expected =
                benchmark_bound(direct.r2_treatment[j], direct.r2_outcome[j], 1.0, 1.0).unwrap();
            assert_eq!(bound.r2dz.to_bits(), expected.r2dz.to_bits());
            assert_eq!(bound.r2yz.to_bits(), expected.r2yz.to_bits());
        }
    });
}

#[test]
fn compiled_evalue_equals_the_direct_range_of_the_standardized_effect() {
    on_large_stack(|| {
        let fixture = Confounded::new(400, 12);
        let (study, result) = fixture.full();
        let effect = result.estimate().as_effect().unwrap().clone();
        let outcome =
            study.sensitivity_range(&result, &SensitivityRangeRequest::EValue, &ctx()).unwrap();
        let SensitivityRangeOutcome::EValue {
            standardized_effect,
            standardized_standard_error,
            residual_sd,
            bounds,
            range,
        } = outcome
        else {
            panic!("an E-value outcome");
        };
        assert_eq!(standardized_effect.to_bits(), (effect.ate / residual_sd).to_bits());
        let se = effect.se_bootstrap().unwrap_or(effect.se_analytic());
        assert_eq!(
            standardized_standard_error.map(f64::to_bits),
            Some((se / residual_sd).to_bits())
        );
        let (direct_bounds, direct_range) = evalue_range(
            result_refutation_target(&result).unwrap(),
            EffectInterval::Standardized {
                estimate: standardized_effect,
                standard_error: standardized_standard_error,
            },
            EffectScale::StandardizedMeanDifference,
        )
        .unwrap();
        assert_eq!(bounds.point.to_bits(), direct_bounds.point.to_bits());
        assert_eq!(bounds.limit.map(f64::to_bits), direct_bounds.limit.map(f64::to_bits));
        assert_eq!(bounds.risk_ratio.to_bits(), direct_bounds.risk_ratio.to_bits());
        same_range(&range, &direct_range);
    });
}

#[test]
fn compiled_mediation_range_equals_the_direct_fit_and_curve() {
    on_large_stack(|| {
        let fixture = Mediated::new(500, 13);
        let (study, result) = fixture.study();
        // The table holds only the treatment, the mediator and the outcome, so the working
        // model has no covariate whatever the identified adjustment set names.
        let outcome =
            study.sensitivity_range(&result, &SensitivityRangeRequest::Mediation, &ctx()).unwrap();
        let SensitivityRangeOutcome::Mediation { summary, range } = outcome else {
            panic!("a mediation outcome");
        };
        let direct = mediation_sensitivity_fit(&fixture.t, &fixture.m, &fixture.y, &[]).unwrap();
        assert_eq!(summary, direct);
        assert_eq!(summary.rho_tilde.to_bits(), direct.rho_tilde.to_bits());
        let target = result_refutation_target(&result).unwrap();
        assert_eq!(target.family(), TargetFamily::Mediation);
        same_range(&range, &mediation_range(target, &direct).unwrap());
    });
}

// ------------------------------------------------------------------ independent checks

#[test]
fn a_result_from_another_handle_is_refused() {
    on_large_stack(|| {
        let fixture = Confounded::new(200, 31);
        let (study, _) = fixture.full();
        let (_, other) = fixture.short();
        assert!(study.sensitivity_range(&other, &SensitivityRangeRequest::EValue, &ctx()).is_err());
        let mediated = Mediated::new(200, 32);
        let (_, effect_result) = fixture.full();
        let (mediation_study, _) = mediated.study();
        assert!(
            mediation_study
                .sensitivity_range(&effect_result, &SensitivityRangeRequest::Mediation, &ctx())
                .is_err()
        );
    });
}
