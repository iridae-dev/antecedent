//! Frozen external and analytical oracle checks for advanced SCM mechanisms.

use std::sync::Arc;

use antecedent_core::{
    CausalRng, CausalSchemaBuilder, ExecutionContext, Intervention, MeasurementSpec, RoleHint,
    SmallRoleSet, Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, KdeDoSampler, McmcDoSampler, MechanismFamily,
    MechanismRegistry, MechanismSlot, MechanismWorkspace, SelectionPolicy, interventional_mean,
};
use serde_json::Value as JsonValue;

fn idx_f64(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("test index fits u32"))
}

fn json_usize(value: &JsonValue, label: &str) -> usize {
    usize::try_from(value.as_u64().expect(label)).expect("fits usize")
}

fn fixture(path: &str) -> JsonValue {
    let raw = match path {
        "mechanisms" => {
            include_str!(
                "../../../assurance/verification/conformance/gcm/discrete_hierarchical_glm/expected.json"
            )
        }
        "bvar" => include_str!(
            "../../../assurance/verification/conformance/gcm/minnesota_bvar/expected.json"
        ),
        "lgssm" => {
            include_str!("../../../assurance/verification/conformance/gcm/lgssm/expected.json")
        }
        "gp" => include_str!(
            "../../../assurance/verification/conformance/gcm/gaussian_process/expected.json"
        ),
        "do" => include_str!(
            "../../../assurance/verification/conformance/gcm/do_sampling_grid/expected.json"
        ),
        _ => panic!("unknown fixture"),
    };
    serde_json::from_str(raw).expect("fixture JSON")
}

fn table(names: &[&str], columns: Vec<Vec<f64>>) -> TabularData {
    let n = columns[0].len();
    let mut builder = CausalSchemaBuilder::new();
    for name in names {
        builder
            .add_variable(
                *name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let columns = columns
        .into_iter()
        .enumerate()
        .map(|(index, values)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(index).expect("fit")),
                    Arc::from(values),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
}

fn chain_model(data: &TabularData, family: MechanismFamily) -> CompiledCausalModel {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let compiled = CompiledCausalModel::compile(graph).unwrap();
    let registry = if matches!(family, MechanismFamily::Discrete) {
        MechanismRegistry::standard()
    } else {
        MechanismRegistry::with_bayesian_families()
    };
    let (store, _) = registry
        .assign_and_fit_kernel(&compiled, data, SelectionPolicy::RequireFamily(family))
        .unwrap();
    compiled.with_mechanisms(store)
}

#[test]
fn discrete_and_hierarchical_glm_match_their_independent_oracles() {
    let expected = fixture("mechanisms");
    let n = json_usize(&expected["data"]["n"], "n");
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for index in 0..n {
        let parent = if index < n / 2 { 0.0 } else { 1.0 };
        x[index] = parent;
        y[index] = if index % 8 == 0 { 1.0 - parent } else { parent };
    }
    let data = table(&["x", "y"], vec![x, y]);
    let tolerance = expected["acceptance"]["coefficient_atol"].as_f64().unwrap();

    let discrete = chain_model(&data, MechanismFamily::Discrete);
    let MechanismSlot::Discrete { logit_coeffs: Some(coefficients), .. } =
        discrete.mechanisms.get(DenseNodeId::from_raw(1))
    else {
        panic!("conditional discrete slot");
    };
    let unpenalized = expected["reference"]["unpenalized_logit_coefficients"].as_array().unwrap();
    let unpen_intercept = unpenalized[0].as_f64().unwrap();
    let unpen_slope = unpenalized[1].as_f64().unwrap();
    assert!((coefficients[2] - unpen_intercept).abs() <= tolerance);
    assert!((coefficients[3] - unpen_slope).abs() <= tolerance);

    // EB λ must shrink the slope on non-separated data via always-on ridge,
    // not only as a separation fallback.
    let hierarchical = chain_model(&data, MechanismFamily::HierarchicalGlm);
    let MechanismSlot::Discrete { logit_coeffs: Some(coefficients), .. } =
        hierarchical.mechanisms.get(DenseNodeId::from_raw(1))
    else {
        panic!("hierarchical GLM slot");
    };
    // The retained two-cell reference independently derives the current logistic-pilot EB
    // strength and solves the penalized score. The older reviewed fixture used an OLS pilot.
    let logistic_eb: JsonValue =
        serde_json::from_str(include_str!("oracle_data/hierarchical_logit_eb_reference.json"))
            .unwrap();
    let ridge = logistic_eb["coefficients"].as_array().unwrap();
    let ridge_intercept = ridge[0].as_f64().unwrap();
    let ridge_slope = ridge[1].as_f64().unwrap();
    assert!((coefficients[2] - ridge_intercept).abs() <= tolerance);
    assert!((coefficients[3] - ridge_slope).abs() <= tolerance);
    assert!(
        (ridge_slope - unpen_slope).abs() > 0.05,
        "fixture must keep a clear EB-ridge vs unpenalized gap"
    );
    assert!(
        (coefficients[3] - unpen_slope).abs() > 0.05,
        "HierarchicalGlm must apply EB ridge on ordinary data (got slope {})",
        coefficients[3]
    );
}

fn analytic_do_model() -> CompiledCausalModel {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let compiled = CompiledCausalModel::compile(graph).unwrap();
    compiled.with_mechanisms(CompiledMechanismStore {
        slots: Arc::from([
            MechanismSlot::LinearGaussian { intercept: 0.0, coeffs: Arc::from([]), sigma: 1.0 },
            MechanismSlot::LinearGaussian { intercept: 1.0, coeffs: Arc::from([2.0]), sigma: 0.5 },
        ]),
    })
}

fn moments(values: &[f64]) -> (f64, f64) {
    let n = idx_f64(values.len());
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / n;
    (mean, variance)
}

#[test]
fn do_samplers_calibrate_to_analytic_linear_gaussian_target() {
    let expected = fixture("do");
    let model = analytic_do_model();
    let intervention = [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))];
    let mean_target = expected["model"]["outcome_mean"].as_f64().unwrap();
    let variance_target = expected["model"]["outcome_variance"].as_f64().unwrap();
    let seeds = expected["acceptance"]["seeds"].as_array().unwrap();
    let ctx = ExecutionContext::for_tests(0);
    for seed in seeds {
        let seed = seed.as_u64().unwrap();
        let mut workspace = MechanismWorkspace::default();
        let mut rng = CausalRng::from_seed(seed);
        let ancestral = interventional_mean(
            &model,
            &intervention,
            VariableId::from_raw(1),
            json_usize(&expected["acceptance"]["ancestral_draws"], "ancestral_draws"),
            &mut rng,
            &mut workspace,
            &ctx,
        )
        .unwrap();
        assert!(
            (ancestral - mean_target).abs()
                <= expected["acceptance"]["mean_atol"]["ancestral"].as_f64().unwrap()
        );

        let mut rng = CausalRng::from_seed(seed);
        let kde = KdeDoSampler::new(VariableId::from_raw(1))
            .sample_kernel(
                &model,
                &intervention,
                json_usize(&expected["acceptance"]["kde_draws"], "kde_draws"),
                &mut rng,
                &mut workspace,
                &ctx,
            )
            .unwrap();
        let (mean, variance) = moments(&kde.values);
        assert!(
            (mean - mean_target).abs()
                <= expected["acceptance"]["mean_atol"]["kde"].as_f64().unwrap()
        );
        let variance_atol = expected["acceptance"]["variance_atol"]["kde"].as_f64().unwrap();
        assert!((variance - variance_target).abs() <= variance_atol);
        // Observed deviation across the seeds is <= 0.007: a KDE sampler that inflates or deflates
        // the spread by 10% (0.025 of variance) must not pass.
        assert!((variance - variance_target).abs() <= 0.02, "seed {seed}: KDE variance={variance}");

        let mut rng = CausalRng::from_seed(seed);
        let mcmc = McmcDoSampler::new(VariableId::from_raw(1))
            .sample_kernel(
                &model,
                &intervention,
                json_usize(&expected["acceptance"]["mcmc_draws"], "mcmc_draws"),
                &mut rng,
                &mut workspace,
                &ctx,
            )
            .unwrap();
        let (mean, mcmc_variance) = moments(&mcmc.values);
        assert!(
            (mean - mean_target).abs()
                <= expected["acceptance"]["mean_atol"]["mcmc"].as_f64().unwrap(),
            "seed {seed}: MCMC mean={mean}"
        );
        // The chain's spread is the analytic 0.5^2; observed deviation across seeds <= 0.006.
        assert!(
            (mcmc_variance - variance_target).abs() <= 0.03,
            "seed {seed}: MCMC variance={mcmc_variance} vs {variance_target}"
        );
        let rate = mcmc.accept_rate.unwrap();
        let band = expected["acceptance"]["mcmc_accept_rate"].as_array().unwrap();
        assert!(rate >= band[0].as_f64().unwrap() && rate <= band[1].as_f64().unwrap());
    }
}
