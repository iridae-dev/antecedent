//! Interactive envelope prior must anchor to the first identified atom in
//! original order — before stratified subsample can drop that atom.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::discovery::{GraphPosterior, SamplingSummary};
use antecedent::{BayesianConfig, InferenceMode, LatencyMode, RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
    SmallRoleSet, StreamDomain, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_estimate::{BayesianBackendKind, BayesianGComputationAte};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_prob::{
    ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior, GraphIdentFlag, PriorSet,
    PriorSpec, WeightedGraphSamples, compose_external_priors,
};
use antecedent_validate::ConflictPolicy;

const N_ID: usize = 17; // past the count the default execution budget pays for
const SUBSAMPLE_STREAM: u64 = 0xE11E;

fn toy_table(n: usize) -> TabularData {
    let mut b = CausalSchemaBuilder::new();
    b.add_variable(
        "T",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "Y",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "Z",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::Context),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "W",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::Context),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    let schema = b.build().unwrap();
    let t = VariableId::from_raw(0);
    let y = VariableId::from_raw(1);
    let z = VariableId::from_raw(2);
    let w = VariableId::from_raw(3);
    // Z confounds; W is nearly noise — conflict PPC differs on Z vs W designs.
    let tv: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let zv: Vec<f64> = (0..n).map(|i| (i as f64) * 0.08 - 2.0).collect();
    let wv: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64 * 0.01).collect();
    let yv: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * tv[i] + 1.2 * zv[i] + 0.02 * wv[i]).collect();
    let validity = ValidityBitmap::all_valid(n);
    let cols = vec![
        OwnedColumn::Float64(Float64Column::new(t, Arc::from(tv), validity.clone()).unwrap()),
        OwnedColumn::Float64(Float64Column::new(y, Arc::from(yv), validity.clone()).unwrap()),
        OwnedColumn::Float64(Float64Column::new(z, Arc::from(zv), validity.clone()).unwrap()),
        OwnedColumn::Float64(Float64Column::new(w, Arc::from(wv), validity).unwrap()),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    TabularData::new(storage)
}

fn z_confounder_mask() -> u64 {
    // T=0, Y=1, Z=2: Z→T, Z→Y, T→Y
    let mut m = 0u64;
    m = set_edge(m, 4, 2, 0, true).to_word().expect("a four-variable graph fits one word");
    m = set_edge(m, 4, 2, 1, true).to_word().expect("a four-variable graph fits one word");
    m = set_edge(m, 4, 0, 1, true).to_word().expect("a four-variable graph fits one word");
    m
}

fn w_confounder_mask() -> u64 {
    // T=0, Y=1, W=3: W→T, W→Y, T→Y
    let mut m = 0u64;
    m = set_edge(m, 4, 3, 0, true).to_word().expect("a four-variable graph fits one word");
    m = set_edge(m, 4, 3, 1, true).to_word().expect("a four-variable graph fits one word");
    m = set_edge(m, 4, 0, 1, true).to_word().expect("a four-variable graph fits one word");
    m
}

fn graph_posterior(masks: Vec<u64>) -> GraphPosterior {
    let n = masks.len();
    let w = 1.0 / n as f64;
    GraphPosterior::from_atoms(
        4,
        vec![w; n],
        masks,
        vec![0.0; 16],
        vec![0.0; 16],
        SamplingSummary {
            ess: n as f64,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("test"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn first_identified_dropped(seed: u64, keys: &[u64]) -> bool {
    let weights = vec![1.0 / keys.len() as f64; keys.len()];
    let flags = vec![GraphIdentFlag::Identified; keys.len()];
    let graphs = WeightedGraphSamples::new(weights, flags, keys.to_vec()).unwrap();
    let ctx = ExecutionContext::for_tests(seed);
    // Must match interactive_subsample_graphs_accounted's own stream exactly
    // (StreamDomain::Execute, 0xE11E): domain-separated RNG streams mean a
    // StreamDomain::Test draw at the same seed is an *independent* stream, so
    // a seed found against it would not reproduce the real subsample draw and
    // the search below would not actually guarantee the first atom is
    // dropped by the code path under test.
    let mut rng = ctx.rng.stream_for(StreamDomain::Execute, SUBSAMPLE_STREAM);
    let admitted = antecedent::analysis::interactive_admitted_envelope_atoms(
        keys.len(),
        ctx.memory_limit_bytes(),
    );
    assert!(admitted < keys.len(), "the budget must leave an atom that the subsample can drop");
    let sub = graphs.stratified_interactive_subsample(admitted, &mut rng).unwrap();
    assert!(sub.approximate);
    !sub.graphs
        .identified
        .iter()
        .zip(keys.iter())
        .any(|(flag, key)| *flag == GraphIdentFlag::Identified && *key == keys[0])
}

fn composed_cfg(data: &TabularData) -> BayesianConfig {
    let t = VariableId::from_raw(0);
    let y = VariableId::from_raw(1);
    let z = VariableId::from_raw(2);
    let probe = BayesianGComputationAte {
        backend: BayesianBackendKind::ConjugateGaussian,
        n_draws: 48,
        seed: 3,
        ..BayesianGComputationAte::new()
    };
    let estimand =
        IdentifiedEstimand::backdoor("backdoor.adjustment", Arc::from([z]), ExprId::from_raw(0));
    let query = AverageEffectQuery::binary_ate(t, y);
    let prep = probe.prepare(data, &estimand, &query).unwrap();
    let ncols = prep.design.ncols;
    let t_col = prep.design.treatment_column().expect("treatment column");
    // Far-from-truth treatment mean so conflict shrink is prep-sensitive.
    let mut mean = vec![0.0; ncols];
    mean[t_col] = 8.0;
    let mut source_prior = PriorSet::new();
    source_prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean),
        variance: Arc::from(vec![0.05; ncols]),
    }));
    let sources = Arc::<[ExternalPriorSource]>::from(vec![ExternalPriorSource {
        id: Arc::from("anchor_bank"),
        prior: source_prior,
        weight: ExternalPriorWeight::power(1.0).unwrap(),
        ess: None,
    }]);
    let baseline = PriorSet::weakly_informative(ncols);
    let composed = compose_external_priors(&sources, &baseline).unwrap();
    // p_min=0.0 disables the binary p-value cutoff (which fully zeros alpha for
    // *both* the Z- and W-adjusted designs here — their prior-PPC p-values are
    // 0.0497 and 0.0199, both under the usual 0.05 gate — collapsing both
    // anchors to the same alpha=0 baseline prior and making the two runs
    // indistinguishable regardless of which atom the prior actually anchored
    // to). With only the continuous KL term left, alpha is shrunk by
    // exp(-kl_scale * kl), which differs by design (kl differs because Z is a
    // real confounder and W is near-noise, so their prior/likelihood
    // conflicts differ), so the composed prior — and thus the ATE mean — is
    // genuinely atom-specific, which is what this test needs to observe
    // order-dependent anchoring at all.
    let policy = ConflictPolicy::try_new(0.0, 1.0).unwrap();
    BayesianConfig::conjugate().n_draws(48).prior_from_composed_with_baseline(
        sources,
        composed,
        Some(policy),
        baseline,
    )
}

fn run_envelope(
    data: TabularData,
    gp: GraphPosterior,
    cfg: BayesianConfig,
    seed: u64,
) -> (f64, bool) {
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let result = Study::tabular(data)
        .graph_posterior(gp)
        .query(query)
        .inference(InferenceMode::Bayesian(cfg))
        .latency_mode(LatencyMode::Interactive)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(seed))
        .unwrap();
    let subsampled = result
        .diagnostics
        .iter()
        .any(|d| d.code.as_ref() == "estimate.envelope.interactive_subsample");
    let post = result.posterior.as_ref().expect("posterior");
    let mean = post.summaries.mean[post.effect_column().unwrap()];
    (mean, subsampled)
}

#[test]
fn interactive_envelope_prior_anchors_to_first_identified_before_subsample() {
    let data = toy_table(80);
    let z_mask = z_confounder_mask();
    let w_mask = w_confounder_mask();
    assert_ne!(z_mask, w_mask);

    let mut masks_z_first = vec![z_mask];
    masks_z_first.extend(std::iter::repeat_n(w_mask, N_ID - 1));
    let keys: Vec<u64> = masks_z_first.clone();

    let seed = (0u64..10_000)
        .find(|&s| first_identified_dropped(s, &keys))
        .expect("need a seed that drops the first identified atom under Interactive subsample");

    let cfg = composed_cfg(&data);
    let (mean_z_first, subsampled) =
        run_envelope(data.clone(), graph_posterior(masks_z_first), cfg.clone(), seed);
    assert!(subsampled, "Interactive subsample diagnostic must fire with {N_ID} identified graphs");

    // Same seed, but first-in-order atom is a W-graph. Fixed code anchors the
    // shared prior to that first atom *before* subsample; buggy post-subsample
    // anchoring would often pick the same kept W-atom for both orderings.
    let mut masks_w_first = vec![w_mask];
    masks_w_first.extend(std::iter::repeat_n(w_mask, N_ID - 2));
    masks_w_first.push(z_mask);
    let (mean_w_first, _) = run_envelope(data, graph_posterior(masks_w_first), cfg, seed);

    assert!(
        (mean_z_first - mean_w_first).abs() > 1e-6,
        "prior must follow first-in-order identified atom (z-first={mean_z_first}, w-first={mean_w_first}); \
         equal means suggest post-subsample prior anchoring"
    );
    assert!(mean_z_first.is_finite() && mean_w_first.is_finite());
}

#[test]
fn interactive_envelope_public_estimand_anchors_to_first_contributing_atom() {
    let data = toy_table(80);
    let z_mask = z_confounder_mask();
    let w_mask = w_confounder_mask();
    let mut masks = vec![z_mask];
    masks.extend(std::iter::repeat_n(w_mask, N_ID - 1));
    let seed = (0u64..10_000)
        .find(|&s| first_identified_dropped(s, &masks))
        .expect("need a seed that drops the first identified atom under Interactive subsample");

    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let analysis = Study::tabular(data.clone())
        .graph_posterior(graph_posterior(masks))
        .query(query)
        .inference(InferenceMode::Bayesian(composed_cfg(&data)))
        .latency_mode(LatencyMode::Interactive)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(seed);
    let fresh = analysis.clone().run(&ctx).unwrap();
    let prepared = analysis.prepare(&ctx).unwrap();
    let click = prepared.estimate(&data, &ctx).unwrap();

    for result in [&fresh, &click] {
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "estimate.envelope.interactive_subsample")
        );
        assert_eq!(
            result.estimand.adjustment_set.as_ref(),
            &[VariableId::from_raw(3)],
            "the public estimand must describe the retained W-adjusted atom, not the dropped Z-adjusted atom"
        );
    }
}

#[test]
fn invalid_public_conflict_policy_is_refused_at_study_build() {
    let data = toy_table(100);
    let mut cfg = composed_cfg(&data);
    cfg.external_compose.as_mut().unwrap().conflict_policy =
        Some(ConflictPolicy { p_min: f64::NAN, kl_scale: 1.0 });
    let error = Study::tabular(data).inference(InferenceMode::Bayesian(cfg)).build().unwrap_err();
    assert!(
        matches!(
            &error,
            antecedent::CausalError::Validate(antecedent_validate::ValidationError::Refused { .. })
        ),
        "{error}"
    );
}
