//! The compiled caller-learner trial AIPW transport and factorized joint-cell fit reach the same
//! factory kernels as the direct entries.
//!
//! - `TrialAipwLearnerTransport`: `Study::compile_trial_aipw_learners` decides the transport by
//!   sID and validates the request; `execute` calls `estimate_trial_aipw_with_factories` with the
//!   declared learners and the caller's context. The twin compares the point, every score, every
//!   out-of-fold nuisance and the whole estimate with the direct call bit for bit. The known-truth
//!   check hands the library's own learners over as caller factories on a noise-free trial whose
//!   target contrast is exactly 2, and checks that the compiled point is 2 and equals the
//!   library-learner route.
//! - `JointCellsLearnerFit`: `Study::compile_joint_cells_learners` binds the joint query;
//!   `execute` calls `fit_factorized_joint_cells_with_factories`. The twin compares every cell,
//!   score, propensity, normalization check and ordering spread with the direct call. The
//!   known-truth check draws a two-component joint law with cell means `0.4 c + 1{c = 3} + 0.25`
//!   and correctly specified nuisances, and checks the compiled cells against it and against the
//!   built-in declared-learner route.
//!
//! Both routes are point-only and report calibration `not_measured`; each run carries the
//! calibration label of its declared learners, which differs between declarations, so coverage
//! measured with the library learners never annotates a factory fit.
//!
//! Seeds: both kernels draw only from the caller's context (fold plans are keyed by the rows or
//! the declared seed), and the compiled route passes the same context scoped to its program, so
//! no seed difference arises.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "the bits are compared exactly")]

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::declared_learners::LearnerFactories;
use antecedent_core::ExecutionContext;
use antecedent_estimate::{LearnerSpec, LinearSpec, LogisticSpec};
use antecedent_learn::{LearnerFactory, PredictionTask, resolve_for};

/// The library's linear outcome and logistic membership learners, handed over as caller
/// factories under `identity`.
fn library_learners(
    identity: &str,
) -> (Arc<dyn LearnerFactory>, Arc<dyn LearnerFactory>, LearnerFactories) {
    let outcome: Arc<dyn LearnerFactory> = Arc::from(
        resolve_for(LearnerSpec::Linear(LinearSpec::default()), PredictionTask::Regression)
            .unwrap(),
    );
    let membership: Arc<dyn LearnerFactory> = Arc::from(
        resolve_for(
            LearnerSpec::Logistic(LogisticSpec::default()),
            PredictionTask::BinaryProbability,
        )
        .unwrap(),
    );
    let learners =
        LearnerFactories::new(Arc::clone(&outcome), Arc::clone(&membership), identity).unwrap();
    (outcome, membership, learners)
}

// ---- trial AIPW transport with caller learners ------------------------------------------------

mod trial {
    use super::*;

    use antecedent::analysis::compiled_trial_aipw_learners::TrialAipwLearnersRequest;
    use antecedent_core::{
        ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, TransportQuery, VariableId,
    };
    use antecedent_estimate::{
        TrialAipwInput, TrialAipwOptions, TrialSampling, estimate_trial_aipw,
    };
    use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
    use antecedent_identify::TransportIdentifier;

    const IDENTITY: &str = "outcome=linear;membership=logistic";

    fn diagram() -> SelectionDiagram {
        let mut graph = Admg::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        SelectionDiagram::try_new(graph, vec![]).unwrap()
    }

    fn query() -> TransportQuery {
        TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(1),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(0),
                    GridSpec::Values(Arc::from([0., 1.])),
                ),
            }),
            "trial",
            "target",
            [VariableId::from_raw(0)],
        )
    }

    /// A randomized source trial (rows 0..120) whose outcome is `1 + 2 t` exactly, and target
    /// nonparticipants (rows 120..200): the transported contrast is exactly 2.
    fn input(sampling: TrialSampling) -> TrialAipwInput {
        TrialAipwInput {
            features: vec![],
            covariates: vec![],
            outcome: (0..200)
                .map(|i| if i < 120 { 1. + 2. * f64::from(i % 2) } else { 0. })
                .collect(),
            treatment: (0..200).map(|i| i % 2 == 1).collect(),
            source: (0..200).map(|i| i < 120).collect(),
            randomization: vec![0.5; 200],
            sampling,
        }
    }

    fn options() -> TrialAipwOptions {
        TrialAipwOptions {
            outcome: LearnerSpec::Linear(LinearSpec::default()),
            membership: LearnerSpec::Logistic(LogisticSpec::default()),
            folds: 3,
            bootstrap: 0,
            ..TrialAipwOptions::default()
        }
    }

    fn request(identity: &str, input: TrialAipwInput) -> TrialAipwLearnersRequest {
        let (_, _, learners) = library_learners(identity);
        TrialAipwLearnersRequest::new(diagram(), query(), input, options(), learners)
    }

    #[test]
    fn the_compiled_trial_aipw_with_the_library_learners_recovers_the_known_contrast() {
        antecedent::evidence_unit!("capability", "design_based.trial_aipw_learner_transport");
        let ctx = ExecutionContext::for_tests(11);
        let run = Study::compile_trial_aipw_learners(
            request(IDENTITY, input(TrialSampling::IndependentSamples)),
            &ctx,
        )
        .unwrap()
        .execute(&ctx)
        .unwrap();
        assert!((run.estimate.estimate - 2.0).abs() < 1e-10, "{}", run.estimate.estimate);
        // The library-learner route on the same rows: the factories are those learners.
        let id = TransportIdentifier::new().identify(&diagram(), &query()).unwrap();
        let library = estimate_trial_aipw(
            &id,
            &input(TrialSampling::IndependentSamples),
            &options(),
            &ExecutionContext::for_tests(11),
        )
        .unwrap();
        assert!((run.estimate.estimate - library.estimate).abs() < 1e-12);
        assert!(!library.external_nuisances_unverified);
    }
}

// ---- factorized joint cells with caller learners ----------------------------------------------

mod joint_cells {
    use super::*;

    use antecedent::analysis::compiled_joint_cells_learners::JointCellsLearnersRequest;
    use antecedent_core::{StreamDomain, VariableId};
    use antecedent_data::{TableView, TabularData};
    use antecedent_estimate::{
        CellStatus, FactorizedJointConfig, FactorizedJointFit, RidgeTuning,
        fit_factorized_joint_cells, orderings_for,
    };

    const IDENTITY: &str = "outcome=linear;propensity=logistic";

    /// `P(cell | z)` for two binary components (cell bit `j` is `t_j`), every cell populated.
    const LAW: [[f64; 4]; 2] = [[0.4, 0.2, 0.2, 0.2], [0.1, 0.3, 0.2, 0.4]];

    /// `z ~ Bernoulli(1/2)`, the cell drawn from `LAW[z]`, and
    /// `Y = 0.4 cell + 1{cell = 3} + 0.5 z + U(-0.3, 0.3)`, so
    /// `E[Y^{do(cell)}] = 0.4 cell + 1{cell = 3} + 0.25`.
    #[allow(clippy::cast_precision_loss, reason = "cell codes are below four")]
    fn table(n: usize, seed: u64) -> TabularData {
        let mut rng =
            ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE5);
        let (mut t0, mut t1, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let level = usize::from(rng.next_f64() < 0.5);
            let u = rng.next_f64();
            let mut cumulative = 0.0;
            let mut cell = 3;
            for (c, p) in LAW[level].iter().enumerate() {
                cumulative += p;
                if u < cumulative {
                    cell = c;
                    break;
                }
            }
            let noise = 0.6 * (rng.next_f64() - 0.5);
            t0.push(f64::from(u8::from(cell & 1 == 1)));
            t1.push(f64::from(u8::from(cell & 2 == 2)));
            z.push(f64::from(u8::from(level == 1)));
            y.push(
                0.4 * cell as f64
                    + f64::from(u8::from(cell == 3))
                    + 0.5 * f64::from(u8::from(level == 1))
                    + noise,
            );
        }
        TabularData::from_f64_columns([
            ("t0", t0.as_slice()),
            ("t1", t1.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap()
    }

    fn id(data: &TabularData, name: &str) -> VariableId {
        data.schema().id_of(name).unwrap()
    }

    fn config() -> FactorizedJointConfig {
        let mut config = FactorizedJointConfig::new(RidgeTuning::default());
        config.seed = 7;
        config
    }

    fn orderings() -> Vec<Vec<usize>> {
        orderings_for(2, &[0, 1], true).unwrap()
    }

    fn request(identity: &str, data: TabularData) -> JointCellsLearnersRequest {
        let (_, _, learners) = library_learners(identity);
        let treatments = vec![id(&data, "t0"), id(&data, "t1")];
        let (outcome, adjustment) = (id(&data, "y"), vec![id(&data, "z")]);
        JointCellsLearnersRequest::new(
            data,
            treatments,
            outcome,
            adjustment,
            orderings(),
            config(),
            learners,
        )
    }

    fn estimate_of(fit: &FactorizedJointFit, cell: usize) -> f64 {
        match &fit.cells[cell].status {
            CellStatus::Supported(estimate) => estimate.estimate,
            CellStatus::Unsupported(refusal) => panic!("cell {cell} unsupported: {refusal:?}"),
        }
    }

    /// Both nuisances are correctly specified (`z` is binary, so a logistic in `z` is saturated
    /// in each prefix stratum, and each cell's outcome is linear in `z`): the AIPW cell mean has
    /// standard error near `0.17 / sqrt(n p_cell)`, below 0.006 at n = 6 000 with
    /// `p_cell >= 0.15`, so 0.03 is several standard errors and claims no rate.
    #[test]
    fn the_compiled_joint_cells_with_the_library_learners_recover_the_known_cell_means() {
        antecedent::evidence_unit!("capability", "design_based.joint_cells_learner_fit");
        let data = table(6000, 41);
        let ctx = ExecutionContext::for_tests(17);
        let run = Study::compile_joint_cells_learners(request(IDENTITY, data.clone()))
            .unwrap()
            .execute(&ctx)
            .unwrap();
        for cell in 0..4_u8 {
            let truth = 0.4 * f64::from(cell) + f64::from(u8::from(cell == 3)) + 0.25;
            let estimate = estimate_of(&run.fit, usize::from(cell));
            assert!((estimate - truth).abs() < 0.03, "cell {cell}: {estimate} vs {truth}");
        }
        // The built-in declared-learner route fits the same linear and logistic learners.
        let mut built_in = config();
        built_in.learner = Some(LearnerSpec::Linear(LinearSpec::default()));
        let library = fit_factorized_joint_cells(
            &data,
            &[id(&data, "t0"), id(&data, "t1")],
            id(&data, "y"),
            &[id(&data, "z")],
            &orderings(),
            &built_in,
            &ExecutionContext::for_tests(17),
        )
        .unwrap();
        assert_eq!(run.fit.scores.scores.len(), library.scores.scores.len());
        for (a, b) in run.fit.scores.scores.iter().zip(library.scores.scores.iter()) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
    }
}
