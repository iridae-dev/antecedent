//! Fuzz the operation boundaries of the facade's kernel programs, artifact consumers and
//! planner lowerings (second half). The first byte selects one boundary; the remainder is
//! decoded as the artifact, JSON request or bounded fields that boundary consumes.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent::Study;
use antecedent::analysis::consume_learned_continuous_artifact;
use antecedent::analysis::joint_panel::{
    JointPanelSearchUncertainty, replay_panel_certificate, replay_population_reference,
    replay_reference_decomposition,
};
use antecedent::analysis::latent_soft_intervention::LatentSoftInterventionRequest;
use antecedent::analysis::multi_level_treatment::{
    MultiLevelTargetWire, multi_level_interval_basis, multi_level_normal_interval,
    multi_level_treatment_calibration,
};
use antecedent::analysis::observational_policy::{
    ObservationalPolicyReportWire, ObservationalPolicySpecWire,
    consume_compiled_observational_policy, consume_policy_subsampling,
};
use antecedent::analysis::propagation_chain::{
    compile_deferred_propagation_chain, compile_propagation_chain, consume_propagation_chain,
};
use antecedent::analysis::propagation_chain_decision::{ChainDecisionPlan, compile_chain_decision};
use antecedent::analysis::propagation_chain_robust_decision::{
    ChainRobustDecisionPlan, compile_chain_robust_decision,
};
use antecedent::analysis::sampling_assumption_union::{
    ClusterSamplingAssumptionUnionRequest, IidSamplingAssumptionUnionRequest,
    MovingBlockSamplingAssumptionUnionRequest, PanelBlockSamplingAssumptionUnionRequest,
    SamplingAssumptionUnionRequest, StratifiedClusterSamplingAssumptionUnionRequest,
    StratifiedMovingBlockSamplingAssumptionUnionRequest, consume_cluster_sampling_assumption_union,
    consume_iid_sampling_assumption_union, consume_moving_block_sampling_assumption_union,
    consume_panel_block_sampling_assumption_union, consume_sampling_assumption_union,
    consume_stratified_cluster_sampling_assumption_union,
    consume_stratified_moving_block_sampling_assumption_union,
};
use antecedent::analysis::sequential_policy_reliability::consume_sequential_policy_reliability;
use antecedent::analysis::structure_members::DeclaredStructure;
use antecedent::analysis::temporal_path_transport::{
    ContinuousChainTransportRequest, TemporalPathSpec, consume_continuous_chain_transport,
    consume_sampled_temporal_path_transport, consume_temporal_path_transport,
};
use antecedent::analysis::trial_ipw_transport_decision::{
    TrialIpwRows, consume_trial_ipw_transport_decision,
};
use antecedent::planner::statistical::{
    ModelRole, PosteriorAlgorithm, ResampleUnit, ResamplingMethod,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::learned_continuous_artifact::LearnedContinuousConsumeLimits;
use antecedent_io::sampled_counterfactual_transport_artifact::{
    SampledCounterfactualTransportConsumeLimits, SampledCounterfactualTransportExpectedIdentity,
};
use antecedent_io::sampled_recovery_artifact::{
    SampledRecoveryConsumeLimits, SampledRecoveryExpectation,
};
use antecedent_io::scenario_covariance_artifact::CovarianceSpec;
use antecedent_io_core::PropagationChainRecordWire;
use antecedent_io_core::propagation_chain_record::PropagationChainDraftWire;
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes; every read past the end yields zero.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&byte, rest)) => {
                self.0 = rest;
                byte
            }
            None => 0,
        }
    }

    fn digest(&mut self) -> SemanticDigest {
        let mut bytes = [0u8; 32];
        for slot in &mut bytes {
            *slot = self.byte();
        }
        SemanticDigest::from_bytes(bytes)
    }

    fn real(&mut self) -> f64 {
        f64::from(i16::from_le_bytes([self.byte(), self.byte()])) / 64.0
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

#[allow(deprecated, reason = "the fuzz target still reads the deprecated free-text request wire")]
fn sampling_union(r: &mut Reader, ctx: &ExecutionContext) {
    let program = r.digest();
    let body = r.rest();
    invariants::checked(consume_sampling_assumption_union(body, program, ctx));
    invariants::checked(consume_iid_sampling_assumption_union(body, program, ctx));
    invariants::checked(consume_cluster_sampling_assumption_union(body, program, ctx));
    invariants::checked(consume_stratified_cluster_sampling_assumption_union(body, program, ctx));
    invariants::checked(consume_moving_block_sampling_assumption_union(body, program, ctx));
    invariants::checked(consume_stratified_moving_block_sampling_assumption_union(
        body, program, ctx,
    ));
    invariants::checked(consume_panel_block_sampling_assumption_union(body, program, ctx));
    match r.byte() % 7 {
        0 => drop(serde_json::from_slice::<SamplingAssumptionUnionRequest>(body)),
        1 => drop(serde_json::from_slice::<IidSamplingAssumptionUnionRequest>(body)),
        2 => drop(serde_json::from_slice::<ClusterSamplingAssumptionUnionRequest>(body)),
        3 => drop(serde_json::from_slice::<StratifiedClusterSamplingAssumptionUnionRequest>(body)),
        4 => drop(serde_json::from_slice::<MovingBlockSamplingAssumptionUnionRequest>(body)),
        5 => {
            drop(serde_json::from_slice::<StratifiedMovingBlockSamplingAssumptionUnionRequest>(
                body,
            ));
        }
        _ => drop(serde_json::from_slice::<PanelBlockSamplingAssumptionUnionRequest>(body)),
    }
}

fn temporal_paths(r: &mut Reader, ctx: &ExecutionContext) {
    let program = r.digest();
    let body = r.rest();
    let _ = consume_temporal_path_transport(body, program, ctx);
    let _ = consume_sampled_temporal_path_transport(body, program, ctx);
    let _ = consume_continuous_chain_transport(body, program, ctx);
    assert_eq!(
        serde_json::from_slice::<TemporalPathSpec>(body).is_ok(),
        serde_json::from_slice::<TemporalPathSpec>(body).is_ok()
    );
    assert_eq!(
        serde_json::from_slice::<ContinuousChainTransportRequest>(body).is_ok(),
        serde_json::from_slice::<ContinuousChainTransportRequest>(body).is_ok()
    );
}

fn statistical_names(r: &mut Reader) {
    let role = [
        ModelRole::Outcome,
        ModelRole::Propensity,
        ModelRole::Mediator,
        ModelRole::Instrument,
        ModelRole::Mechanism,
        ModelRole::Nuisance,
    ][usize::from(r.byte()) % 6];
    let unit = [
        ResampleUnit::Row,
        ResampleUnit::Subject,
        ResampleUnit::Cluster,
        ResampleUnit::CalendarBlock,
    ][usize::from(r.byte()) % 4];
    let method = [
        ResamplingMethod::Bootstrap,
        ResamplingMethod::BlockBootstrap,
        ResamplingMethod::Permutation,
        ResamplingMethod::Jackknife,
    ][usize::from(r.byte()) % 4];
    let algorithm = [
        PosteriorAlgorithm::Conjugate,
        PosteriorAlgorithm::Laplace,
        PosteriorAlgorithm::Hmc,
        PosteriorAlgorithm::AtomMixture,
        PosteriorAlgorithm::Enumeration,
        PosteriorAlgorithm::DiscreteMcmc,
        PosteriorAlgorithm::BayesianBootstrap,
    ][usize::from(r.byte()) % 7];
    let _ = (role.as_str(), unit.as_str(), method.as_str(), algorithm.as_str());
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    let mut r = Reader(rest);
    match selector % 23 {
        0 => {
            let _ = replay_reference_decomposition(r.rest(), &ctx);
        }
        1 => {
            let _ = replay_population_reference(r.rest(), &ctx);
        }
        2 => {
            let uncertainty = if r.byte() % 2 == 0 {
                JointPanelSearchUncertainty::PointMeans
            } else {
                JointPanelSearchUncertainty::AlignedLaw
            };
            let _ = JointPanelSearchUncertainty::clone(&uncertainty);
            let _ = replay_panel_certificate(r.rest(), &ctx);
        }
        3 => {}
        4 => {}
        5 => {
            let compiled = Study::compile_sampled_counterfactual_transport_interval(
                r.rest(),
                SampledCounterfactualTransportExpectedIdentity::default(),
                SampledCounterfactualTransportConsumeLimits::default(),
                &ctx,
            );
            if let Ok(compiled) = compiled {
                let _ = compiled.plan_view();
            }
        }
        6 => {
            let compiled = Study::compile_measured_sampled_observation_recovery(
                r.rest(),
                SampledRecoveryExpectation::default(),
                SampledRecoveryConsumeLimits::default(),
                &ctx,
            );
            if let Ok(compiled) = compiled {
                let _ = compiled.plan_view();
            }
        }
        7 => {
            if let Ok(spec) = serde_json::from_slice::<CovarianceSpec>(r.rest())
                && let Ok(compiled) = Study::compile_scenario_covariance(spec, &ctx)
            {
                let _ = compiled.plan_view();
            }
        }
        8 => {
            if let Ok(request) = serde_json::from_slice::<LatentSoftInterventionRequest>(r.rest()) {
                let _ = Study::prepare_latent_soft_intervention(request, &ctx);
            }
        }
        9 => {
            let limits = LearnedContinuousConsumeLimits { max_rows: 64, max_features: 8 };
            let _ = consume_learned_continuous_artifact(r.rest(), limits);
        }
        10 => {
            let body = r.rest();
            if let Ok(record) = serde_json::from_slice::<PropagationChainRecordWire>(body) {
                let _ = compile_propagation_chain(record, &ctx);
            }
            if let Ok(draft) = serde_json::from_slice::<PropagationChainDraftWire>(body) {
                let _ = compile_deferred_propagation_chain(draft, &ctx);
            }
            if let Ok((record, contract)) =
                serde_json::from_slice::<(PropagationChainRecordWire, String)>(body)
                && let Ok(contract) =
                    antecedent_design::decision_artifact::contract_from_json_within(&contract, &ctx)
            {
                if let Ok(plan) = compile_chain_decision(record.clone(), contract.clone(), &ctx) {
                    let _ = ChainDecisionPlan::execute(&plan, &ctx);
                }
                if let Ok(plan) = compile_chain_robust_decision(record, contract, &ctx) {
                    let _ = ChainRobustDecisionPlan::execute(&plan, &ctx);
                }
            }
            let _ = consume_propagation_chain(body, None, &ctx);
        }
        11 => {
            let body = r.rest();
            if let Ok(target) = serde_json::from_slice::<MultiLevelTargetWire>(body) {
                let levels = usize::from(r.byte() % 8);
                let folds = usize::from(r.byte() % 8);
                let rows = u64::from(r.byte());
                let _ = multi_level_interval_basis(target, levels, folds, rows);
            }
            invariants::checked(multi_level_normal_interval(r.real(), r.real()));
            let _ = multi_level_treatment_calibration();
        }
        12 => {
            let program = r.digest();
            let body = r.rest();
            let _ = consume_policy_subsampling(body, program, &ctx);
            let _ = consume_compiled_observational_policy(body, Some(program), &ctx);
            let _ = consume_compiled_observational_policy(body, None, &ctx);
            assert_eq!(
                serde_json::from_slice::<ObservationalPolicySpecWire>(body).is_ok(),
                serde_json::from_slice::<ObservationalPolicySpecWire>(body).is_ok()
            );
            assert_eq!(
                serde_json::from_slice::<ObservationalPolicyReportWire>(body).is_ok(),
                serde_json::from_slice::<ObservationalPolicyReportWire>(body).is_ok()
            );
        }
        13 => {}
        14 => sampling_union(&mut r, &ctx),
        15 => {
            let program = r.digest();
            let _ = consume_sequential_policy_reliability(r.rest(), Some(program), &ctx);
            let _ = consume_sequential_policy_reliability(r.rest(), None, &ctx);
        }
        16 => {
            let weights: Vec<f64> = (0..r.byte() % 4).map(|_| r.real()).collect();
            let _ = DeclaredStructure::candidates(Vec::new(), Some(weights));
        }
        17 => temporal_paths(&mut r, &ctx),
        18 => {}
        19 => {
            let program = r.digest();
            let body = r.rest();
            let _ = consume_trial_ipw_transport_decision(body, program, &ctx);
            assert_eq!(
                serde_json::from_slice::<TrialIpwRows>(body).is_ok(),
                serde_json::from_slice::<TrialIpwRows>(body).is_ok()
            );
        }
        _ => statistical_names(&mut r),
    }
});
