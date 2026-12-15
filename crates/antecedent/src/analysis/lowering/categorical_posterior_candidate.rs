//! Six-layer lowering of the bounded categorical posterior candidate.
//!
//! The program states the claim it would publish, a posterior, but carries no scientific
//! support: whether an execution is calibrated is decided at run time by coverage records.
use std::sync::Arc;

use antecedent_contract::DataClassification;
use antecedent_core::categorical_candidate_contract::{PRIOR_NAME, admission_bytes};
use antecedent_core::{ByteEstimates, PhysicalEffect, PhysicalOperator, Prior};

use crate::error::CausalError;
use crate::planner::lowered::{
    CategoricalPosteriorLoweredParts, ClaimDemand, Composition, DesignShape,
    EvidenceDecisionProgram, EvidenceRole, EvidenceSourceRef, FunctionalKind, IdentificationLayer,
    LoweredProgram, PhysicalLayer, ProblemTarget, ProgramIdentityScope, ScientificProblem,
    UncertaintyReading,
};
use crate::planner::statistical::{
    ModelRole, ModelSlot, PosteriorAlgorithm, PosteriorPlan, Realization, StatisticalProgram,
};

const CELL: &str = "compiled_categorical_posterior_conjugate_candidate";

fn operator(effect: PhysicalEffect, bytes: Option<u64>) -> Result<PhysicalOperator, CausalError> {
    let mut op = PhysicalOperator::declare(effect);
    if let Some(point) = effect.required_cancellation_point() {
        op = op.cancellation_point(point);
    }
    if let Some(bytes) = bytes {
        op = op.estimates(ByteEstimates::absent().with_output(bytes));
    }
    op.build().map_err(|error| CausalError::Compile { message: error.to_string() })
}

/// Lower a candidate of `rows` rows and `levels` declared levels. The design has an intercept
/// and one dummy column per non-reference level, so its width equals the level count.
pub(crate) fn lower(
    source: [u8; 32],
    query: [u8; 32],
    rows: usize,
    levels: usize,
) -> Result<LoweredProgram, CausalError> {
    let quote = |count: usize| u64::try_from(count).unwrap_or(u64::MAX);
    let design = DesignShape::quoted(quote(rows), quote(levels), false);
    let scientific = ScientificProblem {
        runtime_query: None,
        identity_scope: ProgramIdentityScope::Semantic,
        target: ProblemTarget::QueryFunctional {
            kind: FunctionalKind::Association,
            outcome: None,
            query,
        },
        plan_id: Arc::from(CELL),
        data: DataClassification::Tabular,
        graph_class: "not_applicable",
        query_variables: Arc::from([]),
        source_digest: Some(source),
        support_coordinate: None,
        supported: false,
        support_status: None,
    };
    // An observed-law coefficient is not a causal identification result.
    let identification = IdentificationLayer::NotClaimed { refusal: None };
    let statistical = StatisticalProgram {
        identifier: None,
        estimator: None,
        realization: Realization::CategoricalPosteriorCandidateV1,
        models: Arc::from([ModelSlot {
            role: ModelRole::Outcome,
            family: Arc::from("native.categorical_normal_inverse_gamma"),
            inputs: Arc::from([]),
            output: None,
        }]),
        folds: None,
        resampling: None,
        posterior: Some(PosteriorPlan {
            algorithm: PosteriorAlgorithm::Conjugate,
            draws: 0,
            prior: Prior::new(PRIOR_NAME)
                .map_err(|error| CausalError::Compile { message: error.to_string() })?,
        }),
        design,
        operators: Arc::from(Vec::new()),
    };
    let evidence = EvidenceDecisionProgram {
        sources: Arc::from([EvidenceSourceRef {
            role: EvidenceRole::Observations,
            digest: Some(source),
        }]),
        composition: Composition::Single,
        decision: None,
        planning: None,
        chain: None,
    };
    let physical = PhysicalLayer {
        operators: Arc::from([
            operator(PhysicalEffect::Read, None)?,
            operator(PhysicalEffect::Fit, Some(admission_bytes(rows, levels)))?,
            operator(PhysicalEffect::Condition, None)?,
        ]),
        design,
    };
    let claim = ClaimDemand { uncertainty: UncertaintyReading::Posterior, kind: None };
    Ok(CategoricalPosteriorLoweredParts {
        scientific,
        identification,
        statistical,
        evidence,
        physical,
        claim,
    }
    .finish())
}

// What each capability route this family lowers states. A capability unit's claim is composed
// from the statements of the routes that run under it.

crate::support::statement! {
    operation: crate::planner::PlanRoute::CategoricalPosteriorCandidate,
    states: "Can a fixed, declared independent-subject categorical posterior candidate retain and \
        replay its compiler-owned source and report its interval with a calibration status? \
        Estimand: Treated-minus-control conditional regression coefficient under the fixed \
        conjugate model, as an equal-tailed credible interval; no causal contrast is claimed. \
        Graph: No causal graph or identification is claimed. Scope: Forty rows, one per distinct \
        subject, under a declared independent-subject and homoskedastic normal model. A declared \
        balanced normal-inverse-gamma posterior is compiled and replayed from its original \
        source, retaining its sampling premise and exact program identity; its credible interval \
        of each level against the reference is the Student-t quantile interval of the conjugate \
        posterior, reported with the calibration status of the matching prior-predictive coverage \
        record. The categorical prior-predictive calibration candidate measures the same model \
        and prior after recompiling and replaying this retained program. Its coverage is \
        prior-predictive, not pointwise or uniform; it annotates the interval and never withholds \
        it.",
}

#[cfg(test)]
mod site_tests {
    use super::lower;
    use crate::identity_laws::injective;
    use crate::planner::lowered::ProblemTarget;

    #[test]
    fn site_categorical_posterior_candidate_program_binds_the_source_and_the_query() {
        let identity = |source: u8, query: u8| {
            *lower([source; 32], [query; 32], 8, 2)
                .expect("a lowered candidate")
                .identity()
                .as_bytes()
        };
        let cases = [(1_u8, 1_u8), (1, 1), (2, 1), (1, 2)];
        injective(&cases, |key| *key, |key| Some(identity(key.0, key.1)));
        let program = lower([1; 32], [2; 32], 8, 2).expect("a lowered candidate");
        assert!(matches!(
            program.scientific().target(),
            ProblemTarget::QueryFunctional { query, .. } if *query == [2; 32]
        ));
        assert_eq!(program.scientific().source_digest(), Some([1; 32]));
    }
}
