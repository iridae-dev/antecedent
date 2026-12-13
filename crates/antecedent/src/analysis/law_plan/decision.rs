//! Terminal contract decisions over declared graph laws.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_design::decision_artifact::{DecisionContractArtifact, decision_result_fingerprint};
use antecedent_design::decision_eval::DecisionResult;
use antecedent_design::law_carriage::DrawPlan;
use antecedent_design::law_demand::{
    NamedLaw, bind_quantities, decide_over_laws, declare_ignorability,
};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_stats::result_law::DeclaredLaw;
use serde::{Deserialize, Serialize};

use super::{LawPlanNodeResult, NowcastRefusal, invalid};

/// Declared names for one input law, in column order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionLawBinding {
    /// Names on the coordinates in the decision contract.
    pub quantities: Vec<ScientificQuantityWire>,
    /// For an observational input, explicitly declare ignorability and positivity
    /// and name the intervention regime for each column.
    pub assumed_intervention_regimes: Option<Vec<String>>,
}

/// Retained decision contract and the declaration of its input laws.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LawDecisionDeclaration {
    /// The contract artifact bytes, as written by the decision contract writer.
    pub contract: Vec<u8>,
    /// The retained semantic identity of the decision contract.
    pub contract_identity: String,
    /// Bindings in the same order as the input node IDs.
    pub laws: Vec<DecisionLawBinding>,
    /// Number of draws from an exact law.
    pub draws: usize,
    /// Draw stream seed.
    pub seed: u64,
}

pub(super) struct CompiledDecision {
    contract: DecisionContractArtifact,
    laws: Vec<DecisionLawBinding>,
    draws: DrawPlan,
}

impl LawDecisionDeclaration {
    pub(super) fn compile(
        &self,
        inputs: &[&[String]],
        ctx: &ExecutionContext,
    ) -> Result<CompiledDecision, NowcastRefusal> {
        if inputs.is_empty() || inputs.len() != self.laws.len() {
            return Err(invalid("declare the quantities of every input law"));
        }
        for (columns, binding) in inputs.iter().zip(&self.laws) {
            if columns.len() != binding.quantities.len()
                || columns
                    .iter()
                    .zip(&binding.quantities)
                    .any(|(name, quantity)| name != &quantity.variable_id)
            {
                return Err(invalid("decision bindings must name each input column in order"));
            }
            if binding
                .assumed_intervention_regimes
                .as_ref()
                .is_some_and(|regimes| regimes.len() != columns.len())
            {
                return Err(invalid("name an assumed intervention regime for each column"));
            }
        }
        let contract = DecisionContractArtifact::from_bytes_within(
            &self.contract,
            &self.contract_identity,
            ctx,
        )
        .map_err(|error| invalid(error.to_string()))?;
        Ok(CompiledDecision {
            contract,
            laws: self.laws.clone(),
            draws: DrawPlan { draws: self.draws, seed: self.seed },
        })
    }
}

impl CompiledDecision {
    pub(super) fn execute(
        &self,
        parents: &[usize],
        results: &[LawPlanNodeResult],
        ctx: &ExecutionContext,
    ) -> Result<(DecisionResult, SemanticDigest, String), NowcastRefusal> {
        let mut sources = CanonicalWriter::new("antecedent.law_plan.decision.sources.v1");
        sources.word(parents.len() as u64);
        let inputs = parents
            .iter()
            .zip(&self.laws)
            .map(|(&parent, binding)| {
                let law: &DeclaredLaw = results[parent].law();
                sources.bytes(law.identity().as_bytes());
                let names = binding
                    .quantities
                    .iter()
                    .cloned()
                    .map(TryInto::try_into)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| invalid(format!("{error:?}")))?;
                let named = NamedLaw { law: law.clone(), names };
                let named = bind_quantities(&named)
                    .map_err(|error| NowcastRefusal { refusals: vec![error.to_refusal()] })?;
                match &binding.assumed_intervention_regimes {
                    Some(regimes) => {
                        let regimes = regimes.iter().map(String::as_str).collect::<Vec<_>>();
                        declare_ignorability(&named, &regimes)
                            .map_err(|error| NowcastRefusal { refusals: vec![error.to_refusal()] })
                    }
                    None => Ok(named),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let source_identity = SemanticDigest::from_bytes(sources.finish());
        let result = decide_over_laws(self.contract.contract(), inputs, self.draws, ctx)
            .map_err(|error| NowcastRefusal { refusals: vec![error.to_refusal()] })?;
        let content = decision_result_fingerprint(&result, &source_identity.to_hex())
            .map_err(|error| invalid(error.to_string()))?;
        Ok((result, source_identity, content))
    }
}
