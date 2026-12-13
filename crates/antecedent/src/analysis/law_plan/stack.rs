//! Predictive stacking over the law graph's published candidate laws.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, Overlap, SourceId, SourceStatus,
};
use antecedent_contract::mechanism_revision::{
    EvidenceMembership, EvidenceRole, check_stacking_memberships,
};
use antecedent_core::{ExecutionContext, SemanticDigest, digest_from_hex, reason_details};
use antecedent_io_core::evidence_ledger_artifact::EvidenceLedgerArtifact;
use antecedent_stats::result_law::{
    Basis, DeclaredLaw, GaussianLaw, LawDeclaration, LawParts, MixtureBasis, MixtureLaw,
    ObligationRef, OperationOrigin, ResultLaw, TableOperation,
};
use antecedent_stats::stacking::{StackingError, StackingInput, StackingOptions, stacking_weights};
use serde::{Deserialize, Serialize};

use super::{NowcastRefusal, admit_operation, details, invalid, refusal};
use crate::analysis::supplied_identity::{Declaration, Wire};

/// A validation row identified in the retained ledger.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackValidationRow {
    /// The ledger's observation identity, in hex.
    pub observation: String,
    /// Realized outcomes in the candidate laws' column order.
    pub values: Vec<f64>,
}

/// How the component fits depend on each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackFitDependence {
    /// The ledger must establish disjoint fit evidence between candidates.
    Independent,
    /// The candidates may share fit evidence. Validation must still be held out.
    SharedFitAllowed,
}

/// How a stack obtains its mixture weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "weights", rename_all = "snake_case", deny_unknown_fields)]
pub enum StackDeclaration {
    /// Estimate weights from real validation rows using the log score.
    Fit {
        /// Population coordinate of the validation rows, in hex.
        validation_population: String,
        /// Registered validation source, in hex.
        validation_source: String,
        /// The checked ledger artifact carrying the fit and validation sources.
        ledger: Vec<u8>,
        /// The validation outcomes and their observation identities.
        rows: Vec<StackValidationRow>,
        /// Declared dependence of the component fits.
        dependence: StackFitDependence,
    },
    /// Use the weights of an existing graph stack in another population.
    Transfer {
        /// Named assumption that the first input's weights apply to the following candidates,
        /// in the same order, in their target population.
        assumption: String,
    },
}

impl StackDeclaration {
    pub(super) fn candidates<'a, T>(&self, parents: &'a [T]) -> &'a [T] {
        match self {
            Self::Fit { .. } => parents,
            Self::Transfer { .. } => parents.get(1..).unwrap_or_default(),
        }
    }

    pub(super) fn execute(
        &self,
        inputs: &[&DeclaredLaw],
        ctx: &ExecutionContext,
    ) -> Result<DeclaredLaw, NowcastRefusal> {
        let candidates = self.candidates(inputs);
        let base = candidates.first().ok_or_else(|| invalid("no stack candidates"))?;
        for law in candidates {
            admit_operation(TableOperation::Stack, law)?;
            check_coordinates(base, law, false)?;
        }
        let components = candidates
            .iter()
            .map(|candidate| match candidate.law() {
                ResultLaw::Gaussian(law) => Ok(law),
                _ => Err(refusal(
                    antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                    details::OPERATION_UNDECLARED,
                    "this stacking route needs Gaussian predictive laws",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (weights, validation, obligation) = match self {
            Self::Fit { validation_population, validation_source, ledger, rows, dependence } => {
                let population = digest_from_hex(validation_population)
                    .map(SemanticDigest::from_bytes)
                    .ok_or_else(|| invalid("validation population must be a coordinate digest"))?;
                require_population(base, population)?;
                let source = SourceId::from_hex(validation_source)
                    .ok_or_else(|| invalid("validation source must be a ledger source ID"))?;
                let ledger =
                    EvidenceLedgerArtifact::from_bytes_in(ledger, None, ctx).map_err(|error| {
                        match error.refusal() {
                            Some((code, detail, message)) => refusal(code, detail, message),
                            None => invalid(error.to_string()),
                        }
                    })?;
                check_evidence(ledger.ledger(), source, candidates, rows, *dependence)?;
                (fit_weights(&components, rows, ctx)?, Some(source.digest()), None)
            }
            Self::Transfer { assumption } => {
                let source = inputs[0];
                check_coordinates(base, source, true)?;
                let ResultLaw::Mixture(fit) = source.law() else {
                    return Err(invalid("transfer needs a fitted stack as the first input"));
                };
                if fit.basis() != MixtureBasis::PredictiveStacking
                    || fit.weights().len() != components.len()
                {
                    return Err(invalid(
                        "the source stack must have one weight per target candidate",
                    ));
                }
                if assumption.trim().is_empty() {
                    return Err(population_refusal(
                        "declare the transportability of the fitted weights",
                    ));
                }
                let digest = Declaration::new("antecedent.law_plan.stack.weight_transfer.v1")
                    .field("source", &source.identity())
                    .field("target", &base.identity())
                    .field("assumption", assumption.as_str())
                    .finish();
                (
                    fit.weights().to_vec(),
                    None,
                    Some(ObligationRef::new(
                        SemanticDigest::from_bytes(digest),
                        "weights_across_populations",
                    )),
                )
            }
        };
        let mixture = MixtureLaw::new(
            weights,
            components.into_iter().cloned().collect(),
            MixtureBasis::PredictiveStacking,
        )
        .map_err(|error| invalid(error.to_string()))?;
        let lineage = SemanticDigest::from_bytes(
            Declaration::new("antecedent.law_plan.stack.v1").field("weights", &Wire(self)).finish(),
        );
        let mut others = candidates[1..].to_vec();
        if matches!(self, Self::Transfer { .. }) {
            others.push(inputs[0]);
        }
        let identities = others.iter().map(|law| law.identity()).collect::<Vec<_>>();
        let parents = others
            .iter()
            .zip(&identities)
            .map(|(law, identity)| (law.declaration(), identity))
            .collect::<Vec<_>>();
        let mut declaration = LawDeclaration::derived(
            (base.declaration(), &base.identity()),
            &parents,
            &lineage,
            obligation.as_slice(),
        );
        if candidates[1..]
            .iter()
            .any(|candidate| candidate.declaration().transport() != base.declaration().transport())
        {
            let mut merged = LawDeclaration::new(LawParts {
                declaration: *declaration.declaration(),
                coordinates: declaration.coordinates().clone(),
                provider: *declaration.provider(),
                source: *declaration.source(),
                reading: *declaration.reading(),
                subject: declaration.subject(),
                basis: declaration.basis(),
                evidence: declaration.evidence().clone(),
            })
            .map_err(|error| invalid(error.to_string()))?;
            for obligation in declaration.obligations() {
                merged = merged.with_obligation(obligation.clone());
            }
            declaration = merged;
        }
        if let Some(validation) = validation {
            declaration = declaration.with_evidence(validation);
        }
        DeclaredLaw::new(ResultLaw::Mixture(mixture), declaration, OperationOrigin::Form)
            .map_err(|error| invalid(error.to_string()))
    }
}

fn require_population(law: &DeclaredLaw, population: SemanticDigest) -> Result<(), NowcastRefusal> {
    if law
        .declaration()
        .coordinates()
        .columns()
        .iter()
        .any(|column| column.quantity().population != population)
    {
        return Err(population_refusal(
            "fit the weights on validation rows in the candidate population",
        ));
    }
    Ok(())
}

fn population_refusal(message: &'static str) -> NowcastRefusal {
    refusal(
        antecedent_core::reason_code!("quantity_semantics_mismatch"),
        reason_details::law_plan::WEIGHTS_ACROSS_POPULATIONS,
        message,
    )
}

fn check_coordinates(
    base: &DeclaredLaw,
    candidate: &DeclaredLaw,
    allow_population_change: bool,
) -> Result<(), NowcastRefusal> {
    let a = base.declaration();
    let b = candidate.declaration();
    let dimension = base.law().dimension();
    let same_columns = dimension == candidate.law().dimension()
        && (0..dimension).all(|index| {
            let (Some(a), Some(b)) = (a.coordinates().column(index), b.coordinates().column(index))
            else {
                return false;
            };
            let mut quantity = *a.quantity();
            if allow_population_change {
                quantity.population = b.quantity().population;
            }
            quantity == *b.quantity()
                && a.variable() == b.variable()
                && a.role() == b.role()
                && a.conditioning() == b.conditioning()
                && a.transform() == b.transform()
        });
    if !same_columns
        || a.reading() != b.reading()
        || a.subject() != b.subject()
        || a.basis() != Basis::Predictive
        || b.basis() != Basis::Predictive
    {
        return Err(refusal(
            antecedent_core::reason_code!("quantity_semantics_mismatch"),
            reason_details::law_plan::COORDINATES_OR_READING,
            "stack candidates must share quantity coordinates and predictive reading",
        ));
    }
    Ok(())
}

fn check_evidence(
    ledger: &EvidenceLedger,
    validation: SourceId,
    candidates: &[&DeclaredLaw],
    rows: &[StackValidationRow],
    dependence: StackFitDependence,
) -> Result<(), NowcastRefusal> {
    let fits = candidates
        .iter()
        .map(|candidate| {
            let evidence = candidate.declaration().evidence();
            if !evidence.is_declared() {
                return Err(missing_evidence("each candidate must declare its fit evidence"));
            }
            Ok(evidence.identities().iter().copied().map(SourceId::from_digest).collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut memberships = vec![EvidenceMembership::new(EvidenceRole::Validation, [validation])];
    let all: BTreeSet<_> = fits.iter().flatten().copied().collect();
    if !all.is_empty() {
        memberships.push(EvidenceMembership::new(EvidenceRole::Fit, all.iter().copied()));
    }
    let report = check_stacking_memberships(ledger, &memberships).map_err(|refusals| {
        NowcastRefusal { refusals: refusals.into_iter().map(Into::into).collect() }
    })?;
    if !report.retired_sources().is_empty() {
        return Err(missing_evidence("the candidate and validation sources must be active"));
    }
    let source = ledger
        .source(validation)
        .ok_or_else(|| missing_evidence("the ledger must identify the validation source"))?;
    let validation_sources = match &source.declaration.lineage {
        Lineage::RollingErrors { origins, .. } => {
            origins.iter().map(|origin| origin.test).collect()
        }
        _ => vec![validation],
    };
    let mut observation_ids = BTreeSet::new();
    for &source in &validation_sources {
        let observations = ledger
            .source(source)
            .filter(|source| source.status == SourceStatus::Active)
            .and_then(|source| source.effective.known())
            .ok_or_else(|| {
                missing_evidence("the ledger must identify the active validation observations")
            })?;
        observation_ids.extend(observations.iter().copied());
    }
    let row_count = rows.len();
    let rows = rows
        .iter()
        .map(|row| ObservationId::from_hex(&row.observation))
        .collect::<Option<BTreeSet<_>>>()
        .ok_or_else(|| invalid("validation rows require observation IDs in hex"))?;
    if row_count != rows.len() || rows != observation_ids {
        return Err(missing_evidence(
            "validation outcomes must cover exactly the ledger's validation observations",
        ));
    }
    // A fixed candidate is scored at every validation row, so any of its training
    // observations must also be disjoint from the other origins' test observations.
    for fit in all {
        for &source in &validation_sources {
            match ledger.overlap(fit, source) {
                Ok(Overlap::Independent) => {}
                Ok(Overlap::SharedObservations { .. }) => {
                    return Err(refusal(
                        antecedent_core::reason_code!("evidence_double_counted"),
                        reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAPS_FIT,
                        "validation rows overlap a retained candidate fit",
                    ));
                }
                _ => {
                    return Err(missing_evidence(
                        "validation overlap with a candidate fit cannot be resolved",
                    ));
                }
            }
        }
    }
    if dependence == StackFitDependence::Independent {
        for (index, first) in fits.iter().enumerate() {
            for second in &fits[index + 1..] {
                for (&left, &right) in
                    first.iter().flat_map(|left| second.iter().map(move |right| (left, right)))
                {
                    if !matches!(ledger.overlap(left, right), Ok(Overlap::Independent)) {
                        return Err(missing_evidence(
                            "the ledger does not establish independent candidate fits",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn missing_evidence(message: &'static str) -> NowcastRefusal {
    refusal(
        antecedent_core::reason_code!("evidence_overlap_unknown"),
        reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN,
        message,
    )
}

fn fit_weights(
    laws: &[&GaussianLaw],
    rows: &[StackValidationRow],
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, NowcastRefusal> {
    let cells = (rows.len() as u64).saturating_mul(laws.len() as u64);
    let work = cells.saturating_mul((laws[0].dimension() as u64).saturating_pow(2));
    if work > ctx.composition_work_limit() {
        return Err(refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            "scoring the stack exceeds the composition work limit",
        ));
    }
    let _lease = ctx.acquire_admission_product(0, cells, 8).map_err(|error| {
        refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            error.to_string(),
        )
    })?;
    let mut scores = Vec::new();
    for row in rows {
        if ctx.cancellation.is_cancelled() {
            return Err(refusal(
                antecedent_core::reason_code!("cancelled_no_claim"),
                details::CANCELLED,
                "stack scoring cancelled",
            ));
        }
        if row.values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("validation outcomes must be finite"));
        }
        for law in laws {
            scores.push(
                law.joint_log_density(&row.values).map_err(|error| invalid(error.to_string()))?,
            );
        }
    }
    let input = StackingInput::new(scores, rows.len(), laws.len()).map_err(stacking_error)?;
    let result =
        stacking_weights(&input, &StackingOptions::default(), ctx).map_err(stacking_error)?;
    if !result.converged() {
        return Err(invalid("the log-score weight fit did not converge"));
    }
    Ok(result.weights().to_vec())
}

fn stacking_error(error: StackingError) -> NowcastRefusal {
    match error {
        StackingError::Cancelled => refusal(
            antecedent_core::reason_code!("cancelled_no_claim"),
            details::CANCELLED,
            error.to_string(),
        ),
        StackingError::Search { .. } => refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            error.to_string(),
        ),
        _ => invalid(error.to_string()),
    }
}
