//! Predictive stacking over the law graph's published candidate laws.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, Overlap, SourceId, SourceStatus,
};
use antecedent_contract::mechanism_revision::{
    EvidenceMembership, EvidenceRole, check_stacking_memberships,
};
use antecedent_core::{ExecutionContext, SemanticDigest, digest_from_hex, reason_details};
use antecedent_io_core::evidence_ledger_artifact::EvidenceLedgerArtifact;
use antecedent_stats::result_law::{
    Basis, DeclaredLaw, LawDeclaration, MixtureBasis, MixtureLaw, ObligationRef, Operation,
    OperationOrigin, ResultLaw, TableOperation,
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
    /// Transfer to direct transports of the fitted candidates, matched by graph parent.
    Transfer {
        /// Assumption that the fitted weights apply in the target population.
        assumption: String,
    },
    /// Transfer to separately fitted candidates with an explicit one-to-one correspondence.
    MappedTransfer {
        /// Assumption that the fitted weights apply in the target population.
        assumption: String,
        /// Pairs of source and target candidate node IDs.
        pairs: Vec<(String, String)>,
    },
}

impl StackDeclaration {
    pub(super) fn candidates<'a, T>(&self, parents: &'a [T]) -> &'a [T] {
        match self {
            Self::Fit { .. } => parents,
            _ => parents.get(1..).unwrap_or_default(),
        }
    }

    // Resolve against node IDs once at compile time. Never infer correspondence
    // from equal dimensions, candidate position or similar fitted parameters.
    pub(super) fn source_order(
        &self,
        sources: &[&str],
        targets: &[(&str, Option<&str>)],
    ) -> Result<Vec<usize>, NowcastRefusal> {
        let mismatch = || {
            population_refusal(
                "weight transfer requires a bijection between source and target candidate nodes",
            )
        };
        let mut positions =
            sources.iter().enumerate().map(|(index, &id)| (id, index)).collect::<BTreeMap<_, _>>();
        if positions.len() != sources.len() || sources.len() != targets.len() {
            return Err(mismatch());
        }
        let mut declared = BTreeMap::new();
        if let Self::MappedTransfer { pairs, .. } = self {
            if pairs.len() != targets.len() {
                return Err(mismatch());
            }
            for (source, target) in pairs {
                if declared.insert(target.as_str(), source.as_str()).is_some() {
                    return Err(mismatch());
                }
            }
        }
        targets
            .iter()
            .map(|&(target, parent)| {
                let source = if matches!(self, Self::MappedTransfer { .. }) {
                    let named = declared.remove(target).ok_or_else(mismatch)?;
                    if parent.is_some_and(|id| id != named) {
                        return Err(mismatch());
                    }
                    named
                } else {
                    parent.ok_or_else(mismatch)?
                };
                positions.remove(source).ok_or_else(mismatch)
            })
            .collect()
    }

    #[allow(
        clippy::too_many_lines,
        reason = "binds the stacking inputs, weights and authority before constructing the mixture"
    )]
    pub(super) fn execute(
        &self,
        inputs: &[&DeclaredLaw],
        transfer: Option<(&[f64], &[usize])>,
        sampling: Option<(usize, u64)>,
        ctx: &ExecutionContext,
    ) -> Result<(DeclaredLaw, Vec<f64>), NowcastRefusal> {
        let candidates = self.candidates(inputs);
        let base = candidates.first().ok_or_else(|| invalid("no stack candidates"))?;
        for law in candidates {
            admit_operation(TableOperation::Stack, law)?;
            check_coordinates(base, law, false)?;
        }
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
                (fit_weights(candidates, rows, ctx)?, Some(source.digest()), None)
            }
            Self::Transfer { assumption } | Self::MappedTransfer { assumption, .. } => {
                let source = inputs[0];
                check_coordinates(base, source, true)?;
                let (fit, order) =
                    transfer.ok_or_else(|| invalid("missing fitted stack weights"))?;
                if order.len() != candidates.len() || fit.len() != order.len() {
                    return Err(invalid("weight transfer needs one source per target"));
                }
                let population = base.declaration().coordinates().first().quantity().population;
                require_population(base, population)?;
                if source.declaration().coordinates().first().quantity().population == population {
                    return Err(population_refusal(
                        "weight transfer requires a different target population",
                    ));
                }
                let carried = order
                    .iter()
                    .map(|&index| {
                        fit.get(index).copied().ok_or_else(|| invalid("unknown source weight"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if assumption.trim().is_empty() {
                    return Err(population_refusal(
                        "declare the transportability of the fitted weights",
                    ));
                }
                let targets = candidates
                    .iter()
                    .map(|law| law.identity().as_bytes().to_owned())
                    .collect::<Vec<_>>();
                let digest = Declaration::new("antecedent.law_plan.stack.weight_transfer.v2")
                    .field("source", &source.identity())
                    .field("targets", &Wire(&targets))
                    .field("order", &Wire(&order))
                    .field("assumption", assumption.as_str())
                    .finish();
                (
                    carried,
                    None,
                    Some(ObligationRef::new(
                        SemanticDigest::from_bytes(digest),
                        "weights_across_populations",
                    )),
                )
            }
        };
        let mut lineage = Declaration::new("antecedent.law_plan.stack.v1");
        lineage.field("weights", &Wire(self));
        let stacked = if let Some((draws, seed)) = sampling {
            // The graph seals the sampling settings. Law identity is draw-independent.
            sampled_stack(candidates, &weights, draws, seed, ctx)?
        } else {
            stacked_law(candidates, &weights)?
        };
        let lineage = SemanticDigest::from_bytes(lineage.finish());
        let mut others = candidates[1..].to_vec();
        if !matches!(self, Self::Fit { .. }) {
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
        // Components carried by different diagrams do not leave one of those diagrams on the stack.
        if candidates[1..]
            .iter()
            .any(|candidate| candidate.declaration().transport() != base.declaration().transport())
        {
            declaration = declaration.without_transport();
        }
        if let Some(validation) = validation {
            declaration = declaration.with_evidence(validation);
        }
        DeclaredLaw::new(stacked, declaration, OperationOrigin::Form)
            .map(|law| (law, weights))
            .map_err(|error| invalid(error.to_string()))
    }
}

fn stacked_law(candidates: &[&DeclaredLaw], weights: &[f64]) -> Result<ResultLaw, NowcastRefusal> {
    let gaussians = candidates
        .iter()
        .map(|candidate| match candidate.law() {
            ResultLaw::Gaussian(law) => Some(law.clone()),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();
    if let Some(components) = gaussians {
        return MixtureLaw::new(weights.to_vec(), components, MixtureBasis::PredictiveStacking)
            .map(ResultLaw::Mixture)
            .map_err(|error| invalid(error.to_string()));
    }
    let tables = candidates
        .iter()
        .map(|candidate| match candidate.law() {
            ResultLaw::Table(law) => Some(law),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();
    if let Some(tables) = tables {
        let mut atoms = Vec::new();
        for (weight, table) in weights.iter().zip(tables) {
            for (point, probability) in table.support().iter().zip(table.probabilities()) {
                atoms.push((*point, weight * probability));
            }
        }
        atoms.sort_by(|left, right| left.0.total_cmp(&right.0));
        let mut support = Vec::new();
        let mut probabilities = Vec::new();
        for (point, probability) in atoms {
            if support.last().is_some_and(|last: &f64| last.total_cmp(&point).is_eq()) {
                if let Some(mass) = probabilities.last_mut() {
                    *mass += probability;
                }
            } else {
                support.push(point);
                probabilities.push(probability);
            }
        }
        return antecedent_stats::result_law::TableLaw::new(support, probabilities)
            .map(ResultLaw::Table)
            .map_err(|error| invalid(error.to_string()));
    }
    Err(invalid("mixed families require a SampledStack with a draw count and seed"))
}

fn sampled_stack(
    candidates: &[&DeclaredLaw],
    weights: &[f64],
    draws: usize,
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<ResultLaw, NowcastRefusal> {
    let dimension = candidates[0].law().dimension();
    let mut rng = antecedent_core::CausalRng::from_seed(seed);
    if candidates
        .iter()
        .zip(weights)
        .any(|(law, weight)| *weight > 0.0 && !law.declares(Operation::Sample))
    {
        return Err(refusal(
            antecedent_core::reason_code!("uncertainty_representation_insufficient"),
            details::OPERATION_UNDECLARED,
            "a sampled stack requires every positive-weight component to declare sampling",
        ));
    }
    let limit = || {
        refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            "sampled stack exceeds the execution budget",
        )
    };
    let cells = draws.checked_mul(dimension).ok_or_else(limit)?;
    let work = (draws as u64)
        .saturating_mul((dimension as u64).saturating_pow(2).saturating_add(weights.len() as u64));
    if work > ctx.composition_work_limit() {
        return Err(limit());
    }
    let slots = cells
        .checked_add(draws)
        .and_then(|n| n.checked_add(weights.len().checked_mul(2)?))
        .ok_or_else(limit)?;
    let _lease = ctx.acquire_admission_product(0, slots as u64, 8).map_err(|_| limit())?;
    let mut values = vec![0.0; cells];
    // Bucket row indices by component, then sample each component once.
    // Scatter into the original order to keep rows exchangeable.
    let mut buckets = vec![(draws, 0_usize); weights.len()];
    let mut next = vec![draws; draws];
    let fallback = weights
        .iter()
        .rposition(|weight| *weight > 0.0)
        .ok_or_else(|| invalid("stack has no positive weight"))?;
    for (row, link) in next.iter_mut().enumerate() {
        if ctx.cancellation.is_cancelled() {
            return Err(refusal(
                antecedent_core::reason_code!("cancelled_no_claim"),
                details::CANCELLED,
                "stack sampling cancelled",
            ));
        }
        let pick = rng.next_f64();
        let mut threshold = 0.0;
        let chosen = weights
            .iter()
            .position(|weight| {
                threshold += weight;
                pick < threshold
            })
            .unwrap_or(fallback);
        let (head, count) = &mut buckets[chosen];
        *link = *head;
        *head = row;
        *count += 1;
    }
    for (candidate, (mut row, count)) in candidates.iter().zip(buckets) {
        if count == 0 {
            continue;
        }
        let batch = candidate.law().sample(count, &mut rng, ctx).map_err(|error| {
            refusal(
                antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                details::OPERATION_UNDECLARED,
                error.to_string(),
            )
        })?;
        if batch.values().len() != count * dimension {
            return Err(invalid("stacked draws do not match the candidate dimension"));
        }
        for draw in batch.values().chunks_exact(dimension) {
            let start = row * dimension;
            values[start..start + dimension].copy_from_slice(draw);
            row = next[row];
        }
    }
    antecedent_stats::result_law::DrawsLaw::new(
        values,
        dimension,
        None,
        antecedent_stats::result_law::AlignmentKey::Unaligned,
    )
    .map(ResultLaw::Draws)
    .map_err(|error| invalid(error.to_string()))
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

// Use Lebesgue measure plus counting measure on the union of positive-mass
// atoms. At an atom a continuous candidate has zero mass, regardless of its
// density or the units used to express the observation.
fn score_row(
    laws: &[&DeclaredLaw],
    values: &[f64],
    scores: &mut Vec<f64>,
) -> Result<(), NowcastRefusal> {
    let start = scores.len();
    let mut at_atom = false;
    for law in laws {
        let score = match (law.law(), values) {
            (ResultLaw::Table(table), &[value]) if law.declares(Operation::Pmf) => {
                let mass = table.pmf(value).map_err(|error| invalid(error.to_string()))?;
                at_atom |= mass > 0.0;
                mass.ln()
            }
            (ResultLaw::Gaussian(gaussian), _) if law.declares(Operation::Density) => {
                let log_density = gaussian
                    .joint_log_density(values)
                    .map_err(|error| invalid(error.to_string()))?;
                if !log_density.is_finite() {
                    return Err(invalid("non-finite Gaussian validation log density"));
                }
                log_density
            }
            _ => {
                return Err(refusal(
                    antecedent_core::reason_code!("uncertainty_representation_insufficient"),
                    details::OPERATION_UNDECLARED,
                    "stack scoring requires a declared Gaussian density or finite table mass",
                ));
            }
        };
        scores.push(score);
    }
    if at_atom {
        for (law, score) in laws.iter().zip(&mut scores[start..]) {
            if matches!(law.law(), ResultLaw::Gaussian(_)) {
                *score = f64::NEG_INFINITY;
            }
        }
    }
    Ok(())
}

fn fit_weights(
    laws: &[&DeclaredLaw],
    rows: &[StackValidationRow],
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, NowcastRefusal> {
    let cells = (rows.len() as u64).saturating_mul(laws.len() as u64);
    let dimension = laws[0].law().dimension() as u64;
    let work = cells.saturating_mul(dimension.saturating_pow(2));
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
    let mut scores = Vec::with_capacity(usize::try_from(cells).map_err(|_| {
        refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            "stack scoring capacity exceeds platform limits",
        )
    })?);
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
        score_row(laws, &row.values, &mut scores)?;
    }
    let input = StackingInput::from_log_measures(scores, rows.len(), laws.len())
        .map_err(|error| stacking_error(&error))?;
    let result = stacking_weights(&input, &StackingOptions::default(), ctx)
        .map_err(|error| stacking_error(&error))?;
    if !result.converged() {
        return Err(invalid("the log-score weight fit did not converge"));
    }
    Ok(result.weights().to_vec())
}

fn stacking_error(error: &StackingError) -> NowcastRefusal {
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

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_contract::evidence_ledger::{SourceDeclaration, SourceKind};
    use antecedent_core::{CanonicalWriter, ExecutionContext};
    use antecedent_stats::result_law::{
        ColumnCoordinate, Coordinates, GaussianLaw, LawDeclaration, LawEvidence, LawParts,
        NormalityBasis, ProviderSource, QuantityCoordinates, Reading, Regime, Subject, TableLaw,
        VariableRole,
    };

    fn coordinate(name: &str) -> SemanticDigest {
        SemanticDigest::from_bytes(CanonicalWriter::new(name).word(1).finish())
    }

    fn declared(law: ResultLaw, evidence: SemanticDigest, provider: bool) -> DeclaredLaw {
        declared_in(law, evidence, provider, "population")
    }

    fn declared_in(
        law: ResultLaw,
        evidence: SemanticDigest,
        provider: bool,
        population: &str,
    ) -> DeclaredLaw {
        let quantity = QuantityCoordinates {
            population: coordinate(population),
            regime: Regime::observed(),
            horizon: coordinate("horizon"),
            functional: coordinate("functional"),
            units: coordinate("units"),
        };
        let coordinates = Coordinates::per_column(vec![
            ColumnCoordinate::new(quantity).with_variable("y").with_role(VariableRole::Outcome),
        ])
        .unwrap();
        let identity = coordinate("declaration");
        let declaration = LawDeclaration::new(LawParts {
            declaration: identity,
            coordinates,
            provider: identity,
            source: ProviderSource::Native { mechanism_version: identity },
            reading: Reading::Observational,
            subject: Subject::Outcome,
            basis: Basis::Predictive,
            evidence: LawEvidence::declared(vec![evidence]),
        })
        .unwrap();
        let origin = if provider {
            OperationOrigin::Provider { capabilities: vec![Operation::Density, Operation::Sample] }
        } else {
            OperationOrigin::Form
        };
        DeclaredLaw::new(law, declaration, origin).unwrap()
    }

    #[test]
    fn transfer_uses_candidate_identity_and_rejects_ambiguous_matches() {
        let direct = StackDeclaration::Transfer { assumption: "invariant".into() };
        let sources = ["a", "b"];
        let targets = [("y", Some("b")), ("x", Some("a"))];
        assert_eq!(direct.source_order(&sources, &targets).unwrap(), [1, 0]);
        assert!(direct.source_order(&sources, &[("x", None), ("y", None)]).is_err());
        assert!(direct.source_order(&sources, &[("x", Some("a")), ("y", Some("a"))]).is_err());
        let mapped = |pairs: &[(&str, &str)]| StackDeclaration::MappedTransfer {
            assumption: "invariant".into(),
            pairs: pairs.iter().map(|&(s, t)| (s.into(), t.into())).collect(),
        };
        let refits = [("y", None), ("x", None)];
        assert_eq!(
            mapped(&[("a", "x"), ("b", "y")]).source_order(&sources, &refits).unwrap(),
            [1, 0]
        );
        for bad in [
            vec![("a", "x")],
            vec![("a", "x"), ("a", "y")],
            vec![("a", "x"), ("b", "x")],
            vec![("c", "x"), ("b", "y")],
        ] {
            assert!(mapped(&bad).source_order(&sources, &refits).is_err());
        }
        assert!(mapped(&[("a", "y"), ("b", "x")]).source_order(&sources, &targets).is_err());
    }

    #[test]
    fn table_and_sampled_stacks_transfer_retained_weights_in_target_order() {
        let point = |x, population| {
            declared_in(
                ResultLaw::Table(TableLaw::new(vec![x], vec![1.0]).unwrap()),
                coordinate("fit"),
                false,
                population,
            )
        };
        let a = point(1.0, "source");
        let b = point(2.0, "source");
        let normal = declared_in(
            ResultLaw::Gaussian(
                GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
            ),
            coordinate("fit"),
            false,
            "source",
        );
        let x = point(10.0, "target");
        let y = point(20.0, "target");
        let transfer = StackDeclaration::MappedTransfer {
            assumption: "invariant".into(),
            pairs: vec![("a".into(), "x".into()), ("b".into(), "y".into())],
        };
        let ctx = ExecutionContext::for_tests(1);
        let order = transfer.source_order(&["a", "b"], &[("y", None), ("x", None)]).unwrap();
        let weights = [0.75, 0.25];
        for second in [&b, &normal] {
            let origin = if matches!(second.law(), ResultLaw::Table(_)) {
                stacked_law(&[&a, second], &weights).unwrap()
            } else {
                sampled_stack(&[&a, second], &weights, 31, 123, &ctx).unwrap()
            };
            let source = declared_in(origin, coordinate("fit"), false, "source");
            let (result, retained) =
                transfer.execute(&[&source, &y, &x], Some((&weights, &order)), None, &ctx).unwrap();
            assert_eq!(retained, [0.25, 0.75]);
            assert!((result.law().mean().unwrap()[0] - 12.5).abs() < 1e-12);
            assert!(transfer.execute(&[&source, &y, &x], None, None, &ctx).is_err());
            assert!(
                transfer.execute(&[&source, &a, &b], Some((&weights, &order)), None, &ctx).is_err()
            );
        }
    }

    #[test]
    fn finite_and_provider_laws_stack_with_a_gaussian() {
        let mut ledger = EvidenceLedger::new();
        let fit_a = ledger
            .add_source(
                SourceDeclaration::new("fit-a", SourceKind::FittedModel)
                    .with_observations(vec![ObservationId::from_key("fit", &1_u32.to_le_bytes())]),
            )
            .unwrap();
        let fit_b = ledger
            .add_source(
                SourceDeclaration::new("fit-b", SourceKind::FittedModel)
                    .with_observations(vec![ObservationId::from_key("fit", &2_u32.to_le_bytes())]),
            )
            .unwrap();
        let fit_c = ledger
            .add_source(
                SourceDeclaration::new("fit-c", SourceKind::FittedModel)
                    .with_observations(vec![ObservationId::from_key("fit", &3_u32.to_le_bytes())]),
            )
            .unwrap();
        let observations = vec![
            ObservationId::from_key("validation", &1_u32.to_le_bytes()),
            ObservationId::from_key("validation", &2_u32.to_le_bytes()),
        ];
        let validation = ledger
            .add_source(
                SourceDeclaration::new("validation", SourceKind::ObservationSet)
                    .with_observations(observations.clone()),
            )
            .unwrap();
        let bytes = EvidenceLedgerArtifact::to_bytes(&ledger, &[], "stack-ledger").unwrap();
        let rows = observations
            .iter()
            .map(|id| StackValidationRow { observation: id.to_hex(), values: vec![1.0] })
            .collect::<Vec<_>>();
        let finite = declared(
            ResultLaw::Table(TableLaw::new(vec![0.0, 1.0], vec![0.2, 0.8]).unwrap()),
            fit_a.digest(),
            false,
        );
        let gaussian = declared(
            ResultLaw::Gaussian(
                GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
            ),
            fit_b.digest(),
            false,
        );
        let provider = declared(
            ResultLaw::Gaussian(
                GaussianLaw::new(vec![1.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
            ),
            fit_c.digest(),
            true,
        );
        let ctx = ExecutionContext::for_tests(1);
        // One atom and one off-support observation split the weight equally,
        // even though the Gaussian densities differ at the two observations.
        let mut mixed = rows.clone();
        mixed[1].values[0] = 2.0;
        let weights = fit_weights(&[&finite, &gaussian], &mixed, &ctx).unwrap();
        assert!((weights[0] - 0.5).abs() < 1e-12);
        let density_only = DeclaredLaw::new(
            provider.law().clone(),
            provider.declaration().clone(),
            OperationOrigin::Provider { capabilities: vec![Operation::Density] },
        )
        .unwrap();
        assert!(sampled_stack(&[&finite, &density_only], &weights, 32, 7, &ctx).is_err());
        let fit = StackDeclaration::Fit {
            validation_population: coordinate("population").to_hex(),
            validation_source: validation.to_hex(),
            ledger: bytes,
            rows,
            dependence: StackFitDependence::Independent,
        };
        let inputs = [&finite, &gaussian, &provider];
        let (stacked, retained) = fit.execute(&inputs, None, Some((37, 42)), &ctx).unwrap();
        let (replay, _) = fit.execute(&inputs, None, Some((37, 42)), &ctx).unwrap();
        let (redraw, _) = fit.execute(&inputs, None, Some((39, 43)), &ctx).unwrap();
        assert_eq!(stacked.content_digest(), replay.content_digest());
        assert_eq!(stacked.identity(), redraw.identity());
        assert_ne!(stacked.content_digest(), redraw.content_digest());
        assert!(fit.execute(&inputs, None, None, &ctx).is_err());
        assert_eq!(retained, vec![1.0, 0.0, 0.0]);
        assert!(matches!(stacked.law(), ResultLaw::Draws(_)));
        assert_eq!(stacked.law().dimension(), 1);
        assert_eq!(stacked.law().as_draws().unwrap().len(), 37);
        assert!(
            stacked
                .law()
                .as_draws()
                .unwrap()
                .values()
                .iter()
                .all(|value| matches!(*value, 0.0 | 1.0))
        );
    }
}
