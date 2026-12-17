//! Consumers of original effect-constancy effects, without a new constancy or transfer guarantee.
//!
//! an independently consumed effect-constancy artifact is required. Transport contrasts are diagnostic,
//! source-bank preferences are explicitly data dependent, and policy comparisons are affine
//! point evaluations. Neither non-rejection nor agreement supports transport or pooling.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_contract::{DecisionContract, UtilityExpr};
use antecedent_design::decision_eval::{
    DecisionResult, MeanEstimate, MeanSource, Verdict, evaluate_contract_on_means,
};
use antecedent_estimate::effect_constancy::{ContrastReport, PartitionReport, PartitionSupport};
use antecedent_io::prior_bank::{
    CompatibilityReport, PriorArtifactBody, PriorCatalog, TargetDesign,
};

use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use serde::{Deserialize, Serialize};

use antecedent_core::ExecutionContext;

use super::effect_constancy::{EffectConstancy, EffectConstancyIdentity};

/// Original evidence identity and unchanged inferential standing on every consumer result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ConstancyEvidence {
    /// Identity retained independently and verified by the original artifact consumer.
    pub identity: EffectConstancyIdentity,
    /// Point-only inference; this is not a measured heterogeneity guarantee.
    pub inference_claim: String,
    /// Original effect-constancy calibration status, currently `not_measured`.
    pub calibration: String,
    /// Original non-rejection and power caveats.
    pub caveats: Vec<String>,
}

/// Original covariance-aware, family-adjusted contrast for a transport review.
#[derive(Clone, Debug, PartialEq)]
pub struct TransportConstancyDiagnostic {
    /// Original effect-constancy evidence and unchanged limitations.
    pub evidence: ConstancyEvidence,
    /// Original declared contrast, with its original orientation and Holm family.
    pub contrast: ContrastReport,
    /// Always true: this diagnostic never establishes a transport theorem.
    pub separate_transport_identification_required: bool,
}

/// Explicit association of a prior-bank entry with an original effect-constancy partition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorPartitionBinding {
    /// Exact original catalog artifact identity.
    pub artifact_id: String,
    /// Original effect-constancy partition label, rather than a reconstructed effect.
    pub partition: String,
}

/// Original compatibility filtering and advisory effect-similarity ranking.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ConstancyPriorRanking {
    /// Original effect-constancy evidence and unchanged limitations.
    pub evidence: ConstancyEvidence,
    /// Original compatibility reports, in original catalog order.
    pub compatibility: Vec<CompatibilityReport>,
    /// Negative absolute effect differences; higher is closer to the declared target.
    pub scores: Vec<(String, f64)>,
    /// Original bank ranking; incompatible entries remain excluded.
    pub ranked: Vec<CompatibilityReport>,
    /// Explicitly true: selecting a prior with target estimates is data dependent.
    pub data_dependent_selection: bool,
    /// Always false; ranking supplies no automatic pooling or posterior transfer support.
    pub posterior_transfer_supported: bool,
}

/// One original supported effect and the actual input supplied to the policy engine.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstancyPolicyPartition {
    /// Original partition label.
    pub label: String,
    /// Original partition coordinate, not inferred from its label.
    pub coordinate: String,
    /// Actual point source used by the original engine.
    pub source: MeanSource,
    /// Original affine policy evaluation.
    pub result: DecisionResult,
}

/// Point policy results over every original fully supported partition.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstancyPolicyReview {
    /// Original effect-constancy evidence and unchanged limitations.
    pub evidence: ConstancyEvidence,
    /// Each original partition and its original affine decision evaluation.
    pub partitions: Vec<ConstancyPolicyPartition>,
    /// All exactly tied admissible leaders common to every partition; may be empty.
    pub common_leaders: Vec<String>,
    /// Always false: agreement among point estimates is not an optimality guarantee.
    pub generalization_guarantee: bool,
}

/// Original-artifact or downstream declaration failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstancyConsumerError {
    /// Stable original reason code.
    pub code: &'static str,
    /// Stable consumer detail.
    pub detail: &'static str,
    /// Retained original consumer diagnostic.
    pub message: String,
}
impl std::fmt::Display for ConstancyConsumerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}: {}", self.code, self.detail, self.message)
    }
}
impl std::error::Error for ConstancyConsumerError {}

fn invalid(detail: &'static str, message: impl Into<String>) -> ConstancyConsumerError {
    ConstancyConsumerError {
        code: antecedent_core::reason_code!("invalid_argument"),
        detail,
        message: message.into(),
    }
}

/// Deepest utility expression the consumer walks: the decision engine evaluates expressions
/// recursively, so this is a stack-safety bound on nesting, not a bound on policy size. The
/// number of actions, inputs and expression nodes is bounded by the caller's own contract.
const MAX_UTILITY_NESTING: usize = 64;

fn bounded_policy(contract: &DecisionContract) -> Result<(), ConstancyConsumerError> {
    let refuse = || {
        invalid(
            antecedent_core::reason_details::effect_constancy_consumer::LIMITS_EXCEEDED,
            "bounded affine policy required",
        )
    };
    if !contract.constraints.is_empty() {
        return Err(refuse());
    }
    for action in &contract.actions {
        let mut pending = vec![(&action.utility, 0usize)];
        while let Some((expr, depth)) = pending.pop() {
            if depth > MAX_UTILITY_NESTING {
                return Err(refuse());
            }
            match expr {
                UtilityExpr::Const(_) | UtilityExpr::Input(_) => {}
                UtilityExpr::Neg(child) => pending.push((child, depth + 1)),
                UtilityExpr::Add(a, b)
                | UtilityExpr::Sub(a, b)
                | UtilityExpr::Mul(a, b)
                | UtilityExpr::Min(a, b)
                | UtilityExpr::Max(a, b) => {
                    pending.push((a, depth + 1));
                    pending.push((b, depth + 1));
                }
            }
        }
    }
    Ok(())
}

/// A freshly verified original effect-constancy artifact used by real downstream engines.
#[derive(Clone, Debug)]
pub struct ConstancyConsumers {
    original: EffectConstancy,
}
impl ConstancyConsumers {
    /// Verify full original artifact evidence against a separately retained identity.
    ///
    /// # Errors
    /// Original artifact corruption, changed evidence identity or non-replaying values.
    pub fn consume(
        bytes: &[u8],
        expected: &EffectConstancyIdentity,
    ) -> Result<Self, ConstancyConsumerError> {
        let original = EffectConstancy::consume(bytes, Some(expected)).map_err(|error| {
            invalid(
                antecedent_core::reason_details::effect_constancy_consumer::ARTIFACT_INVALID,
                error.to_string(),
            )
        })?;
        Ok(Self { original })
    }

    fn evidence(&self) -> ConstancyEvidence {
        let report = self.original.report();
        ConstancyEvidence {
            identity: self.original.identity().clone(),
            inference_claim: report.inference_claim,
            calibration: report.calibration,
            caveats: report.caveats,
        }
    }

    fn partition(&self, label: &str) -> Result<&PartitionReport, ConstancyConsumerError> {
        let partition =
            self.original.result().partitions.iter().find(|p| p.label == label).ok_or_else(
                || {
                    invalid(
                    antecedent_core::reason_details::effect_constancy_consumer::PARTITION_MISSING,
                    label,
                )
                },
            )?;
        if partition.support != PartitionSupport::Supported {
            return Err(ConstancyConsumerError {
                code: antecedent_core::reason_code!("route_not_supported"),
                detail:
                    antecedent_core::reason_details::effect_constancy_consumer::SUPPORT_UNSUPPORTED,
                message: label.into(),
            });
        }
        Ok(partition)
    }

    /// Read a selected original contrast for an explicitly separate transport review.
    ///
    /// # Errors
    /// Unknown/partial partition or a contrast absent from the original declared family.
    pub fn transport_diagnostic(
        &self,
        left: &str,
        right: &str,
    ) -> Result<TransportConstancyDiagnostic, ConstancyConsumerError> {
        self.partition(left)?;
        self.partition(right)?;
        let contrast = self
            .original
            .result()
            .contrasts
            .iter()
            .find(|c| c.left == left && c.right == right)
            .ok_or_else(|| {
                invalid(
                    antecedent_core::reason_details::effect_constancy_consumer::CONTRAST_MISSING,
                    "the original oriented contrast is not in the declared family",
                )
            })?;
        Ok(TransportConstancyDiagnostic {
            evidence: self.evidence(),
            contrast: contrast.clone(),
            separate_transport_identification_required: true,
        })
    }

    /// Filter the original prior catalog, then rank usable entries by declared effect proximity.
    ///
    /// Does not synthesize a posterior from standard errors, pool studies, or feed target
    /// evidence back as an independent prior. Actual prior transfer still uses its original
    /// artifact, overlap and causal compatibility checks.
    ///
    /// # Errors
    /// Duplicate/missing source bindings or unsupported partitions.
    pub fn rank_prior_sources(
        &self,
        catalog: &PriorCatalog,
        target: &TargetDesign,
        target_partition: &str,
        bindings: &[PriorPartitionBinding],
    ) -> Result<ConstancyPriorRanking, ConstancyConsumerError> {
        if bindings.len() != catalog.sources.len() {
            return Err(invalid(
                antecedent_core::reason_details::effect_constancy_consumer::CATALOG_BINDING_INVALID,
                "one explicit partition binding per catalog entry is required",
            ));
        }
        let target_effect = self.partition(target_partition)?.effect;
        // Index the bindings once so matching is linear in the catalog size.
        let mut by_artifact =
            std::collections::BTreeMap::<&str, Vec<&PriorPartitionBinding>>::new();
        for binding in bindings {
            by_artifact.entry(binding.artifact_id.as_str()).or_default().push(binding);
        }
        let mut seen = BTreeSet::new();
        let mut scores = Vec::with_capacity(bindings.len());
        for source in &catalog.sources {
            if !seen.insert(source.meta.artifact_id.as_str()) {
                return Err(invalid(
                    antecedent_core::reason_details::effect_constancy_consumer::CATALOG_BINDING_INVALID,
                    "duplicate catalog identity",
                ));
            }
            let matching =
                by_artifact.get(source.meta.artifact_id.as_str()).map_or(&[][..], Vec::as_slice);
            let [binding] = matching else {
                return Err(invalid(
                    antecedent_core::reason_details::effect_constancy_consumer::CATALOG_BINDING_INVALID,
                    if matching.is_empty() {
                        "missing source partition"
                    } else {
                        "duplicate source binding"
                    },
                ));
            };
            let score = -(self.partition(&binding.partition)?.effect - target_effect).abs();
            if !score.is_finite() {
                return Err(invalid(
                    antecedent_core::reason_details::effect_constancy_consumer::CATALOG_BINDING_INVALID,
                    "nonfinite effect difference",
                ));
            }
            scores.push((source.meta.artifact_id.clone(), score));
        }
        let compatibility = catalog.filter_compatible(target);
        let ranked = catalog.rank(&compatibility, &scores);
        Ok(ConstancyPriorRanking {
            evidence: self.evidence(),
            compatibility,
            scores,
            ranked,
            data_dependent_selection: true,
            posterior_transfer_supported: false,
        })
    }

    /// Run the original affine mean decision on each original supported partition effect.
    ///
    /// The explicitly supplied effect coordinate must preserve the original common estimand,
    /// units, population and regime. All tied leaders use the original exact comparison.
    ///
    /// # Errors
    /// Semantic mismatch, partial support, invalid/non-affine contract or unavailable law.
    pub fn policy_review(
        &self,
        contract: &DecisionContract,
        effect: &ScientificQuantity,
    ) -> Result<ConstancyPolicyReview, ConstancyConsumerError> {
        bounded_policy(contract)?;
        let estimand = &self.original.result().estimand;
        if effect.validate().is_err()
            || effect.functional_id != estimand.estimand
            || effect.units != estimand.units
            || effect.population_id != estimand.population
            || effect.regime_id != estimand.regime
            || effect.transform_id != "identity"
            || !effect.conditioning.is_empty()
        {
            return Err(invalid(
                antecedent_core::reason_details::effect_constancy_consumer::QUANTITY_MISMATCH,
                "explicit effect coordinate must preserve the original estimand",
            ));
        }
        let mut common: Option<BTreeSet<String>> = None;
        let mut partitions = Vec::with_capacity(self.original.result().partitions.len());
        for original in &self.original.result().partitions {
            let partition = self.partition(&original.label)?;
            let source = MeanSource {
                coordinates: vec![effect.clone()],
                means: vec![partition.effect],
                provider_id: "effect_constancy_original_partition".into(),
                snapshot_id: format!(
                    "{}:partition:{}:{}:{}",
                    self.original.identity().evidence_id,
                    partition.label.len(),
                    partition.label,
                    partition.coordinate
                ),
                causal_contract_id: self.original.identity().estimand_id.clone(),
                rng_id: "no_draws_point_effect".into(),
                estimate: MeanEstimate::Frequentist,
            };
            let result = evaluate_contract_on_means(contract, &source).map_err(|error| {
                invalid(antecedent_core::reason_details::effect_constancy_consumer::DECISION_UNSUPPORTED, format!("{error:?}"))
            })?;
            let leaders: BTreeSet<String> = match &result.verdict {
                Verdict::UniquelyOptimal(id) => [id.clone()].into_iter().collect(),
                Verdict::Indistinguishable(ids) => ids.iter().cloned().collect(),
                Verdict::NoAdmissibleAction => BTreeSet::new(),
            };
            common = Some(match common {
                None => leaders,
                Some(old) => old.intersection(&leaders).cloned().collect(),
            });
            partitions.push(ConstancyPolicyPartition {
                label: partition.label.clone(),
                coordinate: partition.coordinate.clone(),
                source,
                result,
            });
        }
        Ok(ConstancyPolicyReview {
            evidence: self.evidence(),
            partitions,
            common_leaders: common.unwrap_or_default().into_iter().collect(),
            generalization_guarantee: false,
        })
    }
}

/// Identity of one consumer entry: the verified original constancy artifact the consumers
/// read, the entry, and the inputs `build` declares.
fn consumer_question(
    consumers: &ConstancyConsumers,
    entry: &str,
    build: impl FnOnce(&mut Declaration),
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.effect_constancy_consumers.v2");
    d.field("entry", entry).field("original", &Wire(consumers.original.identity()));
    build(&mut d);
    d.finish()
}

/// A prior catalog: every source's metadata and the body it names, in catalog order (the
/// ranking reads the order).
struct CatalogIdentity<'a>(&'a PriorCatalog);

impl Canonical for CatalogIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.0.sources.len() as u64);
        for source in &self.0.sources {
            Wire(&source.meta).encode(out);
            match &source.artifact {
                None => {
                    out.text("none");
                }
                Some(PriorArtifactBody::Bytes(bytes)) => {
                    out.text("bytes").bytes(&antecedent_core::CanonicalWriter::digest_bytes(
                        "antecedent.effect_constancy_consumers.prior_body.v1",
                        bytes,
                    ));
                }
                Some(PriorArtifactBody::Path(path)) => {
                    out.text("path");
                    crate::analysis::supplied_identity::encode_path(out, path);
                }
            }
        }
    }
}

/// A target design: its estimand, required variables, tag filters and unidentified-fit flag.
struct TargetIdentity<'a>(&'a TargetDesign);

impl Canonical for TargetIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        Wire(&self.0.estimand).encode(out);
        let variables: Vec<&str> = self.0.variables.iter().map(String::as_str).collect();
        out.texts(&variables);
        out.word(self.0.tags.len() as u64);
        for (key, value) in &self.0.tags {
            out.text(key).text(value);
        }
        out.word(u64::from(self.0.allow_unidentified));
    }
}

/// The partition bindings, in catalog order.
struct BindingsIdentity<'a>(&'a [PriorPartitionBinding]);

impl Canonical for BindingsIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.0.len() as u64);
        for binding in self.0 {
            out.text(&binding.artifact_id).text(&binding.partition);
        }
    }
}

type Review<T> = Box<dyn Fn() -> Result<T, ConstancyConsumerError> + Send + Sync>;

/// A review bound to an immutable, independently verified constancy result.
pub struct PreparedConstancyReview<T> {
    family: super::supplied_terminal::PreparedFamily,
    evaluate: Review<T>,
}

impl<T> PreparedConstancyReview<T> {
    fn new(
        ctx: &ExecutionContext,
        entry: &'static str,
        question: [u8; 32],
        evaluate: Review<T>,
    ) -> Result<Self, crate::CausalError> {
        super::supplied_terminal::admit_compile(ctx)?;
        let family = super::supplied_terminal::PreparedFamily::new(
            crate::planner::lowered::ProgramCell::EffectConstancyConsumers,
            entry,
            question,
        )?;
        Ok(Self { family, evaluate })
    }

    /// The published review's program before evaluation.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Recheck support and all consumer premises, then compute a fresh advisory result.
    ///
    /// # Errors
    /// The same publication and consumer refusals as the direct published review.
    pub fn run(&self, ctx: &ExecutionContext) -> Result<T, ConstancyConsumerError> {
        let (_scoped, publication) = self.family.enter(ctx).map_err(support_error)?;
        publication.finish((self.evaluate)())
    }
}

#[allow(clippy::needless_pass_by_value, reason = "used as a Result::map_err callback")]
fn support_error(error: antecedent_core::NotSupported) -> ConstancyConsumerError {
    ConstancyConsumerError { code: error.code(), detail: error.detail, message: error.to_string() }
}

fn transport_diagnostic_question(
    consumers: &ConstancyConsumers,
    left: &str,
    right: &str,
) -> [u8; 32] {
    consumer_question(consumers, "transport_diagnostic", |d| {
        d.field("left", left).field("right", right);
    })
}

impl ConstancyConsumers {
    /// Bind the inputs of [`published_transport_diagnostic`] without running the review.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare_transport_diagnostic(
        self,
        left: String,
        right: String,
        ctx: &ExecutionContext,
    ) -> Result<PreparedConstancyReview<TransportConstancyDiagnostic>, crate::CausalError> {
        let question = transport_diagnostic_question(&self, &left, &right);
        PreparedConstancyReview::new(
            ctx,
            "transport_diagnostic",
            question,
            Box::new(move || self.transport_diagnostic(&left, &right)),
        )
    }
}

fn prior_ranking_question(
    consumers: &ConstancyConsumers,
    catalog: &PriorCatalog,
    target: &TargetDesign,
    target_partition: &str,
    bindings: &[PriorPartitionBinding],
) -> [u8; 32] {
    consumer_question(consumers, "rank_prior_sources", |d| {
        d.field("catalog", &CatalogIdentity(catalog))
            .field("target", &TargetIdentity(target))
            .field("target_partition", target_partition)
            .field("bindings", &BindingsIdentity(bindings));
    })
}

impl ConstancyConsumers {
    /// Bind the inputs of [`published_prior_ranking`] without running the review.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare_prior_ranking(
        self,
        catalog: PriorCatalog,
        target: TargetDesign,
        target_partition: String,
        bindings: Vec<PriorPartitionBinding>,
        ctx: &ExecutionContext,
    ) -> Result<PreparedConstancyReview<ConstancyPriorRanking>, crate::CausalError> {
        let question =
            prior_ranking_question(&self, &catalog, &target, &target_partition, &bindings);
        PreparedConstancyReview::new(
            ctx,
            "rank_prior_sources",
            question,
            Box::new(move || {
                self.rank_prior_sources(&catalog, &target, &target_partition, &bindings)
            }),
        )
    }
}

fn policy_review_question(
    consumers: &ConstancyConsumers,
    contract: &DecisionContract,
    effect: &ScientificQuantity,
) -> [u8; 32] {
    consumer_question(consumers, "policy_review", |d| {
        d.field("contract", contract).field("effect", effect);
    })
}

impl ConstancyConsumers {
    /// Bind the inputs of [`published_policy_review`] without running the review.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare_policy_review(
        self,
        contract: DecisionContract,
        effect: ScientificQuantity,
        ctx: &ExecutionContext,
    ) -> Result<PreparedConstancyReview<ConstancyPolicyReview>, crate::CausalError> {
        let question = policy_review_question(&self, &contract, &effect);
        PreparedConstancyReview::new(
            ctx,
            "policy_review",
            question,
            Box::new(move || self.policy_review(&contract, &effect)),
        )
    }
}

fn publish_consumer<T>(
    ctx: &ExecutionContext,
    entry: &'static str,
    question: [u8; 32],
    value: Result<T, ConstancyConsumerError>,
) -> Result<T, ConstancyConsumerError> {
    let (_scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::EffectConstancyConsumers,
        entry,
        question,
    )
    .map_err(support_error)?;
    publication.finish(value)
}

/// The same transport contrast, published as `temporal.effect_constancy_consumers`.
///
/// # Errors
///
/// The support refusal of that unit, or any refusal of [`ConstancyConsumers::transport_diagnostic`].
pub fn published_transport_diagnostic(
    consumers: &ConstancyConsumers,
    left: &str,
    right: &str,
    ctx: &ExecutionContext,
) -> Result<TransportConstancyDiagnostic, ConstancyConsumerError> {
    publish_consumer(
        ctx,
        "transport_diagnostic",
        transport_diagnostic_question(consumers, left, right),
        consumers.transport_diagnostic(left, right),
    )
}

/// The same source ranking, published as `temporal.effect_constancy_consumers`.
///
/// # Errors
///
/// The support refusal of that unit, or any refusal of [`ConstancyConsumers::rank_prior_sources`].
pub fn published_prior_ranking(
    consumers: &ConstancyConsumers,
    catalog: &PriorCatalog,
    target: &TargetDesign,
    target_partition: &str,
    bindings: &[PriorPartitionBinding],
    ctx: &ExecutionContext,
) -> Result<ConstancyPriorRanking, ConstancyConsumerError> {
    publish_consumer(
        ctx,
        "rank_prior_sources",
        prior_ranking_question(consumers, catalog, target, target_partition, bindings),
        consumers.rank_prior_sources(catalog, target, target_partition, bindings),
    )
}

/// The same affine policy review, published as `temporal.effect_constancy_consumers`.
///
/// # Errors
///
/// The support refusal of that unit, or any refusal of [`ConstancyConsumers::policy_review`].
pub fn published_policy_review(
    consumers: &ConstancyConsumers,
    contract: &DecisionContract,
    effect: &ScientificQuantity,
    ctx: &ExecutionContext,
) -> Result<ConstancyPolicyReview, ConstancyConsumerError> {
    publish_consumer(
        ctx,
        "policy_review",
        policy_review_question(consumers, contract, effect),
        consumers.policy_review(contract, effect),
    )
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn digest(build: impl FnOnce(&mut Declaration)) -> [u8; 32] {
        let mut d = Declaration::new("antecedent.effect_constancy_consumers.test.v1");
        build(&mut d);
        d.finish()
    }

    #[test]
    fn bindings_are_ordered_and_name_both_fields() {
        let binding = |artifact: &str, partition: &str| PriorPartitionBinding {
            artifact_id: artifact.to_owned(),
            partition: partition.to_owned(),
        };
        let of = |bindings: &[PriorPartitionBinding]| {
            digest(|d| {
                d.field("bindings", &BindingsIdentity(bindings));
            })
        };
        let ab = [binding("a", "x"), binding("b", "y")];
        assert_eq!(of(&ab), of(&[binding("a", "x"), binding("b", "y")]));
        assert_ne!(of(&ab), of(&[binding("b", "y"), binding("a", "x")]));
        assert_ne!(of(&ab), of(&[binding("a", "x"), binding("b", "z")]));
    }

    #[test]
    fn an_empty_catalog_differs_from_one_with_a_source() {
        use antecedent_io::prior_bank::{EstimandFingerprint, PriorSourceMeta, PriorSourceRef};
        let of = |catalog: &PriorCatalog| {
            digest(|d| {
                d.field("catalog", &CatalogIdentity(catalog));
            })
        };
        let estimand = EstimandFingerprint::new("ate", "t", "y");
        let one = PriorCatalog::from_sources(vec![PriorSourceRef::with_bytes(
            PriorSourceMeta::new("a", estimand, "identified"),
            std::sync::Arc::<[u8]>::from(&b"body"[..]),
        )]);
        assert_eq!(of(&one), of(&one.clone()));
        assert_ne!(of(&PriorCatalog::new()), of(&one));
    }

    #[test]
    fn fa7_bindings_keep_artifact_partition_pairs_in_order() {
        let cases = [
            vec![],
            vec![("a", "x"), ("b", "y")],
            vec![("b", "y"), ("a", "x")],
            vec![("a", "y"), ("b", "x")],
            vec![("a", "x"), ("a", "x")],
        ];
        let identity = |rows: &Vec<(&str, &str)>| {
            let bindings = rows
                .iter()
                .map(|(artifact, partition)| PriorPartitionBinding {
                    artifact_id: (*artifact).into(),
                    partition: (*partition).into(),
                })
                .collect::<Vec<_>>();
            digest(|d| {
                d.field("bindings", &BindingsIdentity(&bindings));
            })
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(a == b, identity(a) == identity(b));
            }
        }
    }

    #[test]
    fn fa7_catalog_keeps_source_order_and_body_branches() {
        use antecedent_io::prior_bank::{EstimandFingerprint, PriorSourceMeta, PriorSourceRef};
        let cases = [
            vec![("a", 0_u8, ""), ("b", 1, "data")],
            vec![("b", 1, "data"), ("a", 0, "")],
            vec![("a", 1, "data"), ("b", 0, "")],
            vec![("a", 2, "data"), ("b", 0, "")],
            vec![("a", 1, "data"), ("a", 1, "data")],
        ];
        let identity = |rows: &Vec<(&str, u8, &str)>| {
            let sources = rows
                .iter()
                .map(|&(id, kind, body)| {
                    let meta = PriorSourceMeta::new(
                        id,
                        EstimandFingerprint::new("ate", "t", "y"),
                        "identified",
                    );
                    match kind {
                        0 => PriorSourceRef::from_meta(meta),
                        1 => PriorSourceRef::with_bytes(
                            meta,
                            std::sync::Arc::<[u8]>::from(body.as_bytes()),
                        ),
                        _ => PriorSourceRef::with_path(meta, body),
                    }
                })
                .collect();
            let catalog = PriorCatalog::from_sources(sources);
            digest(|d| {
                d.field("catalog", &CatalogIdentity(&catalog));
            })
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(a == b, identity(a) == identity(b));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn fa7_catalog_distinguishes_non_utf8_paths_without_filesystem_access() {
        use antecedent_io::prior_bank::{EstimandFingerprint, PriorSourceMeta, PriorSourceRef};
        use std::{ffi::OsString, os::unix::ffi::OsStringExt, path::PathBuf};
        let path = |byte| PathBuf::from(OsString::from_vec(vec![b'p', byte]));
        let left = path(0x80);
        let right = path(0x81);
        assert_eq!(left.to_string_lossy(), right.to_string_lossy());
        let identity = |path| {
            let meta =
                PriorSourceMeta::new("a", EstimandFingerprint::new("ate", "t", "y"), "identified");
            let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::with_path(meta, path)]);
            digest(|d| {
                d.field("catalog", &CatalogIdentity(&catalog));
            })
        };
        assert_ne!(identity(left), identity(right));
    }

    #[test]
    fn fa7_target_identity_keeps_variable_sets_and_tag_pairs() {
        use antecedent_io::prior_bank::EstimandFingerprint;
        use std::collections::{BTreeMap, BTreeSet};
        let cases = [
            (vec!["t", "y"], vec![("region", "north"), ("period", "2025")]),
            (vec!["y", "t", "t"], vec![("period", "2025"), ("region", "north")]),
            (vec!["t"], vec![("region", "north"), ("period", "2025")]),
            (vec!["t", "y"], vec![("region", "2025"), ("period", "north")]),
        ];
        let key = |(vars, tags): &(Vec<&str>, Vec<(&str, &str)>)| {
            (
                vars.iter().map(|v| (*v).to_owned()).collect::<BTreeSet<_>>(),
                tags.iter()
                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                    .collect::<BTreeMap<_, _>>(),
            )
        };
        let identity = |(vars, tags): &(Vec<&str>, Vec<(&str, &str)>)| {
            let mut target =
                TargetDesign::new(EstimandFingerprint::new("ate", "t", "y"), vars.iter().copied());
            target.tags = tags.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
            digest(|d| {
                d.field("target", &TargetIdentity(&target));
            })
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), identity(a) == identity(b));
            }
        }
    }
}
