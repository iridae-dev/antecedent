//! Native fitted Gaussian laws and their selection-diagram transport.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest, digest_from_hex};
use antecedent_io_core::MechanismCompositionPremisesWire;
use antecedent_model::compose::{
    ComposedLinearGaussian, ComposedModelSpec, JointGaussian, MechanismOrigin,
    SelectionDiagramDeclaration,
};
use antecedent_model::mechanism_transport::{
    DETAIL_DIAGRAM_SOURCE_MISMATCH, MechanismTransportRequest, transport_linear_gaussian,
};
use antecedent_stats::result_law::{
    Basis, ColumnCoordinate, Coordinates, DeclaredLaw, GaussianLaw, LawDeclaration, LawEvidence,
    LawParts, NormalityBasis, ObligationRef, OperationOrigin, ProviderSource, QuantityCoordinates,
    Reading, Regime, ResultLaw, Subject, TableOperation, TransportRecord,
};

use super::{NowcastRefusal, admit_operation, details, invalid, refusal};
use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::transported_mechanism::model_error;

pub(super) struct GaussianModel {
    model: Arc<ComposedLinearGaussian>,
    interventions: Vec<(String, f64)>,
}

impl GaussianModel {
    fn new(model: ComposedLinearGaussian) -> Self {
        Self { model: Arc::new(model), interventions: Vec::new() }
    }

    fn joint(&self) -> Result<JointGaussian, NowcastRefusal> {
        let interventions: Vec<_> =
            self.interventions.iter().map(|(name, value)| (name.as_str(), *value)).collect();
        self.model.law(&interventions).map_err(model_refusal)
    }

    fn reading(&self) -> Reading {
        if self.interventions.is_empty() { Reading::Observational } else { Reading::Interventional }
    }

    fn regime(&self) -> Regime {
        let label = coordinate("regime", &self.model.spec().target.regime);
        if self.interventions.is_empty() {
            Regime::observed().labelled(label)
        } else {
            Regime::with_schedule(values_digest("intervention", &self.interventions))
                .labelled(label)
        }
    }
}

fn values_digest(kind: &str, values: &[(String, f64)]) -> SemanticDigest {
    SemanticDigest::from_bytes(
        Declaration::new("antecedent.law_plan.gaussian.values.v1")
            .field("kind", kind)
            .field("values", &Wire(&values))
            .finish(),
    )
}

pub(super) fn assignments(
    input_names: &[String],
    values: &[(String, f64)],
) -> Result<Vec<(String, f64)>, NowcastRefusal> {
    // Assignments are keyed by variable name; a repeated name is refused below.
    let values: Vec<(String, f64)> = antecedent_core::canonical_order::multiset(
        values.iter().map(|(name, value)| (name.clone(), value.to_bits())).collect(),
    )
    .into_iter()
    .map(|(name, bits)| (name, f64::from_bits(bits)))
    .collect();
    if values.is_empty()
        || values.windows(2).any(|pair| pair[0].0 == pair[1].0)
        || values.iter().any(|(name, value)| !input_names.contains(name) || !value.is_finite())
    {
        return Err(invalid("supply finite values for distinct variables in the input law"));
    }
    Ok(values)
}

pub(super) fn intervene(
    base: &DeclaredLaw,
    model: &GaussianModel,
    values: &[(String, f64)],
    ctx: &ExecutionContext,
) -> Result<(DeclaredLaw, GaussianModel), NowcastRefusal> {
    reserve_work(model.model.variables().len(), ctx)?;
    let mut interventions = model.interventions.clone();
    for (name, value) in values {
        match interventions.binary_search_by(|(variable, _)| variable.cmp(name)) {
            Ok(index) => interventions[index].1 = *value,
            Err(index) => interventions.insert(index, (name.clone(), *value)),
        }
    }
    let model = GaussianModel { model: Arc::clone(&model.model), interventions };
    let lineage = values_digest("intervention", values);
    let model_declaration = declaration(&model, lineage)?;
    let declaration = derived_declaration(base, lineage, &model_declaration, &[])?;
    let joint = model.joint()?;
    let law =
        law(joint.mean(), joint.covariance_matrix(), declaration, OperationOrigin::ModelBacked)?;
    Ok((law, model))
}

pub(super) fn condition(
    base: &DeclaredLaw,
    model: &GaussianModel,
    evidence: &[(String, f64)],
    ctx: &ExecutionContext,
) -> Result<DeclaredLaw, NowcastRefusal> {
    reserve_work(model.model.variables().len(), ctx)?;
    for (name, _) in evidence {
        if model.interventions.iter().any(|(intervened, _)| intervened == name) {
            return Err(refusal(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED,
                "cannot use an intervention assignment as observed evidence",
            ));
        }
    }
    let values: Vec<_> = evidence.iter().map(|(name, value)| (name.as_str(), *value)).collect();
    let ResultLaw::Gaussian(retained) = base.law() else {
        return Err(invalid("conditional model is missing its Gaussian law"));
    };
    // These are the same moments used to publish the parent node. The
    // covariance is constructed symmetric before that publication.
    let conditional = model.model.condition_retained_law(retained, &values).map_err(|error| {
        refusal(
            antecedent_core::reason_code!("quantity_semantics_mismatch"),
            antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED,
            error.to_string(),
        )
    })?;
    let event = values_digest("condition", evidence);
    let columns = base.declaration().coordinates().columns();
    let coordinates = Coordinates::per_column(
        columns
            .iter()
            .filter(|column| !evidence.iter().any(|(name, _)| column.variable() == Some(name)))
            .map(|column| column.clone().with_conditioning(event))
            .collect(),
    )
    .map_err(|error| invalid(error.to_string()))?;
    let declaration =
        LawDeclaration::derived((base.declaration(), &base.identity()), &[], &event, &[])
            .with_coordinates(coordinates)
            .map_err(|error| invalid(error.to_string()))?;
    law(conditional.mean(), conditional.covariance_matrix(), declaration, OperationOrigin::Form)
}

/// The parent's declaration, derived through [`LawDeclaration::derived`], with the model's
/// coordinates, reading, provider, subject and basis, and the model's evidence when the parent
/// declared its own.
fn derived_declaration(
    base: &DeclaredLaw,
    lineage: SemanticDigest,
    model: &LawDeclaration,
    added: &[ObligationRef],
) -> Result<LawDeclaration, NowcastRefusal> {
    let mut obligations = model.obligations().to_vec();
    obligations.extend_from_slice(added);
    let mut declaration = LawDeclaration::derived(
        (base.declaration(), &base.identity()),
        &[],
        &lineage,
        &obligations,
    )
    .with_coordinates_and_reading(model.coordinates().clone(), *model.reading())
    .map_err(|error| invalid(error.to_string()))?
    .with_provider(*model.provider())
    .with_subject(model.subject())
    .with_basis(model.basis());
    let mechanism_version = *declaration.declaration();
    declaration = declaration.with_source(ProviderSource::Native { mechanism_version });
    if declaration.evidence().is_declared() {
        for identity in model.evidence().identities() {
            declaration = declaration.with_evidence(*identity);
        }
    }
    Ok(declaration)
}

pub(super) fn spec(
    declaration: &MechanismCompositionPremisesWire,
) -> Result<ComposedModelSpec, NowcastRefusal> {
    declaration.to_spec().map_err(|error| invalid(error.to_string()))
}

pub(super) fn source(
    spec: &ComposedModelSpec,
    ctx: &ExecutionContext,
) -> Result<(DeclaredLaw, GaussianModel), NowcastRefusal> {
    if spec.admit_declared_mechanisms
        || spec.mechanisms.iter().any(|m| m.provenance.origin != MechanismOrigin::Fitted)
    {
        return Err(refusal(
            antecedent_core::reason_code!("route_not_supported"),
            antecedent_core::reason_details::mechanism_transport::ORIGIN_NOT_FITTED,
            "supply fitted mechanisms for the source law",
        ));
    }
    reserve_work(spec.mechanisms.len(), ctx)?;
    let model = GaussianModel::new(ComposedLinearGaussian::compile(spec).map_err(model_refusal)?);
    let identity = SemanticDigest::from_bytes(
        Declaration::new("antecedent.law_plan.fitted_gaussian.v1")
            .field("model", &Wire(&MechanismCompositionPremisesWire::from_spec(model.model.spec())))
            .finish(),
    );
    let declaration = declaration(&model, identity)?;
    let joint = model.joint()?;
    let law =
        law(joint.mean(), joint.covariance_matrix(), declaration, OperationOrigin::ModelBacked)?;
    Ok((law, model))
}

pub(super) fn check_target(
    target: &ComposedModelSpec,
    input_names: &[String],
) -> Result<(), NowcastRefusal> {
    if !target.edges.is_empty() || target.admit_declared_mechanisms {
        return Err(invalid("transport takes its graph from the input and uses fitted mechanisms"));
    }
    if target.selection_diagrams.len() != 1 {
        return Err(invalid("declare exactly one transport selection diagram"));
    }
    for mechanism in &target.mechanisms {
        if mechanism.provenance.origin != MechanismOrigin::Fitted
            || !input_names.contains(&mechanism.variable)
        {
            return Err(invalid("each target refit must be fitted and name an input variable"));
        }
    }
    Ok(())
}

pub(super) fn transport(
    model: &GaussianModel,
    base: &DeclaredLaw,
    target: &ComposedModelSpec,
    ctx: &ExecutionContext,
) -> Result<(DeclaredLaw, GaussianModel), NowcastRefusal> {
    admit_operation(TableOperation::Transport, base)?;
    let [diagram] = target.selection_diagrams.as_slice() else {
        return Err(invalid("declare exactly one transport selection diagram"));
    };
    if diagram.source_population != model.model.spec().target.population {
        return Err(refusal(
            antecedent_core::reason_code!("quantity_semantics_mismatch"),
            DETAIL_DIAGRAM_SOURCE_MISMATCH,
            "selection diagram source must name the input law's population",
        ));
    }
    reserve_work(model.model.variables().len(), ctx)?;
    for refit in &target.mechanisms {
        let source = model
            .model
            .spec()
            .mechanisms
            .iter()
            .find(|model| model.variable == refit.variable)
            .ok_or_else(|| invalid("target refit does not name a source variable"))?;
        if source.output_units != refit.output_units
            || source.output_transform != refit.output_transform
        {
            return Err(refusal(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED,
                format!("target refit changes the units or scale of {}", refit.variable),
            ));
        }
    }
    let request = MechanismTransportRequest {
        target: target.target.clone(),
        diagram: diagram.clone(),
        source_mechanisms: model.model.spec().mechanisms.clone(),
        target_mechanisms: target.mechanisms.clone(),
        edges: model.model.spec().edges.clone(),
        invariances: target.invariances.clone(),
        dependence: target.dependence.clone(),
    };
    let transported = transport_linear_gaussian(&request).map_err(model_refusal)?;
    let model = GaussianModel {
        model: Arc::new(transported.model().clone()),
        interventions: model.interventions.clone(),
    };
    let version = SemanticDigest::from_bytes(transported.identity());
    let diagram_digest = diagram_digest(diagram);
    let selection = ObligationRef::new(diagram_digest, "selection_diagram");
    let model_declaration = declaration(&model, version)?;
    let declaration = derived_declaration(base, version, &model_declaration, &[selection])?
        .with_transport(TransportRecord {
            source_population: coordinate("population", &diagram.source_population),
            target_population: coordinate("population", &diagram.target_population),
            diagram: diagram_digest,
        });
    let joint = model.joint()?;
    let law =
        law(joint.mean(), joint.covariance_matrix(), declaration, OperationOrigin::ModelBacked)?;
    Ok((law, model))
}

fn diagram_digest(diagram: &SelectionDiagramDeclaration) -> SemanticDigest {
    let mut writer = CanonicalWriter::new("antecedent.law_plan.selection_diagram.v1");
    writer.text(&diagram.source_population).text(&diagram.target_population);
    let nodes: Vec<(&str, Vec<&str>)> = diagram
        .selection_nodes
        .iter()
        .map(|node| {
            (
                node.name.as_str(),
                antecedent_core::canonical_order::multiset(
                    node.points_into.iter().map(String::as_str).collect(),
                ),
            )
        })
        .collect();
    writer.sorted_multiset(nodes, |writer, (name, targets)| {
        writer.text(name).text_multiset(targets);
    });
    SemanticDigest::from_bytes(writer.finish())
}

fn coordinate(kind: &str, value: &str) -> SemanticDigest {
    let mut writer = CanonicalWriter::new("antecedent.law_plan.gaussian.coordinate.v1");
    writer.text(kind).text(value);
    SemanticDigest::from_bytes(writer.finish())
}

fn declaration(
    model: &GaussianModel,
    identity: SemanticDigest,
) -> Result<LawDeclaration, NowcastRefusal> {
    let spec = model.model.spec();
    let population = coordinate("population", &spec.target.population);
    let regime = model.regime();
    let coordinates = Coordinates::per_column(
        spec.mechanisms
            .iter()
            .map(|mechanism| {
                ColumnCoordinate::new(QuantityCoordinates {
                    population,
                    regime,
                    horizon: coordinate("horizon", "static"),
                    functional: coordinate("functional", "identity"),
                    units: coordinate("units", &mechanism.output_units),
                })
                .with_variable(&mechanism.variable)
                .with_transform(coordinate("transform", &mechanism.output_transform))
            })
            .collect(),
    )
    .map_err(|error| invalid(error.to_string()))?;
    let evidence = LawEvidence::declared(
        spec.mechanisms
            .iter()
            .filter(|m| m.provenance.origin == MechanismOrigin::Fitted)
            .map(|m| {
                let id = &m.provenance.evidence_id;
                digest_from_hex(id)
                    .map_or_else(|| coordinate("evidence", id), SemanticDigest::from_bytes)
            })
            .collect(),
    );
    let mut declaration = LawDeclaration::new(LawParts {
        declaration: identity,
        coordinates,
        provider: coordinate("provider", "native_fitted_gaussian"),
        source: ProviderSource::Native { mechanism_version: identity },
        reading: model.reading(),
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence,
    })
    .map_err(|error| invalid(error.to_string()))?;
    for invariance in &spec.invariances {
        declaration = declaration.with_obligation(ObligationRef::new(
            coordinate("invariance", &invariance.assumption_id),
            "mechanism_invariance",
        ));
    }
    Ok(declaration)
}

fn law(
    mean: &[f64],
    covariance: &[f64],
    declaration: LawDeclaration,
    origin: OperationOrigin,
) -> Result<DeclaredLaw, NowcastRefusal> {
    let law = GaussianLaw::new(mean.to_vec(), covariance, NormalityBasis::DeclaredModelLaw)
        .map_err(|error| invalid(error.to_string()))?;
    DeclaredLaw::new(ResultLaw::Gaussian(law), declaration, origin)
        .map_err(|error| invalid(error.to_string()))
}

fn reserve_work(width: usize, ctx: &ExecutionContext) -> Result<(), NowcastRefusal> {
    if ctx.cancellation.is_cancelled() {
        return Err(refusal(
            antecedent_core::reason_code!("cancelled_no_claim"),
            details::CANCELLED,
            "Gaussian law evaluation cancelled",
        ));
    }
    if (width as u64).saturating_pow(3) > ctx.composition_work_limit() {
        return Err(refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            "Gaussian law exceeds the composition work limit",
        ));
    }
    Ok(())
}

fn model_refusal(error: antecedent_model::compose::CompositionError) -> NowcastRefusal {
    NowcastRefusal { refusals: model_error(error).refusals }
}

#[cfg(test)]
mod diagram_identity_tests {
    use super::*;
    use antecedent_model::compose::SelectionNodeDeclaration;
    use std::collections::BTreeMap;

    #[test]
    fn fa7_selection_diagram_nested_multisets() {
        let mut cases = Vec::new();
        for mask in 0..64 {
            let mut a = SelectionNodeDeclaration {
                name: "A".into(),
                points_into: vec!["x".into(), "y".into()],
            };
            if mask & 1 != 0 {
                a.points_into.reverse();
            }
            if mask & 2 != 0 {
                a.points_into.push("x".into());
            }
            let b = SelectionNodeDeclaration { name: "B".into(), points_into: vec!["z".into()] };
            let mut nodes = vec![a, b];
            if mask & 4 != 0 {
                nodes.push(nodes[0].clone());
            }
            if mask & 8 != 0 {
                nodes.reverse();
            }
            if mask & 16 != 0 {
                nodes[0].name = "C".into();
            }
            let mut diagram = SelectionDiagramDeclaration {
                source_population: "s".into(),
                target_population: "t".into(),
                selection_nodes: nodes,
            };
            if mask & 32 != 0 {
                std::mem::swap(&mut diagram.source_population, &mut diagram.target_population);
            }
            let mut key = BTreeMap::new();
            for node in &diagram.selection_nodes {
                let mut counts = BTreeMap::new();
                for v in &node.points_into {
                    *counts.entry(v.clone()).or_insert(0) += 1;
                }
                *key.entry((node.name.clone(), counts)).or_insert(0) += 1;
            }
            cases.push(((diagram.source_population.clone(), key), diagram_digest(&diagram)));
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }
}
