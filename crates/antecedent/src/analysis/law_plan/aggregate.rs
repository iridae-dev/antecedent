//! Linear aggregates of declared law columns.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution::AdmissionError;
use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest, reason_details};
use antecedent_model::aggregate::{AggregateOperator, RowKind, RowSpec};
use antecedent_stats::result_law::{
    ColumnCoordinate, Coordinates, DeclaredLaw, OperationOrigin, TableOperation, VariableRole,
};

use super::{NowcastRefusal, admit_operation, details, invalid, refusal};
use crate::analysis::nowcast::StructureRow;

pub(super) fn compile(
    input: &[String],
    rows: &[StructureRow],
) -> Result<AggregateOperator, NowcastRefusal> {
    let rows = rows
        .iter()
        .map(|row| {
            let terms =
                row.terms
                    .iter()
                    .map(|term| {
                        let col = input.iter().position(|name| *name == term.bottom).ok_or_else(
                            || invalid(format!("unknown aggregate input {}", term.bottom)),
                        )?;
                        Ok::<_, NowcastRefusal>((col, term.weight))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            Ok(RowSpec::new(&row.name, RowKind::Weighted, terms))
        })
        .collect::<Result<Vec<_>, NowcastRefusal>>()?;
    AggregateOperator::from_rows(input.len(), rows).map_err(|error| invalid(error.to_string()))
}

pub(super) fn execute(
    operator: &AggregateOperator,
    base: &DeclaredLaw,
    ctx: &ExecutionContext,
) -> Result<DeclaredLaw, NowcastRefusal> {
    admit_operation(TableOperation::Aggregate, base)?;
    let source_coordinates = base.declaration().coordinates();
    let mut population_regime = None;
    let columns = operator
        .names()
        .iter()
        .enumerate()
        .map(|(row, name)| {
            let mut terms = operator.row(row);
            let (first, _) = terms.next().ok_or_else(|| invalid("empty aggregate row"))?;
            let first = source_coordinates
                .column(first)
                .ok_or_else(|| invalid("missing aggregate coordinate"))?;
            let mut quantity = *first.quantity();
            let scope = (quantity.population, quantity.regime);
            if *population_regime.get_or_insert(scope) != scope {
                return Err(coordinates_refused(name));
            }
            for (index, _) in terms {
                let term = source_coordinates
                    .column(index)
                    .ok_or_else(|| invalid("missing aggregate coordinate"))?;
                let coordinate = term.quantity();
                if (coordinate.population, coordinate.regime) != scope
                    || coordinate.units != quantity.units
                    || coordinate.horizon != quantity.horizon
                    || term.transform() != first.transform()
                    || term.conditioning() != first.conditioning()
                {
                    return Err(coordinates_refused(name));
                }
            }
            let mut functional = CanonicalWriter::new("antecedent.law_plan.aggregate.row.v1");
            functional.bytes(operator.identity().as_bytes()).word(row as u64);
            quantity.functional = SemanticDigest::from_bytes(functional.finish());
            let mut result = ColumnCoordinate::new(quantity)
                .with_variable(name)
                .with_role(VariableRole::Aggregate);
            if let Some(transform) = first.transform() {
                result = result.with_transform(*transform);
            }
            for &event in first.conditioning() {
                result = result.with_conditioning(event);
            }
            Ok(result)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let n_input = operator.n_inputs() as u64;
    let n_output = operator.n_rows() as u64;
    let work = n_input.saturating_mul(n_output).saturating_mul(base.law().as_draws().map_or_else(
        || n_input.saturating_add(n_output),
        |draws| (draws.values().len() / draws.dimension()) as u64,
    ));
    if work > ctx.composition_work_limit() {
        return Err(refusal(
            antecedent_core::reason_code!("execution_resource_limit"),
            details::RESOURCE_LIMIT,
            "linear aggregation exceeds the composition work limit",
        ));
    }
    let _lease =
        ctx.acquire_admission_product(0, n_input.saturating_mul(n_output), 8).map_err(|error| {
            match error {
                AdmissionError::Cancelled => refusal(
                    antecedent_core::reason_code!("cancelled_no_claim"),
                    details::CANCELLED,
                    error.to_string(),
                ),
                _ => refusal(
                    antecedent_core::reason_code!("execution_resource_limit"),
                    details::RESOURCE_LIMIT,
                    error.to_string(),
                ),
            }
        })?;
    let data = base
        .law()
        .linear_map(&operator.dense(), operator.n_rows(), None, ctx)
        .map_err(|error| invalid(error.to_string()))?;
    let declaration = antecedent_stats::result_law::LawDeclaration::derived(
        (base.declaration(), &base.identity()),
        &[],
        &operator.identity(),
        &[],
    )
    .with_coordinates(Coordinates::per_column(columns).map_err(|error| invalid(error.to_string()))?)
    .map_err(|error| invalid(error.to_string()))?;
    DeclaredLaw::new(data, declaration, OperationOrigin::Form)
        .map_err(|error| invalid(error.to_string()))
}

fn coordinates_refused(row: &str) -> NowcastRefusal {
    refusal(
        antecedent_core::reason_code!("quantity_semantics_mismatch"),
        reason_details::law_plan::MIXED_UNITS_OR_PARTITION,
        format!(
            "aggregate {row} requires a common population, regime, clock and compatible units, scale and conditioning"
        ),
    )
}
