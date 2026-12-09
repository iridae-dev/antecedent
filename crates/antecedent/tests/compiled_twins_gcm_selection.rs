//! The compiled `GcmMechanismSelection` route fits what the deprecated direct fit fits.
//!
//! `Study::compile_gcm_mechanism_selection` binds the graph, the registry and the selection
//! options to the mechanism-selection unit and fits through the same kernel function as
//! `fit_gcm_polled`, so the selected family, score and candidate list agree.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the deprecated direct fit is the path under comparison")]

use std::sync::Arc;

use antecedent::Study;
use antecedent::gcm::{MechanismFamily, MechanismRegistry, SelectionOptions, fit_gcm_polled};
use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint, SmallRoleSet, StreamDomain,
    ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;

const ROWS: usize = 30;

fn constant_column() -> TabularData {
    column_of(2.5)
}

fn column_of(value: f64) -> TabularData {
    let mut builder = CausalSchemaBuilder::new();
    builder
        .add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    let validity = ValidityBitmap::all_valid(ROWS);
    let column = OwnedColumn::Float64(
        Float64Column::new(VariableId::from_raw(0), Arc::from(vec![value; ROWS]), validity)
            .unwrap(),
    );
    TabularData::new(
        OwnedColumnarStorage::try_new(builder.build().unwrap(), vec![column], None, None).unwrap(),
    )
}

#[test]
fn the_compiled_selection_equals_the_direct_fit_and_binds_the_declared_registry() {
    let ctx = ExecutionContext::for_tests(3);
    let data = constant_column();
    let compiled =
        Study::compile_gcm_mechanism_selection(Dag::with_variables(1), &data, None, &ctx).unwrap();
    let fitted = compiled.fit(&ctx).unwrap();
    let direct = fit_gcm_polled(Dag::with_variables(1), &data, None, &ctx).unwrap();
    assert_eq!(fitted.assignments.len(), direct.assignments.len());
    let (got, want) = (&fitted.assignments[0], &direct.assignments[0]);
    assert_eq!(got.selected, want.selected);
    assert_eq!(got.selected, MechanismFamily::Discrete);
    assert_eq!(got.candidates.len(), want.candidates.len());
    for (a, b) in got.candidates.iter().zip(want.candidates.iter()) {
        assert_eq!(a.family, b.family);
        assert!((a.score - b.score).abs() < 1e-12);
    }
    // A declared registry and options are a different program from the defaults.
    let registry = MechanismRegistry::standard();
    let options = SelectionOptions::default();
    let declared = Study::compile_gcm_mechanism_selection(
        Dag::with_variables(1),
        &data,
        Some((&registry, &options)),
        &ctx,
    )
    .unwrap();
    assert_ne!(compiled.lowered().identity(), declared.lowered().identity());
    // The rows the selection reads are part of the program.
    let other = column_of(3.5);
    let on_other =
        Study::compile_gcm_mechanism_selection(Dag::with_variables(1), &other, None, &ctx).unwrap();
    assert_ne!(compiled.lowered().identity(), on_other.lowered().identity());
    // Compiling twice from the same declaration is the same program.
    let again =
        Study::compile_gcm_mechanism_selection(Dag::with_variables(1), &data, None, &ctx).unwrap();
    assert_eq!(compiled.lowered().identity(), again.lowered().identity());
}

/// A three-node chain whose columns all vary: a Gaussian root, a nonlinear child and a child of
/// both, so every node has a non-trivial candidate score.
fn chain_table(rows: usize) -> TabularData {
    let mut rng = ExecutionContext::for_tests(7).rng.stream_for(StreamDomain::Test, 0x5e1);
    let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
    for _ in 0..rows {
        let ai = standard_normal(&mut rng);
        let bi = 0.8 * ai + 0.3 * ai * ai + 0.5 * standard_normal(&mut rng);
        let ci = 0.6 * ai - 0.7 * bi + 0.4 * standard_normal(&mut rng);
        a.push(ai);
        b.push(bi);
        c.push(ci);
    }
    TabularData::from_f64_columns([("a", a.as_slice()), ("b", b.as_slice()), ("c", c.as_slice())])
        .unwrap()
}

fn chain_graph() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(0, 1), (1, 2), (0, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

#[test]
fn the_compiled_selection_equals_the_direct_fit_on_a_multi_node_varying_table() {
    let ctx = ExecutionContext::for_tests(3);
    let data = chain_table(240);
    let compiled =
        Study::compile_gcm_mechanism_selection(chain_graph(), &data, None, &ctx).unwrap();
    let fitted = compiled.fit(&ctx).unwrap();
    let direct = fit_gcm_polled(chain_graph(), &data, None, &ctx).unwrap();
    assert_eq!(fitted.assignments.len(), 3);
    assert_eq!(fitted.assignments.len(), direct.assignments.len());
    for (got, want) in fitted.assignments.iter().zip(&direct.assignments) {
        assert_eq!(got.selected, want.selected);
        assert_eq!(got.candidates.len(), want.candidates.len());
        assert!(!got.candidates.is_empty());
        for (a, b) in got.candidates.iter().zip(want.candidates.iter()) {
            assert_eq!(a.family, b.family);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
    }
    // The candidate scores differ across nodes, so the comparison is not of equal constants.
    let scores = |index: usize| -> Vec<u64> {
        fitted.assignments[index].candidates.iter().map(|c| c.score.to_bits()).collect()
    };
    assert_ne!(scores(0), scores(2));
}
