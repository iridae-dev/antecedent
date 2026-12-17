//! A relational nuisance learner and the view each fold is allowed to read.
//!
//! The learner declares the tables, relationships and entity identities it may read, and a
//! per-entity time cutoff. Every fold path opens only that view. A held-out label and a column
//! past its entity's cutoff are not in the view, so a read of either is a typed refusal. The fit
//! receipt carries the snapshot and that information scope. A counterfactual names the inputs it
//! changes; the stand-in does not infer any other change.
//!
//! The stand-in is the sum of the readable inputs. It is deterministic and has no model of its own.
//! Prediction of an effect stays with the caller. The fitted object is the receipt and the view,
//! not a portable prediction map.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use antecedent_core::ExecutionContext;

use crate::error::LearnError;

/// A held-out label is not an input of any fold.
pub const HELD_OUT_LABEL: &str = "relational_learner.held_out_label";

/// A column observed after its entity's cutoff is not an input of any fold.
pub const POST_CUTOFF_COLUMN: &str = "relational_learner.post_cutoff_column";

/// One column of one table.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct ColumnRef {
    /// Table that holds the column.
    pub table: String,
    /// Column name.
    pub name: String,
}

impl ColumnRef {
    /// A column of `table`.
    #[must_use]
    pub fn new(table: impl Into<String>, name: impl Into<String>) -> Self {
        Self { table: table.into(), name: name.into() }
    }
}

/// A directed relationship between two tables, by the keys that identify the same entity.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Relationship {
    /// Table that holds the parent key.
    pub parent_table: String,
    /// Parent key column.
    pub parent_key: String,
    /// Table that holds the child key.
    pub child_table: String,
    /// Child key column.
    pub child_key: String,
}

/// The latest time at which one entity's columns may be read.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct EntityCutoff {
    /// Entity identity.
    pub entity: String,
    /// Columns of this entity with a later time are past the cutoff.
    pub cutoff: u64,
}

/// One declared input. `time` and `entity` are set together for a column the cutoff applies to.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationalInput {
    /// Where the column lives.
    pub column: ColumnRef,
    /// Entity the column describes, when a cutoff applies.
    pub entity: Option<String>,
    /// Observation time of the column, when a cutoff applies.
    pub time: Option<u64>,
    /// Stand-in value. The tests use it in place of a fitted model.
    pub value: f64,
}

/// What a relational learner may read, and what it must leave out.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationalDeclaration {
    /// Tables the learner may join.
    pub tables: Vec<String>,
    /// Relationships between those tables.
    pub relationships: Vec<Relationship>,
    /// Entity identities and their time cutoffs.
    pub cutoffs: Vec<EntityCutoff>,
    /// Inputs the learner may read, before the cutoff is applied.
    pub inputs: Vec<RelationalInput>,
    /// The held-out label. It is never an input.
    pub label: ColumnRef,
}

/// The snapshot and the columns a fold was allowed to see.
#[derive(Clone, Debug, PartialEq)]
pub struct InformationScope {
    /// Identity of the snapshot the fold read.
    pub snapshot: String,
    /// Tables named by the declaration, in declaration order.
    pub tables: Vec<String>,
    /// Relationships named by the declaration, in declaration order.
    pub relationships: Vec<Relationship>,
    /// Per-entity cutoffs, in declaration order.
    pub cutoffs: Vec<EntityCutoff>,
    /// Columns the fold can read, sorted.
    pub readable: Vec<ColumnRef>,
    /// Columns the fold cannot read, sorted. The label is first among equals by column order.
    pub excluded: Vec<ColumnRef>,
}

/// The fit receipt of one relational fold.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationalReceipt {
    /// Snapshot the fold was opened on.
    pub snapshot: String,
    /// What that fold was allowed to know.
    pub scope: InformationScope,
    /// Which fold path opened the view.
    pub path: FoldPath,
}

/// How a fold is built. Each path opens the same view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FoldPath {
    /// Folds assigned by the cross-fit shuffle.
    CrossFit,
    /// Folds supplied by the caller.
    Assigned,
    /// Folds supplied by the caller, fit with row weights.
    Weighted,
    /// A row selection inside a fold.
    Selected,
}

impl FoldPath {
    /// Every path that builds a fold view.
    #[must_use]
    pub const fn all() -> [Self; 4] {
        [Self::CrossFit, Self::Assigned, Self::Weighted, Self::Selected]
    }
}

/// One fold's view and the stand-in fit.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationalFold {
    receipt: RelationalReceipt,
    values: BTreeMap<ColumnRef, f64>,
    label: ColumnRef,
    post_cutoff: BTreeSet<ColumnRef>,
}

impl RelationalFold {
    /// The receipt, including the snapshot and the information scope.
    #[must_use]
    pub const fn receipt(&self) -> &RelationalReceipt {
        &self.receipt
    }

    /// Read one column of this fold.
    ///
    /// # Errors
    ///
    /// [`LearnError::Unsupported`] with [`HELD_OUT_LABEL`] or [`POST_CUTOFF_COLUMN`] when the
    /// column is outside the view, and [`LearnError::Shape`] when the declaration does not name it.
    pub fn column(&self, table: &str, name: &str) -> Result<f64, LearnError> {
        let column = ColumnRef::new(table, name);
        if let Some(value) = self.values.get(&column) {
            return Ok(*value);
        }
        if column == self.label {
            return Err(LearnError::Unsupported { message: HELD_OUT_LABEL });
        }
        if self.post_cutoff.contains(&column) {
            return Err(LearnError::Unsupported { message: POST_CUTOFF_COLUMN });
        }
        Err(LearnError::Shape { message: "the declaration does not name this column" })
    }

    /// The stand-in prediction after applying the named input changes and no others.
    ///
    /// # Errors
    ///
    /// The same refusals as [`Self::column`] when a named change is not a readable input, and
    /// [`LearnError::Cancelled`] when the context is cancelled.
    pub fn counterfactual(
        &self,
        changes: &[(ColumnRef, f64)],
        ctx: &ExecutionContext,
    ) -> Result<f64, LearnError> {
        if ctx.cancellation.is_cancelled() {
            return Err(LearnError::Cancelled);
        }
        let mut values = self.values.clone();
        for (column, value) in changes {
            if !values.contains_key(column) {
                return self.column(&column.table, &column.name).map(|_| 0.0);
            }
            values.insert(column.clone(), *value);
        }
        Ok(values.values().sum::<f64>())
    }
}

/// Open the view for `path` on `snapshot`.
///
/// # Errors
///
/// [`LearnError::Cancelled`] when the context is cancelled, and [`LearnError::Shape`] when an
/// input's time and entity are not declared together, name an unknown entity,
/// a column or cutoff is ambiguous, or a reference falls outside the declared tables.
pub fn open_fold(
    declaration: &RelationalDeclaration,
    snapshot: &str,
    path: FoldPath,
    ctx: &ExecutionContext,
) -> Result<RelationalFold, LearnError> {
    if ctx.cancellation.is_cancelled() {
        return Err(LearnError::Cancelled);
    }
    let tables: BTreeSet<_> = declaration.tables.iter().collect();
    if !tables.contains(&declaration.label.table)
        || declaration
            .relationships
            .iter()
            .any(|link| !tables.contains(&link.parent_table) || !tables.contains(&link.child_table))
    {
        return Err(LearnError::Shape {
            message: "the label or relationship names an undeclared table",
        });
    }
    let mut cutoffs = BTreeMap::new();
    for cutoff in &declaration.cutoffs {
        if cutoffs.insert(cutoff.entity.as_str(), cutoff.cutoff).is_some() {
            return Err(LearnError::Shape { message: "an entity has more than one cutoff" });
        }
    }
    let mut seen = BTreeSet::new();
    let mut values = BTreeMap::new();
    let mut excluded = BTreeSet::from([declaration.label.clone()]);
    let mut post_cutoff = BTreeSet::new();
    for input in &declaration.inputs {
        if !tables.contains(&input.column.table) {
            return Err(LearnError::Shape { message: "an input names an undeclared table" });
        }
        if !seen.insert(&input.column) {
            return Err(LearnError::Shape { message: "a column is declared more than once" });
        }
        let late = match (input.entity.as_deref(), input.time) {
            (None, None) => false,
            (Some(entity), Some(time)) => {
                let cutoff = cutoffs.get(entity).ok_or(LearnError::Shape {
                    message: "a timed column names an entity the declaration does not list",
                })?;
                time > *cutoff
            }
            _ => {
                return Err(LearnError::Shape {
                    message: "a column's entity and time are declared together",
                });
            }
        };
        // Validate even a listed label's metadata, but never admit its value.
        if input.column == declaration.label {
            continue;
        }
        if late {
            excluded.insert(input.column.clone());
            post_cutoff.insert(input.column.clone());
        } else {
            values.insert(input.column.clone(), input.value);
        }
    }
    let scope = InformationScope {
        snapshot: snapshot.to_owned(),
        tables: declaration.tables.clone(),
        relationships: declaration.relationships.clone(),
        cutoffs: declaration.cutoffs.clone(),
        readable: values.keys().cloned().collect(),
        excluded: excluded.into_iter().collect(),
    };
    Ok(RelationalFold {
        receipt: RelationalReceipt { snapshot: snapshot.to_owned(), scope, path },
        values,
        label: declaration.label.clone(),
        post_cutoff,
    })
}

/// The cross-fit fold path.
///
/// # Errors
///
/// As [`open_fold`].
pub fn cross_fit_fold(
    declaration: &RelationalDeclaration,
    snapshot: &str,
    ctx: &ExecutionContext,
) -> Result<RelationalFold, LearnError> {
    open_fold(declaration, snapshot, FoldPath::CrossFit, ctx)
}

/// The caller-assigned fold path.
///
/// # Errors
///
/// As [`open_fold`].
pub fn assigned_fold(
    declaration: &RelationalDeclaration,
    snapshot: &str,
    ctx: &ExecutionContext,
) -> Result<RelationalFold, LearnError> {
    open_fold(declaration, snapshot, FoldPath::Assigned, ctx)
}

/// The weighted fold path.
///
/// # Errors
///
/// As [`open_fold`].
pub fn weighted_fold(
    declaration: &RelationalDeclaration,
    snapshot: &str,
    ctx: &ExecutionContext,
) -> Result<RelationalFold, LearnError> {
    open_fold(declaration, snapshot, FoldPath::Weighted, ctx)
}

/// The selected-row fold path.
///
/// # Errors
///
/// As [`open_fold`].
pub fn selected_fold(
    declaration: &RelationalDeclaration,
    snapshot: &str,
    ctx: &ExecutionContext,
) -> Result<RelationalFold, LearnError> {
    open_fold(declaration, snapshot, FoldPath::Selected, ctx)
}

/// Open `path`.
///
/// # Errors
///
/// As [`open_fold`].
pub fn fold_on_path(
    declaration: &RelationalDeclaration,
    snapshot: &str,
    path: FoldPath,
    ctx: &ExecutionContext,
) -> Result<RelationalFold, LearnError> {
    match path {
        FoldPath::CrossFit => cross_fit_fold(declaration, snapshot, ctx),
        FoldPath::Assigned => assigned_fold(declaration, snapshot, ctx),
        FoldPath::Weighted => weighted_fold(declaration, snapshot, ctx),
        FoldPath::Selected => selected_fold(declaration, snapshot, ctx),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::error::LearnError;

    fn declaration() -> RelationalDeclaration {
        RelationalDeclaration {
            tables: vec!["visits".into(), "labs".into()],
            relationships: vec![Relationship {
                parent_table: "visits".into(),
                parent_key: "entity".into(),
                child_table: "labs".into(),
                child_key: "entity".into(),
            }],
            cutoffs: vec![EntityCutoff { entity: "patient".into(), cutoff: 10 }],
            inputs: vec![
                RelationalInput {
                    column: ColumnRef::new("visits", "age"),
                    entity: None,
                    time: None,
                    value: 2.0,
                },
                RelationalInput {
                    column: ColumnRef::new("labs", "marker"),
                    entity: Some("patient".into()),
                    time: Some(10),
                    value: 3.0,
                },
                RelationalInput {
                    column: ColumnRef::new("labs", "later"),
                    entity: Some("patient".into()),
                    time: Some(11),
                    value: 9.0,
                },
            ],
            label: ColumnRef::new("visits", "outcome"),
        }
    }

    #[test]
    fn every_fold_excludes_listed_labels_and_refuses_ambiguous_column_or_cutoff_bindings() {
        let ctx = ExecutionContext::for_tests(1);
        for path in FoldPath::all() {
            let mut input = declaration();
            input.inputs.push(RelationalInput {
                column: input.label.clone(),
                entity: None,
                time: None,
                value: 100.0,
            });
            let fold = fold_on_path(&input, "snap-1", path, &ctx).unwrap();
            assert_eq!(
                fold.column("visits", "outcome"),
                Err(LearnError::Unsupported { message: HELD_OUT_LABEL }),
                "relational_label_exclusion"
            );
            assert!(!fold.receipt().scope.readable.contains(&input.label));
            assert!(fold.receipt().scope.excluded.contains(&input.label));
            assert_eq!(fold.counterfactual(&[], &ctx).unwrap().to_bits(), 5.0_f64.to_bits());
            assert_eq!(
                fold.counterfactual(&[(input.label.clone(), 5.0)], &ctx),
                Err(LearnError::Unsupported { message: HELD_OUT_LABEL })
            );

            let mut foreign = declaration();
            foreign.inputs[0].column.table = "foreign".into();
            assert_eq!(
                fold_on_path(&foreign, "snap-1", path, &ctx).err(),
                Some(LearnError::Shape { message: "an input names an undeclared table" }),
                "relational_input_scope"
            );
            let mut foreign = declaration();
            foreign.relationships[0].child_table = "foreign".into();
            assert_eq!(
                fold_on_path(&foreign, "snap-1", path, &ctx).err(),
                Some(LearnError::Shape {
                    message: "the label or relationship names an undeclared table"
                })
            );

            let mut duplicate = declaration();
            let later = duplicate.inputs[2].clone();
            duplicate.inputs.push(RelationalInput { time: Some(9), value: 4.0, ..later });
            for reverse in [false, true] {
                if reverse {
                    duplicate.inputs.reverse();
                }
                assert_eq!(
                    fold_on_path(&duplicate, "snap-1", path, &ctx).err(),
                    Some(LearnError::Shape { message: "a column is declared more than once" })
                );
            }
            let mut conflicting = declaration();
            conflicting.cutoffs.push(EntityCutoff { entity: "patient".into(), cutoff: 20 });
            for reverse in [false, true] {
                if reverse {
                    conflicting.cutoffs.reverse();
                }
                assert_eq!(
                    fold_on_path(&conflicting, "snap-1", path, &ctx).err(),
                    Some(LearnError::Shape { message: "an entity has more than one cutoff" })
                );
            }
        }
    }

    #[test]
    fn every_fold_path_refuses_a_held_out_label_and_a_post_cutoff_column() {
        let declaration = declaration();
        let ctx = ExecutionContext::for_tests(1);
        for path in FoldPath::all() {
            let fold = fold_on_path(&declaration, "snap-1", path, &ctx).unwrap();
            assert_eq!(fold.receipt().path, path);
            assert_eq!(fold.receipt().snapshot, "snap-1");
            assert_eq!(fold.receipt().scope.snapshot, "snap-1");
            assert_eq!(fold.receipt().scope.tables, declaration.tables);
            assert!(fold.receipt().scope.excluded.iter().any(|column| column.name == "outcome"));
            assert!(fold.receipt().scope.excluded.iter().any(|column| column.name == "later"));
            assert!(fold.receipt().scope.readable.iter().any(|column| column.name == "age"));
            let label = fold.column("visits", "outcome").unwrap_err();
            assert_eq!(label, LearnError::Unsupported { message: HELD_OUT_LABEL });
            let later = fold.column("labs", "later").unwrap_err();
            assert_eq!(later, LearnError::Unsupported { message: POST_CUTOFF_COLUMN });
            assert_eq!(fold.column("visits", "age").unwrap().to_bits(), 2.0_f64.to_bits());
            let changed =
                fold.counterfactual(&[(ColumnRef::new("visits", "age"), 5.0)], &ctx).unwrap();
            assert_eq!(changed.to_bits(), 8.0_f64.to_bits());
        }
    }
}
