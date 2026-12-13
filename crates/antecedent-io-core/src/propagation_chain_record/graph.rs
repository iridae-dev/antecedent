//! Lowering from the retained scalar chain format to an executable graph.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_stats::result_law::{Basis, LawFacets, Subject};

use super::{
    ChainPlan, Error, ExecutionContext, LawMeaning, PROPAGATION_CHAIN_JOINT_LAW_VERSION,
    PROPAGATION_CHAIN_LAW_VERSION, PropagationChainLimits, PropagationChainRecordWire,
    Representation, StageSpec, law_record, malformed, parse, stage_op,
};

/// What a legacy chain tag states on its own. A reading must come from the originating
/// declaration. The sampling tag also covers bootstrap draws, so it leaves the basis open.
#[doc(hidden)]
#[must_use]
pub const fn chain_law_facets(meaning: LawMeaning) -> LawFacets {
    let (subject, basis) = match meaning {
        LawMeaning::Posterior => (None, Some(Basis::Posterior)),
        LawMeaning::Predictive => (None, Some(Basis::Predictive)),
        LawMeaning::Innovation => (Some(Subject::Disturbance), Some(Basis::Innovation)),
        _ => (None, None),
    };
    LawFacets { subject, basis, reading: None }
}

/// A graph's node names and their slots in declaration order.
#[doc(hidden)]
pub struct GraphSlots<'a>(BTreeMap<&'a str, usize>);

impl<'a> GraphSlots<'a> {
    /// Index the names once.
    ///
    /// # Errors
    /// The empty or repeated name.
    pub fn new(names: impl IntoIterator<Item = &'a str>) -> Result<Self, &'a str> {
        let mut slots = BTreeMap::new();
        for (index, name) in names.into_iter().enumerate() {
            if name.trim().is_empty() || slots.insert(name, index).is_some() {
                return Err(name);
            }
        }
        Ok(Self(slots))
    }

    /// The position of a node in the declaration.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<usize> {
        self.0.get(name).copied()
    }
}

/// A checked program in source and topological stage order. Inputs in each stage
/// refer to slots in that order. The format decoder is the only code that interprets
/// wire operator spellings, source carriers, output names and reference bits.
#[derive(Clone, Debug)]
pub(super) struct ChainGraph {
    pub(super) plan: ChainPlan,
    pub(super) sources: Vec<Representation>,
    pub(super) stages: Vec<StageSpec>,
    pub(super) decision_references: Vec<Option<f64>>,
    pub(super) output: usize,
    pub(super) retain_draws: bool,
    pub(super) joint_outputs: Option<Vec<usize>>,
}

impl ChainGraph {
    pub(super) fn lower(
        record: &PropagationChainRecordWire,
        limits: &PropagationChainLimits,
    ) -> Result<Self, Error> {
        let plan = record.plan_within(limits)?;
        let positions = GraphSlots::new(
            record
                .sources
                .iter()
                .map(|source| source.id.as_str())
                .chain(plan.stages.iter().map(|stage| stage.id.as_str())),
        )
        .map_err(|id| malformed(format!("invalid graph node {id}")))?;
        let sources = record
            .sources
            .iter()
            .map(|source| {
                parse(
                    Representation::from_name(&source.representation),
                    "representation",
                    &source.representation,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let stages = record
            .stages
            .iter()
            .map(|stage| {
                let inputs = stage
                    .inputs
                    .iter()
                    .map(|id| {
                        positions.get(id).ok_or_else(|| {
                            malformed(format!("stage `{}` reads unknown `{id}`", stage.id))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(StageSpec { inputs, op: stage_op(&stage.op)? })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let output_stage = |id: &str| {
            positions
                .get(id)
                .and_then(|slot| slot.checked_sub(sources.len()))
                .ok_or_else(|| malformed(format!("output `{id}` is not a stage")))
        };
        let output = output_stage(&plan.output)?;
        let retain_draws = matches!(
            record.version,
            PROPAGATION_CHAIN_LAW_VERSION | PROPAGATION_CHAIN_JOINT_LAW_VERSION
        ) && law_record(plan.reading.as_str());
        let joint_outputs = if record.version == PROPAGATION_CHAIN_JOINT_LAW_VERSION {
            Some(
                record
                    .joint_outputs
                    .iter()
                    .map(|output| output_stage(&output.stage))
                    .collect::<Result<_, _>>()?,
            )
        } else {
            None
        };
        let decision_references = record
            .stages
            .iter()
            .map(|stage| stage.decision_reference.map(f64::from_bits))
            .collect();
        Ok(Self { plan, sources, stages, decision_references, output, retain_draws, joint_outputs })
    }
}

/// A checked graph bound to the legacy declaration that is sealed after it runs.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct PreparedChainRecord {
    draft: Arc<PropagationChainRecordWire>,
    graph: ChainGraph,
}

impl PreparedChainRecord {
    /// Validate and lower a concrete chain without evaluating its stages.
    ///
    /// # Errors
    /// A deferred, malformed or unsupported declaration.
    pub fn compile(mut draft: PropagationChainRecordWire) -> Result<Self, Error> {
        draft.refuse_deferred("sealed")?;
        draft.set_record_format();
        let graph = ChainGraph::lower(&draft, &PropagationChainLimits::default())?;
        Ok(Self { draft: Arc::new(draft), graph })
    }

    /// The format declaration bound to this graph.
    #[must_use]
    pub const fn draft(&self) -> &Arc<PropagationChainRecordWire> {
        &self.draft
    }

    /// The checked stages and dependence information used by the compiler.
    #[must_use]
    pub const fn plan(&self) -> &ChainPlan {
        &self.graph.plan
    }

    /// Run the retained graph under the caller's execution scope and seal its original
    /// record format.
    ///
    /// # Errors
    /// Invalid retained values, execution limits, cancellation or an arithmetic refusal.
    pub fn seal(&self, ctx: &ExecutionContext) -> Result<PropagationChainRecordWire, Error> {
        let limits = PropagationChainLimits::default();
        super::check_bounds(&self.draft, &limits)?;
        let executed = self.draft.execute_graph(&self.graph, ctx)?;
        self.draft.as_ref().clone().seal_results(executed, &limits)
    }
}
