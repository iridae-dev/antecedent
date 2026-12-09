//! Fuzz the mechanism-family selection and the staged temporal executor. The first byte picks
//! one entry; the rest is decoded (never failing) into a small graph, table and per-node
//! constraints for the registry, or into a temporal graph, mechanism fit, factual histories and
//! two action histories for the executor, and every call accepts the input or returns its typed
//! refusal.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_counterfactual::selective::TemporalExecutor;
use antecedent_counterfactual::temporal_cross_world::{
    FactualUnitHistory, HistoryId, NamedActionHistory, NodeMechanism, SnapshotId,
    TemporalCounterfactualSpec, TemporalGraph, TemporalMechanismFit, TemporalNode, UnitId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::{
    CompiledCausalModel, MechanismFamily, MechanismRegistry, NodeFamilyConstraint,
    SelectionOptions, SelectionPolicy,
};
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes whose reads never fail.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.byte()) / 255.0
    }

    /// A value in a modest range with frequent non-finite, zero and negative values.
    fn wild(&mut self) -> f64 {
        match self.byte() % 12 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -1.0,
            5 => 1e300,
            6 => f64::MIN_POSITIVE,
            _ => f64::from(self.byte()) / 16.0 - 2.0,
        }
    }

    /// A value in `[-4, 4]`, wild only rarely.
    fn value(&mut self) -> f64 {
        if self.byte().is_multiple_of(40) { self.wild() } else { self.unit() * 8.0 - 4.0 }
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }
}

fn family(r: &mut Reader) -> MechanismFamily {
    match r.byte() % 4 {
        0 => MechanismFamily::LinearGaussian,
        1 => MechanismFamily::Constant,
        2 => MechanismFamily::Discrete,
        _ => MechanismFamily::LinearInteractions,
    }
}

fn mechanism_selection(r: &mut Reader) {
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let variables = 1 + r.count(3);
    let rows = r.count(40);
    let mut dag = Dag::with_variables(variables as u32);
    for _ in 0..r.count(2 * variables) {
        let from = DenseNodeId::from_raw(u32::from(r.byte()) % variables as u32);
        let to = DenseNodeId::from_raw(u32::from(r.byte()) % variables as u32);
        let _ = dag.insert_directed(from, to);
    }
    let Ok(model) = CompiledCausalModel::compile(dag) else {
        return;
    };
    let columns: Vec<Vec<f64>> = (0..variables)
        .map(|_| {
            let discrete = r.flag();
            (0..rows).map(|_| if discrete { f64::from(r.byte() % 3) } else { r.value() }).collect()
        })
        .collect();
    let named: Vec<(String, &[f64])> =
        columns.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())).collect();
    let Ok(data) = TabularData::from_f64_columns(named.iter().map(|(n, c)| (n.as_str(), *c)))
    else {
        return;
    };
    let constraints = (0..r.count(2))
        .map(|_| {
            let variable = VariableId::from_raw(u32::from(r.byte()) % (variables as u32 + 1));
            let constraint = NodeFamilyConstraint {
                allowed: if r.flag() {
                    Some(Arc::<[MechanismFamily]>::from(vec![family(r), family(r)]))
                } else {
                    None
                },
                excluded: Arc::<[MechanismFamily]>::from(vec![family(r)]),
                required: if r.flag() { Some(family(r)) } else { None },
            };
            (variable, constraint)
        })
        .collect();
    let options = SelectionOptions { constraints, ..SelectionOptions::default() };
    let policy = if r.flag() {
        SelectionPolicy::BestScore
    } else {
        SelectionPolicy::RequireFamily(family(r))
    };
    let registry = match r.byte() % 3 {
        0 => MechanismRegistry::default(),
        1 => MechanismRegistry::with_nonlinear_families(),
        _ => MechanismRegistry::with_heterogeneity_families(),
    };
    let _ = registry.assign_and_fit_with_in(&model, &data, policy, &options, &ctx);
}

fn node_of(r: &mut Reader) -> TemporalNode {
    TemporalNode::ALL[usize::from(r.byte()) % TemporalNode::ALL.len()]
}

fn mechanism(r: &mut Reader, node: TemporalNode, parents: &[TemporalNode]) -> NodeMechanism {
    NodeMechanism {
        node,
        intercept: r.value(),
        parent_coefficients: parents.iter().map(|p| (*p, r.value())).collect(),
        noise_halfwidth: if r.flag() { Some(r.value().abs()) } else { None },
    }
}

fn history(r: &mut Reader, name: &str, units: &[UnitId]) -> NamedActionHistory {
    let times = if r.byte().is_multiple_of(16) { [u32::from(r.byte()), 1] } else { [0, 1] };
    NamedActionHistory {
        name: name.to_owned(),
        times,
        actions: [f64::from(r.byte() % 2), f64::from(r.byte() % 2)],
        units: units.to_vec(),
    }
}

fn temporal_execution(r: &mut Reader) {
    use TemporalNode::{Action0, Action1, Covariate0, Covariate1, Outcome};
    let ctx = ExecutionContext::production_default(u64::from(r.byte()));
    let mut edges = vec![
        (Covariate0, Covariate1),
        (Action0, Covariate1),
        (Covariate0, Outcome),
        (Action0, Outcome),
        (Covariate1, Outcome),
        (Action1, Outcome),
    ];
    if r.flag() {
        edges.pop();
    }
    if r.byte().is_multiple_of(8) {
        edges.push((node_of(r), node_of(r)));
    }
    let graph = TemporalGraph {
        horizon: if r.byte().is_multiple_of(16) { r.count(4) } else { 2 },
        edges,
        latent_confounding: r.byte().is_multiple_of(32),
    };
    let mut mechanisms = vec![
        mechanism(r, Covariate0, &[]),
        mechanism(r, Covariate1, &[Covariate0, Action0]),
        mechanism(r, Outcome, &[Covariate0, Action0, Covariate1, Action1]),
    ];
    if r.byte().is_multiple_of(16) {
        mechanisms.pop();
    }
    let fit = TemporalMechanismFit { fit_id: "fit".to_owned(), mechanisms };
    let unit_count = r.count(4);
    let units: Vec<UnitId> = (0..unit_count).map(|i| UnitId::new(format!("unit-{i}"))).collect();
    let factual: Vec<FactualUnitHistory> = units
        .iter()
        .map(|unit| FactualUnitHistory {
            unit: unit.clone(),
            history: HistoryId::new(format!("hist-{}", unit.as_str())),
            times: [0, 1],
            values: [
                r.value(),
                f64::from(r.byte() % 2),
                r.value(),
                f64::from(r.byte() % 2),
                r.value(),
            ],
        })
        .collect();
    let spec = TemporalCounterfactualSpec {
        graph,
        fit,
        snapshot: SnapshotId::new("snapshot"),
        factual,
        plus: history(r, "plus", &units),
        minus: history(r, "minus", &units),
    };
    let mut executor = if r.flag() {
        TemporalExecutor::new()
    } else {
        TemporalExecutor::with_max_retained(r.count(2))
    };
    // The second run reuses a retained abduction when the first one succeeded.
    let _ = executor.execute(&spec, &ctx);
    let _ = executor.execute(&spec, &ctx);
}

fuzz_target!(|data: &[u8]| {
    let Some((&pick, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    if pick.is_multiple_of(2) {
        mechanism_selection(&mut r);
    } else {
        temporal_execution(&mut r);
    }
});
