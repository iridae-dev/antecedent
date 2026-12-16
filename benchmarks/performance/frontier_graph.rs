// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::VariableId;
use antecedent_graph::{Cpdag, Dag, DenseNodeId, NodeRef};
mod error {
    #[derive(Debug, thiserror::Error)]
    pub enum DiscoveryError {
        #[error(transparent)]
        Graph(#[from] antecedent_graph::GraphError),
        #[error("{message}")]
        Unsupported { message: &'static str },
        #[error("{0}")]
        Orientation(String),
    }
}
mod selective {
    pub mod work {
        pub fn record_round(_: u32, _: u32) {}
        pub fn record_fixed_point() {}
    }
}
mod discriminating_paths {
    pub type DiscriminatingPathBudget = usize;
}
mod uncovered_paths {
    pub type PdPathBudget = usize;
}
mod indexing {
    pub fn dense_u32(i: usize) -> u32 {
        i.try_into().unwrap()
    }
}
mod ges_conversion;
mod orientation;
#[cfg(test)]
mod pcmci_plus;
include!("dag_helpers.rs");
use orientation::*;
fn node(i: usize) -> NodeRef {
    NodeRef::Static(VariableId::from_raw(i as u32))
}
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (label, n, width) in [
        ("mixed", 90, 9),
        ("directed", 150, 20),
        ("band", 160, 18),
        ("sparse", 800, 3),
        ("sink", 260, 64),
        ("clique", 64, 63),
    ] {
        let mut dag = Dag::empty();
        let ids: Vec<_> = (0..n).map(|i| dag.add_node(node(i)).unwrap()).collect();
        for i in 0..n {
            for j in i + 1..n {
                if if label == "sink" { i < width && j >= width } else { j - i <= width } {
                    dag.insert_directed(ids[i], ids[j]).unwrap();
                }
            }
        }
        let mut cp = Cpdag::empty();
        for i in 0..n {
            cp.add_node(node(i)).unwrap();
        }
        for e in dag.edges() {
            let (a, b) = e.parent_child().unwrap();
            if label == "sink"
                || label == "directed"
                || (label == "mixed" && (a.raw() + b.raw()) % 3 == 0)
            {
                cp.insert_directed(a, b).unwrap();
            } else {
                cp.insert_undirected(a, b).unwrap();
            }
        }
        for rule in [&MeekR1 as &dyn OrientationRule<Cpdag>, &MeekR2, &MeekR3, &MeekR4] {
            let name = format!("{label}-{}", rule.name());
            if !name.contains(&filter) {
                continue;
            }
            let mut g = cp.clone();
            let mut s = OrientationState::default();
            let mut q = OrientationQueue::default();
            let t = std::time::Instant::now();
            let delta = rule.apply(&mut g, &mut s, &mut q).unwrap();
            eprintln!("{name},{}", t.elapsed().as_micros().max(1));
            println!("{name} {:?} {:?}", delta, g.edges());
        }
        let name = format!("{label}-essential");
        if name.contains(&filter) {
            let t = std::time::Instant::now();
            let out = ges_conversion::dag_to_cpdag(&dag).unwrap();
            eprintln!("{name},{}", t.elapsed().as_micros());
            println!("{name} {:?}", out.edges());
        }
    }
}
