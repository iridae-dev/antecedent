// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::VariableId;
use antecedent_graph::{
    BitSet, Dag, DenseNodeId, GraphError as IdentificationError, GraphWorkspace, NodeRef,
};
use std::collections::HashSet;
include!("body.rs");
trait Hops {
    fn hops(self) -> FirstHops;
}
impl Hops for FirstHops {
    fn hops(self) -> FirstHops {
        self
    }
}
impl Hops for Result<FirstHops, IdentificationError> {
    fn hops(self) -> FirstHops {
        self.unwrap()
    }
}
fn main() {
    for (label, n, w) in [("wide", 384, 80), ("deep", 512, 8), ("small", 16, 4)] {
        let mut dag = Dag::empty();
        let ids: Vec<_> = (0..n)
            .map(|i| dag.add_node(NodeRef::Static(VariableId::from_raw(i as u32))).unwrap())
            .collect();
        for i in 1..=w {
            dag.insert_directed(ids[0], ids[i]).unwrap();
            dag.insert_directed(ids[i], ids[w + 1]).unwrap();
        }
        for i in w + 1..n - 1 {
            dag.insert_directed(ids[i], ids[i + 1]).unwrap();
            if i + 3 < n {
                dag.insert_directed(ids[i], ids[i + 3]).unwrap();
            }
        }
        let mut ws = GraphWorkspace::default();
        for mode in ["through", "required"] {
            let req: Vec<_> = (1..=6).map(|j| ids[w + 1 + (n - w - 2) * j / 7]).collect();
            let t = std::time::Instant::now();
            let mut result = None;
            for _ in 0..if n == 16 { 128 } else { 3 } {
                let question = if mode == "through" {
                    PathQuestion::Through(req.clone())
                } else {
                    PathQuestion::AllRequired(req.clone())
                };
                result = Some(
                    classify_first_hops(
                        std::hint::black_box(&dag),
                        ids[0],
                        ids[n - 1],
                        question,
                        &mut ws,
                    )
                    .hops(),
                );
            }
            eprintln!("{label}-{mode},{}", t.elapsed().as_micros());
            let h = result.unwrap();
            println!(
                "{:?} {:?} {} {:?}",
                h.selected,
                h.complement,
                h.children_reaching_outcome,
                recanting_witness(&h.selected, &h.complement)
            );
        }
    }

    let mut bytes = Vec::new();
    for mask in 0..1024 {
        let mut dag = Dag::empty();
        let ids: Vec<_> = (0..5)
            .map(|i| dag.add_node(NodeRef::Static(VariableId::from_raw(i))).unwrap())
            .collect();
        let mut bit = 1;
        for i in 0..5 {
            for j in i + 1..5 {
                if mask & bit != 0 {
                    dag.insert_directed(ids[i], ids[j]).unwrap();
                }
                bit <<= 1;
            }
        }
        let mut ws = GraphWorkspace::default();
        for subset in 0..16 {
            let nodes: Vec<_> =
                (1..5).rev().filter(|i| subset & (1 << (i - 1)) != 0).map(|i| ids[i]).collect();
            for q in [
                PathQuestion::Through(nodes.clone()),
                PathQuestion::Avoiding(nodes.clone()),
                PathQuestion::AllRequired(nodes),
            ] {
                let h = classify_first_hops(&dag, ids[0], ids[4], q, &mut ws).hops();
                use std::io::Write;
                writeln!(
                    bytes,
                    "{:?} {:?} {} {:?}",
                    h.selected,
                    h.complement,
                    h.children_reaching_outcome,
                    recanting_witness(&h.selected, &h.complement)
                )
                .unwrap();
            }
        }
    }
    std::io::Write::write_all(&mut std::io::stdout(), &bytes).unwrap();
}
