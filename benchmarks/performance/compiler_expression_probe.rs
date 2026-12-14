// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compiler-only expression scaling probe. See compiler-efficiency.md.

use antecedent_core::VariableId;
use antecedent_expr::{
    CausalExprArena, DomainRef, ExprId, ExprNode, FunctionalProgram, ProgramLimits, ProgramSchema,
    ProgramVariable, execution_counts::count_static_work,
};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

fn fixture(leaves: u32) -> (CausalExprArena, ProgramSchema, ExprId) {
    let mut arena = CausalExprArena::new();
    let mut factors = Vec::new();
    let conditioning = arena.empty_var_set();
    let intervention = arena.empty_intervention_set();
    let population = arena.empty_population();
    for variable in 0..leaves {
        let variables = arena.intern_var_set([VariableId::from_raw(variable)]);
        factors.push(arena.intern(ExprNode::Distribution {
            variables,
            conditioned_on: conditioning,
            intervention,
            domain: DomainRef::Observational,
            population,
            regime: None,
        }));
    }
    let list = arena.intern_list(factors);
    let root = arena.intern(ExprNode::Product(list));
    let name: Arc<str> = "variable".into();
    let schema = ProgramSchema::new((0..leaves).map(|id| {
        (
            VariableId::from_raw(id),
            ProgramVariable {
                name: Arc::clone(&name),
            },
        )
    }));
    (arena, schema, root)
}

fn main() {
    for leaves in [512, 2048, 8192] {
        let (arena, schema, root) = fixture(leaves);
        let mut builds = Vec::new();
        let mut compiles = Vec::new();
        let mut lowering_counts = Vec::new();
        for round in 0..8 {
            let (arena, schema) = (arena.clone(), schema.clone());
            let start = Instant::now();
            let (program, build_work) = count_static_work(|| {
                FunctionalProgram::new(arena, schema, root, root, ProgramLimits::default()).unwrap()
            });
            let build = start.elapsed().as_micros();
            assert_eq!(program.factor_requirements().len(), leaves as usize);
            let start = Instant::now();
            let (evaluator, compile_work) = count_static_work(|| program.compile().unwrap());
            let compile = start.elapsed().as_micros();
            black_box(evaluator);
            if round > 0 {
                builds.push(build);
                compiles.push(compile);
                lowering_counts.push([
                    build_work.program_compilations,
                    compile_work.program_compilations,
                ]);
            }
        }
        builds.sort_unstable();
        compiles.sort_unstable();
        println!(
            "{leaves} factors, construction us {builds:?}, evaluator compile us {compiles:?}, lowering counts {lowering_counts:?}"
        );
    }
}
