//! Fuzz expression arena intern / estimand method parsing.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use std::str::FromStr;

use antecedent_core::VariableId;
use antecedent_expr::{CausalExprArena, DomainRef, EstimandMethod, ExprNode};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut arena = CausalExprArena::new();
    let mut last = None;
    for chunk in data.chunks(4).take(64) {
        if chunk.is_empty() {
            continue;
        }
        let a = VariableId::from_raw(u32::from(chunk.first().copied().unwrap_or(0) % 8));
        let b = VariableId::from_raw(u32::from(chunk.get(1).copied().unwrap_or(1) % 8));
        let vars = arena.intern_var_set([a, b]);
        let empty = arena.empty_var_set();
        let empty_do = arena.empty_intervention_set();
        let domain = if chunk.get(2).copied().unwrap_or(0) & 1 == 0 {
            DomainRef::Observational
        } else {
            DomainRef::Interventional
        };
        let dist = arena.intern_distribution(vars, empty, empty_do, domain);
        let tag = chunk.get(3).copied().unwrap_or(0) % 4;
        let id = match tag {
            0 => arena.intern(ExprNode::SumOut { variables: empty, expr: dist }),
            1 => arena.intern(ExprNode::IntegralOut { variables: empty, expr: dist }),
            2 => {
                let vars_a = arena.intern_var_set([a]);
                let other =
                    arena.intern_distribution(vars_a, empty, empty_do, DomainRef::Observational);
                arena.intern(ExprNode::Ratio { numerator: dist, denominator: other })
            }
            _ => {
                let list = arena.intern_list([dist]);
                arena.intern(ExprNode::Product(list))
            }
        };
        last = Some(id);
    }
    if let Some(id) = last
        && let Ok(simplified) = arena.simplify(id)
    {
        let _ = arena.compile(simplified);
        let again =
            arena.simplify(simplified).expect("simplifying a simplified expression must succeed");
        assert_eq!(simplified, again);
    }
    if let Ok(s) = std::str::from_utf8(data) {
        let slice = if s.len() > 256 { &s[..256] } else { s };
        let _ = EstimandMethod::from_str(slice.trim());
    }
});
