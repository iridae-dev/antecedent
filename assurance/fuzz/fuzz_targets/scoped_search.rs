//! Fuzz the scope of a scoped static search: affected variables, fixed pairs of either kind,
//! separating sets and a contract whose size comes from the input. Every input is refused with a
//! typed refusal or runs; a scope that runs returns a structure over the contract's variables
//! and a second run on the same input returns the same identity.
#![no_main]

use antecedent::analysis::selective_discovery::{
    CiTestSpec, FixedKind, FixedStatement, ScopeJustification, ScopeReceipt,
    ScopedDiscoveryContract, StaticAlgorithm, StaticDiscoveryContract, scoped_static_search,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use libfuzzer_sys::fuzz_target;

fn variable(byte: u8, count: u32) -> VariableId {
    // Occasionally outside the contract, to exercise the unknown-variable refusal.
    VariableId::from_raw(u32::from(byte) % (count + 1))
}

fuzz_target!(|data: &[u8]| {
    let mut bytes = data.iter().copied();
    let mut next = move || bytes.next().unwrap_or(0);
    let count = 2 + u32::from(next() % 4);
    let algorithm = if next() % 2 == 0 { StaticAlgorithm::Pc } else { StaticAlgorithm::Fci };
    let variables: Vec<VariableId> = (0..count).map(VariableId::from_raw).collect();
    let affected: Vec<VariableId> = (0..next() % 3).map(|_| variable(next(), count)).collect();
    let fixed: Vec<FixedStatement> = (0..next() % 5)
        .map(|_| {
            let (a, b) = (variable(next(), count), variable(next(), count));
            let kind = match next() % 3 {
                0 => FixedKind::Present,
                1 => FixedKind::Absent { separating_set: None },
                _ => FixedKind::Absent {
                    separating_set: Some(
                        (0..next() % 3).map(|_| variable(next(), count)).collect(),
                    ),
                },
            };
            FixedStatement {
                a,
                b,
                kind,
                justification: ScopeJustification::Assumption("fuzz".into()),
            }
        })
        .collect();
    let Ok(scope) = ScopeReceipt::new(&variables, affected, fixed) else { return };
    let mut contract = StaticDiscoveryContract::new(
        algorithm,
        variables.clone(),
        CiTestSpec::named("parcorr"),
        u64::from(next()),
    );
    contract.fdr = None;
    contract.constraints.max_cond_size = usize::from(next() % 3);
    let rows = 40usize;
    let columns: Vec<Vec<f64>> = (0..count)
        .map(|c| (0..rows).map(|r| ((r as f64 + 1.0) * (f64::from(c) + 1.3)).sin()).collect())
        .collect();
    let names: Vec<String> = (0..count).map(|c| format!("v{c}")).collect();
    let Ok(table) = TabularData::from_f64_columns(
        names.iter().zip(&columns).map(|(n, c)| (n.as_str(), c.as_slice())),
    ) else {
        return;
    };
    let scoped = ScopedDiscoveryContract { contract, scope };
    let ctx = ExecutionContext::production_default(u64::from(next()));
    let first = scoped_static_search(&scoped, &table, &ctx);
    let second = scoped_static_search(&scoped, &table, &ctx);
    if let (Ok(a), Ok(b)) = (first, second) {
        assert_eq!(a.outcome.result_identity, b.outcome.result_identity);
    }
});
