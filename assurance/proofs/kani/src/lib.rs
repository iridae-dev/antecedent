//! Kani proofs about production Antecedent code, through its public API.
#![cfg_attr(not(kani), allow(dead_code))]

#[cfg(kani)]
mod bound_identity;

#[cfg(kani)]
mod canonical_collections;

#[cfg(any(kani, test))]
mod graph_identity;

#[cfg(kani)]
mod revalidation;

#[cfg(kani)]
mod support_labels;

#[cfg(kani)]
mod retained_artifact;
