//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_design.rs"]
mod adaptive_design;
#[path = "adaptive_design_engineering.rs"]
mod adaptive_design_engineering;
#[path = "adaptive_design_exact.rs"]
mod adaptive_design_exact;
#[path = "callback_consumers_exact_engineering.rs"]
mod callback_consumers_exact_engineering;
#[path = "callback_protocol_engineering.rs"]
mod callback_protocol_engineering;
#[path = "checked_world_composition.rs"]
mod checked_world_composition;
#[path = "choice_design.rs"]
mod choice_design;
#[path = "composition_provenance.rs"]
mod composition_provenance;
#[path = "composition_provenance_exact.rs"]
mod composition_provenance_exact;
#[path = "composition_provenance_exact_engineering.rs"]
mod composition_provenance_exact_engineering;
#[path = "composition_verification.rs"]
mod composition_verification;
#[path = "composition_verification_engineering.rs"]
mod composition_verification_engineering;
#[path = "evidence_ledger.rs"]
mod evidence_ledger;
#[path = "evidence_obligation.rs"]
mod evidence_obligation;
#[path = "external_negotiation_exact.rs"]
mod external_negotiation_exact;
#[path = "external_negotiation_exact_engineering.rs"]
mod external_negotiation_exact_engineering;
#[path = "external_probe_enumeration.rs"]
mod external_probe_enumeration;
#[path = "external_trust_probe_verdicts.rs"]
mod external_trust_probe_verdicts;
#[path = "external_trust_probe_verdicts_engineering.rs"]
mod external_trust_probe_verdicts_engineering;
#[path = "external_verification_exact.rs"]
mod external_verification_exact;
#[path = "interface_adapters.rs"]
mod interface_adapters;
#[path = "interface_adapters_engineering.rs"]
mod interface_adapters_engineering;
#[path = "interface_contract.rs"]
mod interface_contract;
#[path = "interface_contract_engineering.rs"]
mod interface_contract_engineering;
#[path = "interface_cyclic_composition_reference.rs"]
mod interface_cyclic_composition_reference;
#[path = "ledger_dependence_exact.rs"]
mod ledger_dependence_exact;
#[path = "ledger_dependence_exact_engineering.rs"]
mod ledger_dependence_exact_engineering;
#[path = "ledger_independence_exhaustive.rs"]
mod ledger_independence_exhaustive;
#[path = "ledger_transport_exact.rs"]
mod ledger_transport_exact;
#[path = "ledger_transport_exact_engineering.rs"]
mod ledger_transport_exact_engineering;
#[path = "native_response_coordinates.rs"]
mod native_response_coordinates;
#[path = "program_binding.rs"]
mod program_binding;
#[path = "program_binding_exact.rs"]
mod program_binding_exact;
#[path = "program_binding_exact_engineering.rs"]
mod program_binding_exact_engineering;
#[path = "provider_admission_table.rs"]
mod provider_admission_table;
#[path = "provider_transport.rs"]
mod provider_transport;
#[path = "scientific_bridge_engineering.rs"]
mod scientific_bridge_engineering;
#[path = "transport_identity_binding.rs"]
mod transport_identity_binding;
#[path = "transport_revalidation.rs"]
mod transport_revalidation;
#[path = "transport_revalidation_engineering.rs"]
mod transport_revalidation_engineering;
#[path = "typed_bridges_reference_engineering.rs"]
mod typed_bridges_reference_engineering;
