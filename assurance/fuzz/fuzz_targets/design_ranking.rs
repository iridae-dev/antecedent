//! Fuzz the design ranking artifact wire decode.
#![no_main]

use antecedent_design::design_ranking_artifact::DesignRankingArtifactWire;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    assert_eq!(
        DesignRankingArtifactWire::from_bytes(data).is_ok(),
        DesignRankingArtifactWire::from_bytes(data).is_ok()
    );
});
