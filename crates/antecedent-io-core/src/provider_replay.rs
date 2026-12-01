//! Provider replay declarations.
//!
//! [`ProviderReplay::fresh_against`] returns [`ReplayFreshness::Fresh`] only when
//! the semantic seed, state digest, and provider version are all present and equal
//! and the function identity and column-list digest match. If the seed, state, or
//! version is absent on either declaration, the result is
//! [`ReplayFreshness::OpaqueInvalidation`], including when the function identity
//! and the column list are unchanged. A missing seed is not seed zero. A changed
//! seed with the same function and columns is [`ReplayFreshness::Stale`].
//!
//! The comparison reads two declarations. It does not cache a result and it does
//! not call a provider.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::SemanticDigest;

/// Whether a provider declaration still answers a previous declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub enum ReplayFreshness {
    /// Seed, state, and provider version are present and equal, and the function
    /// identity and column-list digest match.
    Fresh,
    /// Both declarations are complete, and the seed, state, version, function,
    /// or column list differs.
    Stale,
    /// Seed, state, or provider version is absent, so the result cannot be shown
    /// current.
    OpaqueInvalidation,
}

/// Declared dependencies of one provider replay.
///
/// `seed`, `state`, and `provider_version` may be absent. Absence is not a zero
/// seed, an empty state, or version zero. `function` is the function-object
/// identity. `column_list` is the digest of the columns the provider read.
///
/// Holding this value stores no callback result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use]
pub struct ProviderReplay {
    /// Identity of the function object. An unchanged function does not keep a
    /// result fresh.
    pub function: SemanticDigest,
    /// Digest of the column list. An unchanged column list does not keep a
    /// result fresh.
    pub column_list: SemanticDigest,
    /// Semantic seed of the provider stream. `None` is not seed zero.
    pub seed: Option<u64>,
    /// Digest of provider state. `None` is not an empty state.
    pub state: Option<SemanticDigest>,
    /// Provider version. `None` is not version zero.
    pub provider_version: Option<u64>,
}

impl ProviderReplay {
    /// Compare `self` with `previous`.
    ///
    /// Absent seed, state, or version on either side is
    /// [`ReplayFreshness::OpaqueInvalidation`]. Present values are fresh only
    /// when seed, state, version, function identity, and column list are equal.
    /// Any other complete difference is [`ReplayFreshness::Stale`].
    pub const fn fresh_against(&self, previous: &Self) -> ReplayFreshness {
        let Some(current) = declared(self) else {
            return ReplayFreshness::OpaqueInvalidation;
        };
        let Some(prior) = declared(previous) else {
            return ReplayFreshness::OpaqueInvalidation;
        };
        if same_declared(current, prior)
            && same_digest(self.function, previous.function)
            && same_digest(self.column_list, previous.column_list)
        {
            ReplayFreshness::Fresh
        } else {
            ReplayFreshness::Stale
        }
    }
}

/// Byte equality, so the comparison can stay a const fn on Rust 1.85.
const fn same_digest(left: SemanticDigest, right: SemanticDigest) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    let mut index = 0;
    while index < 32 {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

const fn same_declared(
    left: (u64, SemanticDigest, u64),
    right: (u64, SemanticDigest, u64),
) -> bool {
    left.0 == right.0 && same_digest(left.1, right.1) && left.2 == right.2
}

/// Seed, state, and version when every one of them was declared.
const fn declared(replay: &ProviderReplay) -> Option<(u64, SemanticDigest, u64)> {
    match (replay.seed, replay.state, replay.provider_version) {
        (Some(seed), Some(state), Some(version)) => Some((seed, state, version)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn digest(byte: u8) -> SemanticDigest {
        SemanticDigest::from_bytes([byte; 32])
    }

    const fn complete(seed: u64) -> ProviderReplay {
        ProviderReplay {
            function: digest(1),
            column_list: digest(2),
            seed: Some(seed),
            state: Some(digest(3)),
            provider_version: Some(1),
        }
    }

    #[test]
    fn replay_freshness_follows_declared_seed_state_version_function_and_columns() {
        use ReplayFreshness::{Fresh, OpaqueInvalidation, Stale};
        let previous = complete(5);
        let no_version = ProviderReplay { provider_version: None, ..complete(9) };
        let no_state = ProviderReplay { state: None, ..complete(3) };
        let zero = complete(0);
        let no_seed = ProviderReplay { seed: None, ..zero };
        let cases: [(&str, ProviderReplay, ProviderReplay, ReplayFreshness); 15] = [
            ("complete equal declaration", previous, previous, Fresh),
            ("seed zero equals seed zero", zero, zero, Fresh),
            ("new seed with the same function and columns", complete(2), complete(1), Stale),
            (
                "changed function",
                ProviderReplay { function: digest(9), ..previous },
                previous,
                Stale,
            ),
            (
                "changed columns",
                ProviderReplay { column_list: digest(8), ..previous },
                previous,
                Stale,
            ),
            ("missing version against complete", no_version, complete(9), OpaqueInvalidation),
            ("complete against missing version", complete(9), no_version, OpaqueInvalidation),
            ("missing version on both", no_version, no_version, OpaqueInvalidation),
            ("missing seed against seed zero", no_seed, zero, OpaqueInvalidation),
            ("seed zero against missing seed", zero, no_seed, OpaqueInvalidation),
            ("missing seed on both", no_seed, no_seed, OpaqueInvalidation),
            (
                "missing seed against another missing seed",
                no_seed,
                ProviderReplay { seed: None, ..complete(7) },
                OpaqueInvalidation,
            ),
            ("missing state against complete", no_state, complete(3), OpaqueInvalidation),
            ("complete against missing state", complete(3), no_state, OpaqueInvalidation),
            ("missing state on both", no_state, no_state, OpaqueInvalidation),
        ];
        for (case, current, previous, expected) in cases {
            assert_eq!(current.fresh_against(&previous), expected, "{case}");
        }
    }
}
