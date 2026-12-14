//! One provider-trust vocabulary for every surface that records who stands behind a number.
//!
//! [`ProviderTrust::as_wire`] is the only spelling that is written. Older spellings parse
//! through [`ProviderTrust::from_wire`] and are not emitted.

/// How far a provider's numbers are trusted.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ProviderTrust {
    /// Implemented and supported by Antecedent. A caller cannot stamp this on.
    NativeSupported,
    /// Supplier assertion only. No numerical check was performed here.
    ExternallyAttested,
    /// The exact provider contract passed object-level verification.
    ExactRequestVerified,
    /// No provider verification claim.
    Unverified,
}

impl ProviderTrust {
    /// Canonical wire spelling.
    #[must_use]
    pub const fn as_wire(self) -> &'static str {
        match self {
            Self::NativeSupported => "native_supported",
            Self::ExternallyAttested => "externally_attested",
            Self::ExactRequestVerified => "verified_extension",
            Self::Unverified => "unverified",
        }
    }

    /// Spelling the distribution artifact still stores.
    ///
    /// `externally_attested` is stored as `external_attested`. Every other level already
    /// matches [`Self::as_wire`].
    #[must_use]
    pub const fn as_distribution_codec(self) -> &'static str {
        match self {
            Self::ExternallyAttested => "external_attested",
            other => other.as_wire(),
        }
    }

    /// Parse a wire spelling, including read-compat aliases.
    ///
    /// Aliases: `external_attested` (attested); `verified_external`,
    /// `exact_request_verified` and `external_exact_request_verified`
    /// (exact-request verified, still not native).
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "native_supported" => Some(Self::NativeSupported),
            "externally_attested" | "external_attested" => Some(Self::ExternallyAttested),
            "verified_extension"
            | "verified_external"
            | "exact_request_verified"
            | "external_exact_request_verified" => Some(Self::ExactRequestVerified),
            "unverified" => Some(Self::Unverified),
            _ => None,
        }
    }
}

impl ProviderTrust {
    /// Trust level of an external scientific object's trust state.
    #[must_use]
    pub fn from_external_state(state: &crate::external::ExternalTrustState) -> Self {
        match state {
            crate::external::ExternalTrustState::NativeSupported => Self::NativeSupported,
            crate::external::ExternalTrustState::ExternallyAttested { .. } => {
                Self::ExternallyAttested
            }
            crate::external::ExternalTrustState::ExactRequestVerified(_) => {
                Self::ExactRequestVerified
            }
        }
    }

    /// Trust level retained on a bound external claim.
    #[must_use]
    pub const fn from_bound_level(level: crate::external_binding::BoundTrustLevel) -> Self {
        match level {
            crate::external_binding::BoundTrustLevel::ExternallyAttested => {
                Self::ExternallyAttested
            }
            crate::external_binding::BoundTrustLevel::ExactRequestVerified => {
                Self::ExactRequestVerified
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ProviderTrust;

    // The table is independent of the production parser. Every one-byte ASCII edit
    // must either name another declared spelling or be rejected.
    #[test]
    fn trust_wire_matches_the_declared_vocabulary_under_single_ascii_edits() {
        use ProviderTrust::{
            ExactRequestVerified, ExternallyAttested, NativeSupported, Unverified,
        };
        let vocabulary = [
            ("native_supported", NativeSupported),
            ("externally_attested", ExternallyAttested),
            ("external_attested", ExternallyAttested),
            ("verified_extension", ExactRequestVerified),
            ("verified_external", ExactRequestVerified),
            ("exact_request_verified", ExactRequestVerified),
            ("external_exact_request_verified", ExactRequestVerified),
            ("unverified", Unverified),
        ];
        let check = |text: &str| {
            let expected =
                vocabulary.iter().find_map(|&(word, level)| (word == text).then_some(level));
            assert_eq!(ProviderTrust::from_wire(text), expected, "{text:?}");
        };
        for (word, level) in vocabulary {
            check(word);
            let canonical = match level {
                NativeSupported => "native_supported",
                ExternallyAttested => "externally_attested",
                ExactRequestVerified => "verified_extension",
                Unverified => "unverified",
            };
            assert_eq!(level.as_wire(), canonical);
            let distribution =
                if level == ExternallyAttested { "external_attested" } else { canonical };
            assert_eq!(level.as_distribution_codec(), distribution);
            for offset in 0..=word.len() {
                let (prefix, suffix) = word.split_at(offset);
                if let Some(rest) = suffix.get(1..) {
                    check(&format!("{prefix}{rest}"));
                }
                for ch in char::from(0)..=char::from(127) {
                    check(&format!("{prefix}{ch}{suffix}"));
                    if let Some(rest) = suffix.get(1..) {
                        check(&format!("{prefix}{ch}{rest}"));
                    }
                }
            }
        }
    }

    #[test]
    fn as_wire_is_unique_and_aliases_parse_back_to_it() {
        let attested = ["externally_attested", "external_attested"];
        let verified = [
            "verified_extension",
            "verified_external",
            "exact_request_verified",
            "external_exact_request_verified",
        ];
        for spelling in attested {
            let trust = ProviderTrust::from_wire(spelling).unwrap();
            assert_eq!(trust, ProviderTrust::ExternallyAttested);
            assert_eq!(trust.as_wire(), "externally_attested");
        }
        for spelling in verified {
            let trust = ProviderTrust::from_wire(spelling).unwrap();
            assert_eq!(trust, ProviderTrust::ExactRequestVerified);
            assert_eq!(trust.as_wire(), "verified_extension");
        }
        assert_eq!(ProviderTrust::ExternallyAttested.as_distribution_codec(), "external_attested");
        assert_eq!(
            ProviderTrust::ExactRequestVerified.as_distribution_codec(),
            "verified_extension"
        );
        assert_eq!(ProviderTrust::from_wire("native"), None);
        assert_eq!(
            ProviderTrust::from_external_state(
                &crate::external::ExternalTrustState::ExternallyAttested { attestor: "lab".into() }
            ),
            ProviderTrust::ExternallyAttested
        );
        assert_eq!(
            ProviderTrust::from_bound_level(
                crate::external_binding::BoundTrustLevel::ExactRequestVerified
            ),
            ProviderTrust::ExactRequestVerified
        );
    }
}
