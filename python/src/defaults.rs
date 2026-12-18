//! Keyword defaults the native signatures repeat as literals.
//!
//! PyO3 renders a non-literal default as `...` in `__text_signature__`, so the
//! `#[pyo3(signature = ...)]` attributes keep the numbers. This module is the
//! table those literals must match.
//!
//! `seed` is two constants on purpose. Most entry points default to [`SEED`]
//! (1). A smaller set defaults to [`SEED_ZERO`] (0). Unifying them would change
//! results, so each function keeps the default it has.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Discovery and estimation significance level (`alpha=0.05`).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "read by the tests that tie the signatures to this table")
)]
pub(crate) const ALPHA: f64 = 0.05;

/// Seed of the discovery-style entry points (`seed=1`).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "read by the tests that tie the signatures to this table")
)]
pub(crate) const SEED: u64 = 1;

/// Seed of the entry points that already default to zero (`seed=0`).
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "read by the tests that tie the signatures to this table")
)]
pub(crate) const SEED_ZERO: u64 = 0;

/// Smallest fitted action probability a sequential contrast or trajectory contrast accepts
/// (`min_probability=0.05`); below it the inverse-probability weights are unstable.
pub(crate) const SEQUENTIAL_MIN_PROBABILITY: f64 = 0.05;

/// Conditioning-set cap of the searches that screen with a sparse first stage (LiNGAM, NOTEARS).
pub(crate) const SCREENED_MAX_COND_SIZE: usize = 8;

/// Lag window of the time-series searches (`max_lag=1`).
pub(crate) const MAX_LAG: u32 = 1;

/// Random starts of the regime-switching search (`starts=6`).
pub(crate) const REGIME_STARTS: usize = 6;

/// Iteration cap of the regime-switching search (`max_iterations=12`).
pub(crate) const REGIME_MAX_ITERATIONS: usize = 12;

/// Per-switch penalty of the regime-switching search (`switch_penalty=12.0`).
pub(crate) const REGIME_SWITCH_PENALTY: f64 = 12.0;

/// Absolute standardised coefficient below which LiNGAM prunes an edge (`prune_threshold=0.05`).
pub(crate) const LINGAM_PRUNE_THRESHOLD: f64 = 0.05;

/// NOTEARS L1 penalty (`l1=0.1`).
pub(crate) const NOTEARS_L1: f64 = 0.1;

/// NOTEARS edge threshold (`threshold=0.3`).
pub(crate) const NOTEARS_THRESHOLD: f64 = 0.3;

#[cfg(test)]
mod tests {
    use super::{ALPHA, SEED, SEED_ZERO};

    #[test]
    fn signature_literals_match_the_defaults_table() {
        let root = std::path::Path::new(
            std::env::var("CARGO_MANIFEST_DIR")
                .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                .leak() as &'static str,
        )
        .join("src");
        let mut alpha = 0;
        let mut seed_one = 0;
        let mut seed_zero = 0;
        for entry in walk(&root) {
            let text = std::fs::read_to_string(&entry).unwrap();
            for line in signature_attributes(&text) {
                alpha += line.matches("alpha=0.05").count();
                if line.contains("alpha=")
                    && !line.contains("alpha=0.05")
                    && !line.contains("alpha=None")
                    && !line.contains("alphas")
                {
                    panic!(
                        "{} has an alpha default other than {}:\n{line}",
                        entry.display(),
                        ALPHA
                    );
                }
                seed_one += line.matches("seed=1").count();
                seed_zero += line.matches("seed=0").count();
            }
        }
        assert!(alpha > 0, "expected alpha={ALPHA} literals");
        assert!(seed_one > 0, "expected seed={SEED} literals");
        assert!(seed_zero > 0, "expected seed={SEED_ZERO} literals");
        assert_ne!(SEED, SEED_ZERO);
    }

    /// Every signature literal of these keywords is the constant the Python table reads.
    #[test]
    fn method_signature_literals_match_the_method_defaults() {
        let root = std::path::Path::new(
            std::env::var("CARGO_MANIFEST_DIR")
                .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                .leak() as &'static str,
        )
        .join("src");
        let expected: [(&str, String); 4] = [
            ("max_lag", super::MAX_LAG.to_string()),
            ("min_probability", format!("{:?}", super::SEQUENTIAL_MIN_PROBABILITY)),
            ("prune_threshold", format!("{:?}", super::LINGAM_PRUNE_THRESHOLD)),
            ("l1", format!("{:?}", super::NOTEARS_L1)),
        ];
        let mut seen = std::collections::BTreeMap::<&str, usize>::new();
        for entry in walk(&root) {
            let text = std::fs::read_to_string(&entry).unwrap();
            for attribute in signature_attributes(&text) {
                for (name, value) in &expected {
                    for literal in keyword_literals(&attribute, name) {
                        assert_eq!(
                            &literal,
                            value,
                            "{} has a {name} default other than {value}",
                            entry.display()
                        );
                        *seen.entry(name).or_default() += 1;
                    }
                }
                // LiNGAM (`prune_threshold`) and NOTEARS (`l1`) screen with a sparse first stage
                // and take the screened cap; every other search takes the engine default,
                // including an entry that selects its search by `base` (default `pc`).
                let screened = (attribute.contains("prune_threshold=")
                    || attribute.contains("l1="))
                    && !attribute.contains("base=");
                let cap = if screened {
                    super::SCREENED_MAX_COND_SIZE.to_string()
                } else {
                    antecedent::discovery_defaults::DEFAULT_MAX_COND_SIZE.to_string()
                };
                for literal in keyword_literals(&attribute, "max_cond_size") {
                    assert_eq!(
                        literal,
                        cap,
                        "{} has a max_cond_size default other than {cap}",
                        entry.display()
                    );
                    *seen
                        .entry(if screened { "screened_max_cond_size" } else { "max_cond_size" })
                        .or_default() += 1;
                }
                // NOTEARS is the one search that declares both an L1 penalty and a threshold.
                if attribute.contains("l1=") {
                    for literal in keyword_literals(&attribute, "threshold") {
                        assert_eq!(literal, format!("{:?}", super::NOTEARS_THRESHOLD));
                    }
                }
            }
        }
        for name in expected
            .iter()
            .map(|(name, _)| *name)
            .chain(["max_cond_size", "screened_max_cond_size"])
        {
            assert!(seen.contains_key(name), "expected {name} literals in a signature");
        }
    }

    /// The numeric literals following `name=` as a whole keyword (not a suffix of another).
    fn keyword_literals(attribute: &str, name: &str) -> Vec<String> {
        let needle = format!("{name}=");
        let mut out = Vec::new();
        for (at, _) in attribute.match_indices(&needle) {
            let boundary = attribute[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            if !boundary {
                continue;
            }
            let literal = attribute[at + needle.len()..]
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect::<String>();
            if !literal.is_empty() {
                out.push(literal);
            }
        }
        out
    }

    fn signature_attributes(text: &str) -> Vec<String> {
        let mut attributes = Vec::new();
        let mut current = None::<String>;
        for line in text.lines() {
            if current.is_none() && line.trim_start().starts_with("#[pyo3(") {
                current = Some(String::new());
            }
            if let Some(attribute) = &mut current {
                attribute.push_str(line);
                attribute.push('\n');
                if line.trim_end().ends_with(")]") {
                    let attribute = current.take().unwrap();
                    if attribute.contains("signature") {
                        attributes.push(attribute);
                    }
                }
            }
        }
        attributes
    }

    #[test]
    fn signature_scan_ignores_runtime_format_strings_and_reads_multiline_attributes() {
        let source = r#"
            format!("ModelEvaluation(alpha={})", alpha);
            #[pyo3(signature = (alpha=0.05))]
            fn first() {}
            #[pyo3(
                signature = (alpha=None)
            )]
            fn second() {}
        "#;
        let attributes = signature_attributes(source);
        assert_eq!(attributes.len(), 2);
        assert!(attributes[0].contains("alpha=0.05"));
        assert!(attributes[1].contains("alpha=None"));
        assert!(attributes.iter().all(|attribute| !attribute.contains("ModelEvaluation")));
    }

    fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap().path();
            if entry.is_dir() {
                out.extend(walk(&entry));
            } else if entry.extension().is_some_and(|ext| ext == "rs")
                && entry.file_name().is_none_or(|name| name != "defaults.rs")
            {
                out.push(entry);
            }
        }
        out
    }
}
