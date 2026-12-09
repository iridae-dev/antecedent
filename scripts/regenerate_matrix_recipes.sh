#!/usr/bin/env bash
# Rewrite the generated support files that crates/antecedent/tests/matrix_recipes.rs checks.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
suite="$(grep -l 'mod matrix_recipes;' crates/antecedent/tests/suite_*.rs | head -n 1)"
[ -n "$suite" ] || { echo "no suite includes matrix_recipes" >&2; exit 1; }
suite="$(basename "$suite" .rs)"
cargo test -p antecedent --test "$suite" -- --ignored regenerate_matrix_recipes
