#!/usr/bin/env python3
"""Source contract of the bounded penalty-grid construction and its Python boundary.

A library for scripts/test_penalty_resource_guards.py: it checks that the guards bounding a ridge
penalty grid are present and in order. It makes no memory admission or calibration claim.
"""

from __future__ import annotations

PENALIZED = "crates/antecedent-estimate/src/propensity/penalized.rs"

# These are source-contract checks, not a memory admission or calibration claim.
# The 256 MiB policy is a conservative per-declaration cap; it does not reserve
# memory or charge later copies and concurrent declarations.
RIDGE_RESOURCE_FILES = (
    PENALIZED,
    "python/src/estimator_config.rs",
    "python/src/derived_treatment_api.rs",
    "python/antecedent/_penalty.py",
    "python/antecedent/estimators.py",
    "python/antecedent/derived.py",
)


def ridge_configuration_guard_errors(sources: dict[str, str]) -> list[str]:
    """Check bounded construction and Python boundaries; missing mappings fail closed."""
    errors: list[str] = []

    def scoped(path: str, start: str, end: str, tokens: tuple[str, ...]) -> None:
        source = sources.get(path, "")
        begin = source.find(start)
        finish = source.find(end, begin + len(start)) if begin >= 0 else -1
        part = source[begin:finish] if finish >= 0 else ""
        position = -1
        for token in tokens:
            position = part.find(token, position + 1)
            if position < 0:
                errors.append(f"{path}: missing or out-of-order penalty guard in {start}")
                return

    scoped(PENALIZED, "pub fn new(lambdas:", "    /// The default lasso tuning", (
        "Self::check_context_free_grid_len(lambdas.len())?;", "lambdas.iter().find",
        "allocate_penalty_grid(lambdas.len())?;", "pub const fn context_free_max_grid_len()",
        "CONTEXT_FREE_GRID_POLICY_BYTES / CONTEXT_FREE_GRID_BYTES_PER_PENALTY",
        "pub fn check_context_free_grid_len",
        "checked_mul(CONTEXT_FREE_GRID_BYTES_PER_PENALTY)",
        "bytes <= CONTEXT_FREE_GRID_POLICY_BYTES", 'reason_code!("execution_resource_limit")',
    ))
    scoped(PENALIZED, "const CONTEXT_FREE_GRID_POLICY_BYTES", "/// Inner cross-validation", (
        "256 * 1024 * 1024", "CONTEXT_FREE_GRID_BYTES_PER_PENALTY: u64 = 4096",
    ))
    scoped(PENALIZED, "    fn key(&self, label:", "    fn write_identity", (
        "self.lambdas.iter().enumerate()", 'write!(key, "{:016x}"',
    ))
    scoped(PENALIZED, "    fn label(&self, label:", "\n}", (
        "self.lambdas.iter().enumerate()", 'write!(result, "{value}"',
    ))
    native = RIDGE_RESOURCE_FILES[1]
    scoped(native, "fn bounded_penalty_values(", "\n}", (
        "raw.len()", "PyOverflowError", '"execution_resource_limit"',
        "check_context_free_grid_len(count)", "try_reserve_exact(count)",
        "raw.try_iter()", "values.len() == count", "values.push(",
    ))
    scoped(native, "fn penalty_declaration(", "\n}", (
        "bounded_penalty_values(&raw", "RidgeTuning::new(&lambdas",
    ))
    derived = RIDGE_RESOURCE_FILES[2]
    for method in ("factorized_joint_cells_json", "joint_cell_cost_json"):
        scoped(derived, f"fn {method}(", "\n}", (
            "penalties: Option<Bound<'_, PyAny>>", "bounded_penalty_values(&raw", "RidgeTuning::new(&grid",
        ))
    scoped(derived, "fn penalty_grid_max_items()", "\n}", (
        "RidgeTuning::context_free_max_grid_len()",
    ))
    scoped(derived, "pub(crate) fn register(", "\n}", (
        "wrap_pyfunction!(penalty_grid_max_items, module)",
    ))
    helper = RIDGE_RESOURCE_FILES[3]
    scoped(helper, "def bounded_penalty_list(", "\n    return result", (
        "_native._penalty_grid_max_items()", "len(values)", "except OverflowError",
        'reason_code="execution_resource_limit"', "declared > limit",
        "for value in values:", "len(result) >= limit", "result.append(value)",
    ))
    estimators = RIDGE_RESOURCE_FILES[4]
    scoped(estimators, "class PropensityPenalty:", "\n@dataclass", (
        "values = bounded_penalty_list(self.lambdas)",
        "for value in bounded_penalty_list(self.lambdas)",
    ))
    derived_py = RIDGE_RESOURCE_FILES[5]
    scoped(derived_py, "def factorized_joint_cells(", "\ndef estimate_joint_cell_cost(", (
        "for p in bounded_penalty_list(penalties)",
    ))
    # The final function is allowed to end at EOF.
    source = sources.get(derived_py, "")
    start = source.find("def estimate_joint_cell_cost(")
    if start < 0 or "for p in bounded_penalty_list(penalties)" not in source[start:]:
        errors.append(f"{derived_py}: missing estimate_joint_cell_cost penalty guard")
    return errors

