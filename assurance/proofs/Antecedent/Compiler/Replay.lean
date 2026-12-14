import Antecedent.Compiler.HandoffCases

namespace Antecedent.Compiler

-- Regenerate from assurance/proofs with
-- lake env lean --run CompilerCases.lean > ../../crates/antecedent/src/planner/lowered/handoff_cases.txt
-- This checks the fixture only. The native test checks the Rust implementation.
set_option maxRecDepth 4096 in
theorem fixture_agrees :
    handoffCases = (include_str "../../../../crates/antecedent/src/planner/lowered/handoff_cases.txt") := by
  decide +kernel

end Antecedent.Compiler
