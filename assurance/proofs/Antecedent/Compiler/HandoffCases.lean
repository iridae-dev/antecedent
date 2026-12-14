import Antecedent.Compiler.Semantics

namespace Antecedent.Compiler

/-- All combinations of losing the product, changing the requested target and
    dropping the consumer's factors. Each row gives the three faults and acceptance.
    The Rust test builds the actual products, with their arena and world obligations. -/
def handoffCases : String := Id.run do
  let t : Target := ⟨0, 1, 0, 1, 2, 0⟩
  let i : Product := ⟨t, ⟨0, [1], []⟩, .identified, .identifiedClaim, .nonparametric⟩
  let mut rows := ""
  for missing in [false, true] do
    for changed in [false, true] do
      for dropped in [false, true] do
        let question := if changed then { t with intervention := 2 } else t
        let c := if dropped then { i with functional := { i.functional with factors := [] } } else i
        let accepted := handoff question (if missing then none else some i) c
        rows := rows ++ s!"{missing} {changed} {dropped} {accepted}\n"
  return rows

end Antecedent.Compiler
