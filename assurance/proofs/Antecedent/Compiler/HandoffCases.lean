import Antecedent.Compiler.Semantics

namespace Antecedent.Compiler

/-- All combinations of losing the product, changing the requested target and
    dropping the consumer's factors. Each row gives the three faults and acceptance.
    The Rust test builds the actual products, with their arena and world obligations. -/
def handoffCases : String := Id.run do
  let t : Target := ⟨0, 1, 0, 1, 2, 0⟩
  let i : Product := ⟨t, true, [0, 1], true, ⟨0, [1], []⟩, .identified, .identifiedClaim, .nonparametric⟩
  let mut rows := ""
  for missing in [false, true] do
    for changed in [false, true] do
      for dropped in [false, true] do
        let question := if changed then { t with intervention := 2 } else t
        let c := if dropped then { i with functional := { i.functional with factors := [] } } else i
        let accepted := handoff question (if missing then none else some i) c
        rows := rows ++ s!"{missing} {changed} {dropped} {accepted}\n"
  -- Each mutation below is shared by the retained and consumed product.
  let f : Functional := ⟨0, [1, 2], [1]⟩
  let a := { i with functional := f }
  let m : Method := ⟨1, 1, 0⟩
  let study : Study := ⟨t, 0, m, [], f, .nonparametric⟩
  for (name, product, method) in [
      ("adjusted", a, m),
      ("unbound", { a with bound := false }, m),
      ("control", { a with worlds := [1] }, m),
      ("active", { a with worlds := [0] }, m),
      ("reordered", { a with worlds := [1, 0] }, m),
      ("duplicate", { a with worlds := [0, 1, 0] }, m),
      ("foreign", { a with worlds := [9, 1] }, m),
      ("inference", a, { m with inference := 1 }),
      ("contrast", { a with assembled := false }, m),
      ("restricted", { a with standing := .parametricRestrictions, claim := .modelConditional }, m),
      ("markov", { a with functional := { f with premises := [] } }, m),
      ("factors", { a with functional := { f with factors := [] } }, m),
      ("estimator", a, { m with estimator := 2 })] do
    rows := rows ++ s!"{name} {admission study product product method}\n"
  return rows

end Antecedent.Compiler
