import Antecedent.Compiler.Semantics
import AntecedentRust.Extracted.Compiler.Funs

open Antecedent.Compiler
open AntecedentRust.Extracted.Compiler.compiled_product

namespace AntecedentRust.Compiler

def outcome : types.IdentificationOutcome → Outcome
  | .Identified => .identified
  | .Unidentified => .unidentified
  | .Unsupported => .unsupported
  | .TimedOut => .timedOut
  | .NumericallyInfeasible => .numericallyInfeasible
  | .Uncalibrated => .uncalibrated

def claim : types.IdentificationClaimClass → ClaimClass
  | .IdentifiedClaim => .identifiedClaim
  | .ModelConditional => .modelConditional
  | .UnsupportedExtrapolation => .unsupportedExtrapolation

theorem states_identified_spec (o : types.IdentificationOutcome)
    (c : types.IdentificationClaimClass) :
    validate.states_identified_claim o c =
      .ok (statesIdentified (outcome o) (claim c)) := by
  cases o <;> cases c <;>
    simp [validate.states_identified_claim, outcome, claim, statesIdentified]

end AntecedentRust.Compiler
