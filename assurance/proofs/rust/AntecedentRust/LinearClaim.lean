import AntecedentRust.Compiler
import AntecedentRust.Extracted.LinearClaim.Funs

open Antecedent.Compiler Antecedent.Standing
open AntecedentRust.Extracted.LinearClaim
open antecedent_identify.compiled_product.types

namespace AntecedentRust.LinearClaim

def status : antecedent_core.identification.IdentificationStatus → Identification
  | .NonparametricallyIdentified => .nonparametric
  | .IdentifiedUnderParametricRestrictions => .parametricRestrictions
  | .IdentifiedUnderPriorRestrictions => .priorRestrictions
  | .PartiallyIdentified => .partiallyIdentified
  | .GraphDependent => .graphDependent
  | .NotIdentified => .notIdentified

-- The two crates are extracted independently. Match every variant across the boundary.
def outcome : IdentificationOutcome → Extracted.Compiler.compiled_product.types.IdentificationOutcome
  | .Identified => .Identified
  | .Unidentified => .Unidentified
  | .Unsupported => .Unsupported
  | .TimedOut => .TimedOut
  | .NumericallyInfeasible => .NumericallyInfeasible
  | .Uncalibrated => .Uncalibrated

def claim : IdentificationClaimClass → Extracted.Compiler.compiled_product.types.IdentificationClaimClass
  | .IdentifiedClaim => .IdentifiedClaim
  | .ModelConditional => .ModelConditional
  | .UnsupportedExtrapolation => .UnsupportedExtrapolation

theorem linear_claim_spec (s : antecedent_core.identification.IdentificationStatus) :
    ∃ o c, analysis.compiled_linear.identification_claim s = .ok (o, c) ∧
      (Compiler.outcome (outcome o), Compiler.claim (claim c)) = linearClaim (status s) := by
  cases s <;> simp [analysis.compiled_linear.identification_claim, status, linearClaim,
    outcome, claim, Compiler.outcome, Compiler.claim]

theorem observational_iff (s : antecedent_core.identification.IdentificationStatus)
    (o : IdentificationOutcome) (c : IdentificationClaimClass)
    (h : analysis.compiled_linear.identification_claim s = .ok (o, c)) :
    Extracted.Compiler.compiled_product.validate.states_identified_claim (outcome o) (claim c)
      = .ok true ↔ status s = .nonparametric := by
  obtain ⟨o', c', producer, eq⟩ := linear_claim_spec s
  rw [h] at producer
  simp at producer
  obtain ⟨rfl, rfl⟩ := producer
  rw [Compiler.states_identified_spec, ← graph_only, ← eq]
  simp

end AntecedentRust.LinearClaim
