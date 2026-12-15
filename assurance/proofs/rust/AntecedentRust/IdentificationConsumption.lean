import Aeneas
import Antecedent.Compiler.IdentificationConsumption
import AntecedentRust.Extracted.IdentificationConsumption.Funs

open Aeneas Aeneas.Std Result
open Antecedent.Compiler
open AntecedentRust.Extracted.IdentificationConsumption

namespace AntecedentRust.IdentificationConsumption

def outcomeSpec : compiled_product.types.IdentificationOutcome → Outcome
  | .Identified => .identified
  | .Unidentified => .unidentified
  | .Unsupported => .unsupported
  | .TimedOut => .timedOut
  | .NumericallyInfeasible => .numericallyInfeasible
  | .Uncalibrated => .uncalibrated

def claimSpec : compiled_product.types.IdentificationClaimClass → ClaimClass
  | .IdentifiedClaim => .identifiedClaim
  | .ModelConditional => .modelConditional
  | .UnsupportedExtrapolation => .unsupportedExtrapolation

def verdict : Consumption → compiled_product.validate.Consumption
  | .accepted => .Accepted
  | .binding => .Binding
  | .target => .Target
  | .form => .Form
  | .world => .World
  | .assembled => .Assembled
  | .handoff => .Handoff
  | .searchExhausted => .SearchExhausted
  | .notIdentified => .NotIdentified
  | .status => .Status
  | .missingPremises => .MissingPremises
  | .unsupported => .Unsupported
  | .factor => .Factor
  | .functional => .Functional
  | .estimator => .Estimator

def factsSpec (f : compiled_product.validate.ConsumptionFacts) : ConsumptionFacts where
  bound := f.bound
  target := f.target
  formSupported := f.form_supported
  worlds := f.worlds
  assembled := f.assembled
  handoff := f.handoff
  outcome := outcomeSpec f.outcome
  claim := claimSpec f.«class»
  assembledOutcome := outcomeSpec f.assembled_outcome
  assembledClaim := claimSpec f.assembled_class
  assembledPresent := f.assembled_present
  boundedSearch := f.bounded_search
  licensedNonparametric := f.licensed_nonparametric
  premises := f.premises
  factors := f.factors
  functional := f.functional
  estimatorMatches := f.estimator_matches
  estimatorEligible := f.estimator_eligible

set_option maxHeartbeats 2000000

open Lean Meta Elab Tactic

elab "close_consumption" : tactic => withMainContext do
  let mut lemmas : Array (TSyntax `Lean.Parser.Tactic.simpLemma) := #[]
  for d in (← getLCtx) do
    if d.isImplementationDetail || d.isAuxDecl then continue
    let ty ← instantiateMVars d.type
    if ty.isAppOfArity ``Eq 3 then
      lemmas := lemmas.push (← `(Lean.Parser.Tactic.simpLemma| $(mkIdent d.userName):term))
  if lemmas.isEmpty then
    throwError "close_consumption found no equations"
  evalTactic (← `(tactic| simp [$[$lemmas],*, compiled_product.validate.consumption_decision,
    compiled_product.validate.states_identified_claim, identificationConsumption, factsSpec,
    verdict, outcomeSpec, claimSpec, statesIdentified, bind_ok]))

theorem consumption_decision_spec (f : compiled_product.validate.ConsumptionFacts) :
    compiled_product.validate.consumption_decision f =
      ok (verdict (identificationConsumption (factsSpec f))) := by
  cases hb : f.bound
  · close_consumption
  · cases ht : f.target
    · close_consumption
    · cases hf : f.form_supported
      · close_consumption
      · cases hw : f.worlds
        · close_consumption
        · cases ha : f.assembled
          · close_consumption
          · cases hh : f.handoff
            · close_consumption
            · cases hs : f.bounded_search
              · cases ho : f.outcome
                · cases hc : f.«class»
                  · cases hl : f.licensed_nonparametric
                    · cases hp : f.assembled_present
                      · close_consumption
                      · cases hao : f.assembled_outcome <;> cases hac : f.assembled_class <;>
                          close_consumption
                    · cases hp : f.assembled_present
                      · close_consumption
                      · cases hao : f.assembled_outcome <;> cases hac : f.assembled_class
                        · cases hpr : f.premises
                          · close_consumption
                          · cases hfa : f.factors
                            · close_consumption
                            · cases hfu : f.functional
                              · close_consumption
                              · cases hm : f.estimator_matches
                                · close_consumption
                                · cases he : f.estimator_eligible <;> close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                        · close_consumption
                  · cases hp : f.assembled_present <;> cases hao : f.assembled_outcome <;>
                      cases hac : f.assembled_class <;> cases hl : f.licensed_nonparametric <;>
                      close_consumption
                  · close_consumption
                · close_consumption
                · close_consumption
                · close_consumption
                · close_consumption
                · close_consumption
              · close_consumption

end AntecedentRust.IdentificationConsumption
