import Antecedent.Compiler.Semantics

/- Consumption of a retained identification by a sealed estimator.
   The facts are the fields the decision reads. Gathering them from a product
   is not part of this rule. -/
namespace Antecedent.Compiler

inductive Consumption where
  | accepted | binding | target | form | world | assembled | handoff
  | searchExhausted | notIdentified | status | missingPremises
  | unsupported | factor | functional | estimator
  deriving DecidableEq, Repr

structure ConsumptionFacts where
  bound : Bool
  target : Bool
  formSupported : Bool
  worlds : Bool
  assembled : Bool
  handoff : Bool
  outcome : Outcome
  claim : ClaimClass
  assembledOutcome : Outcome
  assembledClaim : ClaimClass
  assembledPresent : Bool
  boundedSearch : Bool
  licensedNonparametric : Bool
  premises : Bool
  factors : Bool
  functional : Bool
  estimatorMatches : Bool
  estimatorEligible : Bool

/-- The first failing fact. Search exhaustion precedes a finished non-identification.
    A missing premise is reached only for an identified claim. -/
def identificationConsumption (f : ConsumptionFacts) : Consumption :=
  if !f.bound then .binding
  else if !f.target then .target
  else if !f.formSupported then .form
  else if !f.worlds then .world
  else if !f.assembled then .assembled
  else if !f.handoff then .handoff
  else if f.boundedSearch || f.outcome == .timedOut then .searchExhausted
  else if f.outcome == .unidentified then .notIdentified
  else if f.outcome == .unsupported || f.outcome == .numericallyInfeasible
      || f.outcome == .uncalibrated || f.claim == .unsupportedExtrapolation then .unsupported
  else if !f.licensedNonparametric || !(statesIdentified f.outcome f.claim)
      || !(f.assembledPresent && statesIdentified f.assembledOutcome f.assembledClaim) then .status
  else if !f.premises then .missingPremises
  else if !f.factors then .factor
  else if !f.functional then .functional
  else if !f.estimatorMatches then .estimator
  else if !f.estimatorEligible then .unsupported
  else .accepted

def positive : ConsumptionFacts where
  bound := true
  target := true
  formSupported := true
  worlds := true
  assembled := true
  handoff := true
  outcome := .identified
  claim := .identifiedClaim
  assembledOutcome := .identified
  assembledClaim := .identifiedClaim
  assembledPresent := true
  boundedSearch := false
  licensedNonparametric := true
  premises := true
  factors := true
  functional := true
  estimatorMatches := true
  estimatorEligible := true

theorem consumption_positive : identificationConsumption positive = .accepted := by
  decide

theorem consumption_rejects_binding :
    identificationConsumption { positive with bound := false } = .binding := by
  decide

theorem consumption_rejects_target :
    identificationConsumption { positive with target := false } = .target := by
  decide

theorem consumption_rejects_form :
    identificationConsumption { positive with formSupported := false } = .form := by
  decide

theorem consumption_rejects_world :
    identificationConsumption { positive with worlds := false } = .world := by
  decide

theorem consumption_rejects_assembled :
    identificationConsumption { positive with assembled := false } = .assembled := by
  decide

theorem consumption_rejects_handoff :
    identificationConsumption { positive with handoff := false } = .handoff := by
  decide

theorem consumption_rejects_search :
    identificationConsumption { positive with boundedSearch := true } = .searchExhausted := by
  decide

theorem consumption_rejects_timeout :
    identificationConsumption { positive with outcome := .timedOut } = .searchExhausted := by
  decide

theorem consumption_rejects_nonidentification :
    identificationConsumption { positive with
      outcome := .unidentified, claim := .modelConditional } = .notIdentified := by
  decide

/-- A search that stopped is not a finished non-identification. -/
theorem consumption_search_before_nonidentification :
    identificationConsumption { positive with
      outcome := .unidentified, claim := .modelConditional, boundedSearch := true }
      = .searchExhausted := by
  decide

theorem consumption_rejects_unsupported :
    identificationConsumption { positive with
      outcome := .unsupported, claim := .modelConditional } = .unsupported := by
  decide

theorem consumption_rejects_status :
    identificationConsumption { positive with claim := .modelConditional } = .status := by
  decide

theorem consumption_rejects_missing_premises :
    identificationConsumption { positive with premises := false } = .missingPremises := by
  decide

theorem consumption_rejects_factor :
    identificationConsumption { positive with factors := false } = .factor := by
  decide

theorem consumption_rejects_functional :
    identificationConsumption { positive with functional := false } = .functional := by
  decide

theorem consumption_rejects_estimator :
    identificationConsumption { positive with estimatorMatches := false } = .estimator := by
  decide

/-- An estimator that matches the record but cannot consume the functional is unsupported. -/
theorem consumption_rejects_ineligible :
    identificationConsumption { positive with estimatorEligible := false } = .unsupported := by
  decide

theorem when_unbound (f : ConsumptionFacts) (h : f.bound = false) :
    identificationConsumption f = .binding := by
  simp [identificationConsumption, h]

theorem when_target (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = false) :
    identificationConsumption f = .target := by
  simp [identificationConsumption, hb, ht]

theorem when_world (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = false) :
    identificationConsumption f = .world := by
  simp [identificationConsumption, hb, ht, hf, hw]

theorem when_assembled (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = true) (ha : f.assembled = false) :
    identificationConsumption f = .assembled := by
  simp [identificationConsumption, hb, ht, hf, hw, ha]

theorem when_search (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = true) (ha : f.assembled = true)
    (hh : f.handoff = true) (hs : f.boundedSearch = true) :
    identificationConsumption f = .searchExhausted := by
  simp [identificationConsumption, hb, ht, hf, hw, ha, hh, hs]

theorem when_nonidentification (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = true) (ha : f.assembled = true)
    (hh : f.handoff = true) (hs : f.boundedSearch = false) (ho : f.outcome = .unidentified) :
    identificationConsumption f = .notIdentified := by
  simp [identificationConsumption, hb, ht, hf, hw, ha, hh, hs, ho]

theorem when_missing_premises (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = true) (ha : f.assembled = true)
    (hh : f.handoff = true) (hs : f.boundedSearch = false) (ho : f.outcome = .identified)
    (hc : f.claim = .identifiedClaim) (hl : f.licensedNonparametric = true)
    (hp : f.assembledPresent = true) (hao : f.assembledOutcome = .identified)
    (hac : f.assembledClaim = .identifiedClaim) (hpr : f.premises = false) :
    identificationConsumption f = .missingPremises := by
  simp [identificationConsumption, statesIdentified, hb, ht, hf, hw, ha, hh, hs, ho, hc, hl, hp,
    hao, hac, hpr]

theorem when_unsupported (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = true) (ha : f.assembled = true)
    (hh : f.handoff = true) (hs : f.boundedSearch = false) (ho : f.outcome = .unsupported) :
    identificationConsumption f = .unsupported := by
  simp [identificationConsumption, hb, ht, hf, hw, ha, hh, hs, ho]

theorem accepted_when (f : ConsumptionFacts) (hb : f.bound = true) (ht : f.target = true)
    (hf : f.formSupported = true) (hw : f.worlds = true) (ha : f.assembled = true)
    (hh : f.handoff = true) (hs : f.boundedSearch = false) (ho : f.outcome = .identified)
    (hc : f.claim = .identifiedClaim) (hl : f.licensedNonparametric = true)
    (hp : f.assembledPresent = true) (hao : f.assembledOutcome = .identified)
    (hac : f.assembledClaim = .identifiedClaim) (hpr : f.premises = true) (hfa : f.factors = true)
    (hfu : f.functional = true) (hm : f.estimatorMatches = true) (he : f.estimatorEligible = true) :
    identificationConsumption f = .accepted := by
  simp [identificationConsumption, statesIdentified, hb, ht, hf, hw, ha, hh, hs, ho, hc, hl, hp,
    hao, hac, hpr, hfa, hfu, hm, he]

end Antecedent.Compiler
