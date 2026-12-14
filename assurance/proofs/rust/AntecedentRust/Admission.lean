/-
The production admission kernel, as Aeneas translates it, is the composition rule
in `Antecedent.Composition`. `check_fails` decides one declaration check.
`admits` is the predicate on an operation.
-/
import Aeneas
import Antecedent.Composition
import AntecedentRust.Extracted.Admission.Funs

open Aeneas Aeneas.Std Result
open AntecedentRust.Extracted.Admission
open Antecedent.Composition

namespace AntecedentRust.Admission

/-- `KernelOp` as the composition rule names it. -/
def opSpec : result_law.admission.KernelOp → Operation
  | .Transport => .transport
  | .Condition => .condition
  | .RollForward => .rollForward
  | .Nowcast => .nowcast
  | .Aggregate => .aggregate
  | .Reconcile => .reconcile
  | .Stack => .stack
  | .Intervene => .intervene
  | .Counterfactual => .counterfactual
  | .Interval => .interval
  | .Assess => .assess
  | .Decide => .decide
  | .Attribute => .attribute

/-- `KernelCheck` as the composition rule names it. -/
def checkSpec : result_law.admission.KernelCheck → KCheck
  | .ConditionalLaw => .conditionalLaw
  | .InterventionLaw => .interventionLaw
  | .LinearMap => .linearMap
  | .MeanOrQuantile => .meanOrQuantile
  | .QuantileOrCdf => .quantileOrCdf
  | .ModelBacked => .modelBacked
  | .ReadingInterventional => .readingInterventional
  | .SubjectOutcome => .subjectOutcome
  | .BasisPredictive => .basisPredictive

/-- `KernelFacts` as the composition rule names them. -/
def factsSpec (facts : result_law.admission.KernelFacts) : KFacts :=
  { conditionalLaw := facts.conditional_law
    interventionLaw := facts.intervention_law
    linearMap := facts.linear_map
    mean := facts.mean
    quantile := facts.quantile
    cdf := facts.cdf
    modelBacked := facts.model_backed
    readingInterventional := facts.reading_interventional
    subjectOutcome := facts.subject_outcome
    basisPredictive := facts.basis_predictive }

/-- `check_fails` is the composition rule's check and never fails. -/
theorem check_fails_spec (check : result_law.admission.KernelCheck)
    (facts : result_law.admission.KernelFacts) :
    result_law.admission.check_fails check facts =
      ok (checkFails (checkSpec check) (factsSpec facts)) := by
  cases check <;>
    cases hm : facts.mean <;> cases hq : facts.quantile <;> cases hc : facts.cdf <;>
    simp [result_law.admission.check_fails, checkFails, checkSpec, factsSpec, bind_ok, hm, hq, hc]

/-- `admits` is the composition rule's predicate and never fails. -/
theorem admits_spec (op : result_law.admission.KernelOp)
    (facts : result_law.admission.KernelFacts) :
    result_law.admission.admits op facts =
      ok (admitsBool (opSpec op) (factsSpec facts)) := by
  cases op <;>
    cases hm : facts.mean <;> cases hq : facts.quantile <;> cases hc : facts.cdf <;>
    cases hr : facts.reading_interventional <;> cases hs : facts.subject_outcome <;>
    cases hb : facts.basis_predictive <;>
    simp [result_law.admission.admits, result_law.admission.check_fails, admitsBool, checkFails,
      opSpec, factsSpec, bind_ok, hm, hq, hc, hr, hs, hb]

/-- The remaining adapter obligation is that the Rust facts describe this declaration. -/
theorem admits_declaration (op : result_law.admission.KernelOp)
    (facts : result_law.admission.KernelFacts) (d : Decl)
    (projection : factsSpec facts = factsOf d) :
    result_law.admission.admits op facts = ok true ↔ admits (opSpec op) d := by
  rw [admits_spec, projection, Result.ok.injEq, projection_iff]

theorem model_based_declaration (facts : result_law.admission.KernelFacts) (d : Decl)
    (projection : factsSpec facts = factsOf d) :
    result_law.admission.check_fails .QuantileOrCdf facts = ok false ↔
      admitsGroup .modelBased d := by
  rw [check_fails_spec, projection, Result.ok.injEq, ← accepts_iff]
  simp [accepts, checkSpec]

end AntecedentRust.Admission
