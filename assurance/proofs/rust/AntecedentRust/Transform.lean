/-
The production obligation decisions of `TransformationReport::compose`, as Aeneas
translates them from Rust, equal the specification in `Antecedent.Contract`, so
the obligation rule the composition theorems are proved about is the one the
code runs.

Trusted: Charon and Aeneas translate the Rust faithfully, and the Aeneas model of
the standard-library operations the kernels use (enum discriminant reads, boolean
operations) is correct. The book that computes the decision's inputs from the
records already present and applies the decision (`ObligationBook::insert`) is
modeled (`addObligationRust`), not translated.
-/
import Aeneas
import Antecedent.Contract
import AntecedentRust.Extracted.Transform.Funs

open Aeneas Aeneas.Std Result
open AntecedentRust.Extracted.Transform
open Antecedent.Contract

namespace AntecedentRust.Transform

/-- `ObligationKind` as the specification names it. -/
def kindSpec : obligation.ObligationKind → ObligationKind
  | .UserAssertion => .userAssertion
  | .GraphicalImplication => .graphicalImplication
  | .EmpiricalDiagnostic => .empiricalDiagnostic
  | .FailedCheck => .failedCheck
  | .Uncheckable => .uncheckable
  | .CheckNotRun => .checkNotRun

/-- `AssumptionStatus` as the specification names it. -/
def statusSpec : antecedent_core.assumption.AssumptionStatus → AssumptionStatus
  | .Declared => .declared
  | .Supported => .supported
  | .Contradicted => .contradicted
  | .Untestable => .untestable

/-- `ObligationDecision` as the specification names it. -/
def decisionSpec : transform.ObligationDecision → Antecedent.Contract.ObligationDecision
  | .Skip => .skip
  | .Append => .append
  | .AppendAsDischarge => .appendAsDischarge
  | .Conflict => .conflict

/-- `obligation_conflict` is the specification's rule and never fails. -/
theorem obligation_conflict_spec (sameId sameKey : Bool) :
    transform.obligation_conflict sameId sameKey = ok (obligationConflict sameId sameKey) := by
  cases sameId <;> cases sameKey <;> simp [transform.obligation_conflict, obligationConflict]

/-- `discharge_valid` is the specification's rule and never fails. -/
theorem discharge_valid_spec (existingUnresolved incomingResolved evidencePresent sameKey : Bool) :
    transform.discharge_valid existingUnresolved incomingResolved evidencePresent sameKey =
      ok (dischargeValid existingUnresolved incomingResolved evidencePresent sameKey) := by
  cases existingUnresolved <;> cases incomingResolved <;> cases evidencePresent <;>
    cases sameKey <;> simp [transform.discharge_valid, dischargeValid]

/-- `obligation_decision` is the specification's decision and never fails. -/
theorem obligation_decision_spec (identical textOnlyDuplicate sameId sameKey incomingResolved
    keyHasUnresolved evidencePresent : Bool) :
    ∃ d, transform.obligation_decision identical textOnlyDuplicate sameId sameKey
        incomingResolved keyHasUnresolved evidencePresent = ok d ∧
      decisionSpec d = obligationDecision identical textOnlyDuplicate sameId sameKey
        incomingResolved keyHasUnresolved evidencePresent := by
  cases identical <;> cases textOnlyDuplicate <;> cases sameId <;> cases sameKey <;>
    cases incomingResolved <;> cases keyHasUnresolved <;> cases evidencePresent <;>
    simp [transform.obligation_decision, obligation_conflict_spec, discharge_valid_spec,
      obligationDecision, obligationConflict, dischargeValid, decisionSpec]

/-- `obligation_unresolved` is the specification's unresolved rule. -/
theorem obligation_unresolved_spec (k : obligation.ObligationKind)
    (s : antecedent_core.assumption.AssumptionStatus) :
    obligation.obligation_unresolved k s = ok (obligationUnresolved (kindSpec k) (statusSpec s)) := by
  cases k <;> cases s <;>
    simp [obligation.obligation_unresolved, obligation.ObligationKind.is_unresolved, kindSpec,
      statusSpec, obligationUnresolved, ObligationKind.unresolved]

/-- One incoming obligation added with the decision the production kernel returns, the kernel's
inputs computed from the records already present. -/
def addObligationRust (acc : List Obligation) (o : Obligation) : Result (List Obligation) := do
  let d ← transform.obligation_decision (acc.contains o) (textOnlyDuplicateIn acc o)
    (acc.any fun r => r.id == o.id) (acc.any fun r => r.sameKey o)
    (!o.unresolved) (acc.any fun r => r.sameKey o && r.unresolved) o.hasEvidence
  ok ((decisionSpec d).apply acc o)

/-- The production decision adds an obligation exactly as the specification does. -/
theorem addObligationRust_eq (acc : List Obligation) (o : Obligation) :
    addObligationRust acc o = ok (addObligation acc o) := by
  obtain ⟨d, hd, hspec⟩ := obligation_decision_spec (acc.contains o) (textOnlyDuplicateIn acc o)
    (acc.any fun r => r.id == o.id) (acc.any fun r => r.sameKey o)
    (!o.unresolved) (acc.any fun r => r.sameKey o && r.unresolved) o.hasEvidence
  simp only [addObligationRust, hd, bind_ok, hspec, addObligation, decisionFor]

/--
With the production decision, adding an obligation deletes no record present, and an
unresolved incoming record is kept, or an unresolved record that differs from it only in its
description stands for it.
-/
theorem rust_compose_keeps_unresolved (acc : List Obligation) (o : Obligation) :
    ∃ out, addObligationRust acc o = ok out ∧ (∀ e ∈ acc, e ∈ out) ∧
      (o.unresolved = true →
        ∃ r ∈ out, r.unresolved = true ∧ r.onlyDescriptionDiffers o = true) :=
  ⟨_, addObligationRust_eq acc o, fun e he => addObligation_keeps acc o e he,
    fun hu => addObligation_represents_unresolved acc o hu⟩

end AntecedentRust.Transform
