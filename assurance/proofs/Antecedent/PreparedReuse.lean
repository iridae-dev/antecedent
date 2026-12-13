import Lean

/-!
Reuse of a prepared study after branching, retargeting, rebinding, or an assumption change.

The operations are the production ones:

* `branch` is `PreparedStudy::rebind_data`. The modality must be tabular and the schema must
  be the prepare-time schema. The same source keeps the checked fit. A different source
  clears it: preparation retains no old fitted law.
* `rebind` is `PreparedStudy::rebind_series`. The modality must be a series and the schema
  must match. A different source clears the fit.
* `retarget` is `PreparedStudy::retarget`. An illegal `depends_on` refuses and leaves the
  study. A legal retarget to a different target clears the fit.
* `changeAssumption` is the assumption clause of `CheckedLinearOperation::check_checked_target`.
  A different assumption set clears the fit.
* `prepare` binds a fit to the dependencies the study has now.
* `reuse` is that same check: the retained fit is executable only when its source, assumptions
  and target are the study's.

A refused operation leaves the study as it is. After any relevant dependency change, `reuse`
is refused, for a sequence of any length, until a later `prepare`.
-/

namespace Antecedent.PreparedReuse

inductive Modality where
  | tabular
  | series
  deriving DecidableEq, Repr

structure Deps where
  source : Nat
  assumptions : Nat
  target : Nat
  deriving DecidableEq, Repr

structure State where
  modality : Modality
  schema : Nat
  deps : Deps
  fit : Option Deps
  deriving DecidableEq, Repr

inductive Refusal where
  | schemaMismatch
  | modalityMismatch
  | retargetRefused
  | reuseRefused
  deriving DecidableEq, Repr

inductive Op where
  | prepare
  | branch (source schema : Nat)
  | rebind (source schema : Nat)
  | retarget (target : Nat) (legal : Bool)
  | changeAssumption (assumptions : Nat)
  | reuse
  deriving DecidableEq, Repr

def State.current (s : State) : Bool :=
  decide (s.fit = some s.deps)

def step (s : State) : Op → Except Refusal State
  | .prepare => .ok { s with fit := some s.deps }
  | .branch source schema =>
    if s.modality ≠ .tabular then .error .modalityMismatch
    else if schema ≠ s.schema then .error .schemaMismatch
    else
      .ok { s with
        deps := { s.deps with source := source }
        fit := if source = s.deps.source then s.fit else none }
  | .rebind source schema =>
    if s.modality ≠ .series then .error .modalityMismatch
    else if schema ≠ s.schema then .error .schemaMismatch
    else
      .ok { s with
        deps := { s.deps with source := source }
        fit := if source = s.deps.source then s.fit else none }
  | .retarget target legal =>
    if !legal then .error .retargetRefused
    else
      .ok { s with
        deps := { s.deps with target := target }
        fit := if target = s.deps.target then s.fit else none }
  | .changeAssumption assumptions =>
    .ok { s with
      deps := { s.deps with assumptions := assumptions }
      fit := if assumptions = s.deps.assumptions then s.fit else none }
  | .reuse =>
    if s.fit = some s.deps then .ok s else .error .reuseRefused

/-- Accepted operations that move source, assumptions, or target. -/
def moves (s : State) : Op → Prop
  | .branch source schema =>
      s.modality = .tabular ∧ schema = s.schema ∧ source ≠ s.deps.source
  | .rebind source schema =>
      s.modality = .series ∧ schema = s.schema ∧ source ≠ s.deps.source
  | .retarget target legal => legal = true ∧ target ≠ s.deps.target
  | .changeAssumption assumptions => assumptions ≠ s.deps.assumptions
  | .prepare | .reuse => False

def exec (s : State) : List Op → State
  | [] => s
  | op :: rest =>
    match step s op with
    | .error _ => exec s rest
    | .ok s' => exec s' rest

theorem reuse_ok_iff (s : State) : step s .reuse = .ok s ↔ s.fit = some s.deps := by
  simp [step]

theorem reuse_refused_iff (s : State) :
    step s .reuse = .error .reuseRefused ↔ s.fit ≠ some s.deps := by
  simp [step]

theorem reuse_after_relevant_dependency_change (s s' : State) (op : Op)
    (h : step s op = .ok s') (hm : moves s op) :
    step s' .reuse = .error .reuseRefused := by
  cases op with
  | prepare | reuse => simp [moves] at hm
  | branch source schema =>
    simp [moves] at hm
    obtain ⟨hmod, hschema, hsource⟩ := hm
    simp [step, hmod, hschema, hsource] at h
    subst h
    simp [reuse_refused_iff]
  | rebind source schema =>
    simp [moves] at hm
    obtain ⟨hmod, hschema, hsource⟩ := hm
    simp [step, hmod, hschema, hsource] at h
    subst h
    simp [reuse_refused_iff]
  | retarget target legal =>
    simp [moves] at hm
    obtain ⟨hlegal, htarget⟩ := hm
    simp [step, hlegal, htarget] at h
    subst h
    simp [reuse_refused_iff]
  | changeAssumption assumptions =>
    simp [moves] at hm
    simp [step, hm] at h
    subst h
    simp [reuse_refused_iff]

/-- The same fact at every state a sequence reaches, which is every finite length. -/
theorem reuse_after_relevant_dependency_change_any_length (s0 : State) (ops : List Op)
    (op : Op) (s' : State) (h : step (exec s0 ops) op = .ok s') (hm : moves (exec s0 ops) op) :
    step s' .reuse = .error .reuseRefused :=
  reuse_after_relevant_dependency_change (exec s0 ops) s' op h hm

/-- A refused operation is not a new state: the caller keeps the study it had. -/
theorem refused_is_error (s : State) (op : Op) (r : Refusal) (h : step s op = .error r) :
    ¬ ∃ s', step s op = .ok s' := by
  intro ⟨_, hok⟩
  simp [h] at hok

end Antecedent.PreparedReuse
