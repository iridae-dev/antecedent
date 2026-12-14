import Antecedent.Composition

/-!
Statement standing is distinct from a declaration rank. An exact evaluation,
model-conditional statement or independent measurement may start a new chain.
For a result without new evidence the whole suffix must preserve its source.
-/
namespace Antecedent.StatementStanding

open Antecedent.Composition

inductive Own where
  | measured (record : Nat)
  | exact
  | modelConditional
  | notMeasured
  deriving DecidableEq

structure Entry where
  group : Group
  inputs : Nat
  own : Own

def effective (e : Entry) : StandingEffect :=
  if e.group.standingEffect = .preserves ∧ e.inputs > 1 then .breaks
  else e.group.standingEffect

theorem preserves_iff (e : Entry) :
    effective e = .preserves ↔ e.group.standingEffect = .preserves ∧ e.inputs ≤ 1 := by
  unfold effective
  split <;> simp_all <;> omega

def advanceStanding (previous : Own) (e : Entry) : Own :=
  if e.own = .notMeasured then
    if effective e = .preserves then previous else .notMeasured
  else e.own

def composed (entries : List Entry) (record : Option Nat) : Own :=
  match record with
  | some r => .measured r
  | none => entries.foldl advanceStanding .notMeasured

def Carries (e : Entry) : Prop :=
  e.own = .notMeasured ∧ e.group.standingEffect = .preserves ∧ e.inputs ≤ 1

def Backed (entries : List Entry) (result : Own) : Prop :=
  ∃ before e after, entries = before ++ e :: after ∧ e.own = result ∧ ∀ x ∈ after, Carries x

private theorem fold_backed (entries : List Entry) (initial result : Own)
    (ok : result ≠ .notMeasured) (out : entries.foldl advanceStanding initial = result) :
    (initial = result ∧ ∀ x ∈ entries, Carries x) ∨ Backed entries result := by
  induction entries generalizing initial with
  | nil => exact .inl ⟨out, by simp⟩
  | cons e tail ih =>
    rcases ih (advanceStanding initial e) out with ⟨head, rest⟩ | ⟨pre, a, post, eq, own, pass⟩
    · by_cases empty : e.own = .notMeasured
      · by_cases keep : effective e = .preserves
        · have first : Carries e := ⟨empty, (preserves_iff e).mp keep⟩
          exact .inl ⟨by simpa [advanceStanding, empty, keep] using head,
            List.forall_mem_cons.mpr ⟨first, rest⟩⟩
        · exact False.elim (ok (by simpa [advanceStanding, empty, keep] using head.symm))
      · exact .inr ⟨[], e, tail, rfl, by simpa [advanceStanding, empty] using head, rest⟩
    · exact .inr ⟨e :: pre, a, post, by simp [eq], own, pass⟩

/-- An operation cannot manufacture a label or change its measurement identity.
Independent output evidence explicitly replaces the previous source. -/
theorem composed_backed (entries : List Entry) (record : Option Nat) (result : Own)
    (ok : result ≠ .notMeasured) (out : composed entries record = result) :
    (∃ r, record = some r ∧ result = .measured r) ∨
    (record = none ∧ Backed entries result) := by
  cases record with
  | some r => exact .inl ⟨r, rfl, out.symm⟩
  | none =>
    exact .inr ⟨rfl, (fold_backed entries .notMeasured result ok out).resolve_left
      (fun h => ok h.1.symm)⟩

end Antecedent.StatementStanding
