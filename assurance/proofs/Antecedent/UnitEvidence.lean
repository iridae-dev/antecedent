import Init.Data.Rat.Lemmas
import Antecedent.Composition

/- Unit records are opaque. The planner supplies occurrences, never a final record. -/
namespace Antecedent.UnitEvidence
open Antecedent.Composition

structure Step (α : Type) where
  group : Group
  inputs : Nat
  evidence : α

variable {α β : Type}

def effective (s : Step α) : StandingEffect :=
  if s.group.standingEffect = .preserves ∧ s.inputs ≠ 1 then .breaks
  else s.group.standingEffect

theorem preserves_iff (s : Step α) :
    effective s = .preserves ↔ s.group.standingEffect = .preserves ∧ s.inputs = 1 := by
  unfold effective
  split <;> simp_all

def trail (xs : List (Step α)) : List (α × StandingEffect) :=
  xs.foldl (fun acc s => acc ++ [(s.evidence, effective s)]) []

theorem retained (xs : List (Step α)) :
    (trail xs).map Prod.fst = xs.map Step.evidence := by
  have aux (acc : List (α × StandingEffect)) :
      (xs.foldl (fun a s => a ++ [(s.evidence, effective s)]) acc).map Prod.fst =
        acc.map Prod.fst ++ xs.map Step.evidence := by
    induction xs generalizing acc with
    | nil => simp
    | cons s xs ih => simp only [List.foldl_cons, ih, List.map_append, List.append_assoc, List.map_cons, List.map_nil, List.cons_append, List.nil_append]
  exact aux []

/-- Exact rational arithmetic on bounds. A join requires a justified sum
inequality, e.g. independent inputs. There is no rule inferring independence. -/
inductive Plan where
  | source (actual eps : Rat)
  | step (input : Plan) (actual k eps : Rat)
  | join (left right : Plan) (actual : Rat)

def Plan.error : Plan → Rat
  | .source a _ | .step _ a _ _ | .join _ _ a => a

def Plan.bound : Plan → Rat
  | .source _ eps => eps
  | .step x _ k eps => k * x.bound + eps
  | .join x y _ => x.bound + y.bound

def Plan.valid : Plan → Prop
  | .source a eps => a ≤ eps
  | .step x a k eps => x.valid ∧ 0 ≤ k ∧ a ≤ k * x.error + eps
  | .join x y a => x.valid ∧ y.valid ∧ a ≤ x.error + y.error

theorem propagated (p : Plan) (h : p.valid) : p.error ≤ p.bound := by
  induction p with
  | source _ _ => exact h
  | step x a k eps ih =>
    obtain ⟨hx, hk, ha⟩ := h
    exact Rat.le_trans ha (Rat.add_le_add_right.mpr
      (Rat.mul_le_mul_of_nonneg_left (ih hx) hk))
  | join x y a ix iy =>
    obtain ⟨hx, hy, ha⟩ := h
    exact Rat.le_trans ha (Rat.le_trans (Rat.add_le_add_right.mpr (ix hx))
      (Rat.add_le_add_left.mpr (iy hy)))

/-- Without a justified transfer, ordinary downstream steps cannot recover a bound.
Terminal conformal coverage is a separate statement at its own coordinate. -/
def carry (x : Option β) (f : Option (β → β)) := f.bind (fun g => x.map g)

theorem unavailable (xs : List (Option (β → β))) :
    xs.foldl carry none = none := by
  induction xs with
  | nil => rfl
  | cons f xs ih => cases f <;> exact ih

theorem missing_transfer (pre post : List (Option (β → β))) (b : Option β) :
    (pre ++ none :: post).foldl carry b = none := by
  rw [List.foldl_append]
  exact unavailable post

end Antecedent.UnitEvidence
