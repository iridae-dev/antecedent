/- The exact arithmetic premises of the scalar affine external-value gate.
   The production implementation uses Float and a numerical tolerance. -/
import Std.Tactic

namespace Antecedent.ProspectiveValues

abbrev WeightedState := Int × Int

def mass : List WeightedState → Int :=
  List.foldr (fun row total => row.1 + total) 0

def moment (f : Int → Int) : List WeightedState → Int :=
  List.foldr (fun row total => row.1 * f row.2 + total) 0

/-- Every action uses the same weighted first moment of the state. -/
theorem affine_moment (rows : List WeightedState) (a b : Int) :
    moment (fun x => a + b * x) rows =
      mass rows * a + b * moment id rows := by
  induction rows with
  | nil => simp [moment, mass]
  | cons row rest ih =>
    simp only [moment, mass, List.foldr_cons, id_eq] at *
    rw [ih]
    simp only [Int.mul_add, Int.add_mul, ← Int.mul_assoc]
    rw [Int.mul_comm b row.1]
    omega

/-- A nonnegative weighted moment stays within the support bounds, scaled by mass. -/
theorem moment_supported (rows : List WeightedState) (lo hi : Int)
    (h : ∀ row ∈ rows, 0 ≤ row.1 ∧ lo ≤ row.2 ∧ row.2 ≤ hi) :
    mass rows * lo ≤ moment id rows ∧ moment id rows ≤ mass rows * hi := by
  induction rows with
  | nil => simp [moment, mass]
  | cons row rest ih =>
    have hr := h row (by simp)
    obtain ⟨hl, hh⟩ := ih (fun r hm => h r (List.mem_cons_of_mem _ hm))
    have hrl := Int.mul_le_mul_of_nonneg_left hr.2.1 hr.1
    have hrh := Int.mul_le_mul_of_nonneg_left hr.2.2 hr.1
    simp only [moment, mass, List.foldr_cons, id_eq, Int.add_mul] at *
    omega

/-- One branch cannot increase the positive part of the mean above the mean of
    the positive parts. Summing this bound across branches gives the stop-loss
    comparisons with the prior when their weighted state masses reproduce it. -/
theorem positive_moment_bound (rows : List WeightedState) (cutoff : Int)
    (h : ∀ row ∈ rows, 0 ≤ row.1) :
    max 0 (moment (fun x => x - cutoff) rows) ≤
      moment (fun x => max 0 (x - cutoff)) rows := by
  induction rows with
  | nil => simp [moment]
  | cons row rest ih =>
    have hr := h row (by simp)
    have ht := ih (fun r hm => h r (List.mem_cons_of_mem _ hm))
    have hs := Int.mul_le_mul_of_nonneg_left
      (Int.le_max_right 0 (row.2 - cutoff)) hr
    have hn := Int.mul_nonneg hr (Int.le_max_left 0 (row.2 - cutoff))
    simp only [moment, List.foldr_cons] at *
    omega

end Antecedent.ProspectiveValues
