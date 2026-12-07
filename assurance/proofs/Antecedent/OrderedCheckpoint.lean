/- A compiled operation's retained prefix indexes a contiguous sequence of work units. -/
import Std.Tactic

namespace Antecedent.OrderedCheckpoint

def nextEnd (done work total : Nat) : Nat := min total (done + work)

/-- Advancing a prefix preserves the same ordered work units as uninterrupted execution. -/
theorem advance_preserves_order (done work total : Nat) (h : done ≤ total) :
    List.range' 0 done ++ List.range' done (nextEnd done work total - done) =
      List.range' 0 (nextEnd done work total) := by
  have hend : done ≤ nextEnd done work total := Nat.le_min.mpr ⟨h, Nat.le_add_right ..⟩
  have hsum : done + (nextEnd done work total - done) = nextEnd done work total := by omega
  simpa [hsum] using
    (List.range'_append (s := 0) (m := done) (n := nextEnd done work total - done) (step := 1))

/-- No stream in the resumed suffix already occurs in the retained prefix. -/
theorem suffix_disjoint (done work total index : Nat)
    (previous : index ∈ List.range' 0 done)
    (following : index ∈ List.range' done (nextEnd done work total - done)) : False := by
  obtain ⟨i, hi, he⟩ := List.mem_range'.mp previous
  obtain ⟨j, _, hj⟩ := List.mem_range'.mp following
  simp at he hj
  omega

/-- Reaching completion gives exactly the declared number of work units. -/
theorem completion_has_full_range (done work total : Nat)
    (h : done ≤ total) (complete : nextEnd done work total = total) :
    List.range' 0 done ++ List.range' done (nextEnd done work total - done) =
      List.range' 0 total := by
  rw [advance_preserves_order done work total h, complete]

end Antecedent.OrderedCheckpoint
