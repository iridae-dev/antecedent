import Antecedent.Identity

/- Scientific equality for keyed declarations and labelled endpoint pairs.
   Reuse the canonical stream and order laws. No assumptions about hashing. -/
namespace Antecedent.ScientificIdentity

open Antecedent.Identity

variable {K V N L : Type}

private theorem unique_pairs (xs : List (K × V)) (h : (xs.map Prod.fst).Nodup) :
    xs.Nodup := by
  induction xs with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.nodup_cons] at h
    exact List.nodup_cons.mpr ⟨fun hp => h.1 (List.mem_map_of_mem hp), ih h.2⟩

/-- Admitted keyed masses are a finite function. Membership of the whole
association, rather than membership of each projection, decides equality. -/
theorem keyed_iff (o : TotalOrder (K × V)) (xs ys : List (K × V))
    (hx : (xs.map Prod.fst).Nodup) (hy : (ys.map Prod.fst).Nodup) :
    encodeSet o xs = encodeSet o ys ↔ ∀ k v, (k, v) ∈ xs ↔ (k, v) ∈ ys := by
  rw [encodeSet_eq_iff, List.perm_ext_iff_of_nodup (unique_pairs xs hx) (unique_pairs ys hy)]
  exact ⟨fun h k v => h (k, v), fun h p => h p.1 p.2⟩

theorem reassignment_changes (o : TotalOrder (K × V)) (k l : K) (u v : V)
    (keys : k ≠ l) (values : u ≠ v) :
    encodeSet o [(k, u), (l, v)] ≠ encodeSet o [(k, v), (l, u)] := by
  intro eq
  have h := (encodeSet_inj o eq).mem_iff.mp
    (show (k, u) ∈ [(k, u), (l, v)] by simp)
  simp [keys, values] at h

/-- Directed and bidirected endpoints occupy different roles. Bidirected
pairs are oriented by the caller before applying this theorem. -/
theorem edge_roles_iff (o : TotalOrder (L × L)) (d b d' b' : List (L × L)) :
    encodeTwo o d b = encodeTwo o d' b' ↔ d.Perm d' ∧ b.Perm b' := by
  refine ⟨encodeTwo_inj o, ?_⟩
  rintro ⟨hd, hb⟩
  unfold encodeTwo
  rw [encodeSet_perm o hd, encodeSet_perm o hb]

/-- Reindexing dense nodes cannot change the labelled edge stream if the
label of each endpoint follows that reindexing. Traversal order may change. -/
theorem reindex_edges (o : TotalOrder (L × L)) (lab lab' : N → L) (move : N → N)
    (stable : ∀ i, lab' (move i) = lab i)
    (xs ys : List (N × N)) (reindex : (xs.map (Prod.map move move)).Perm ys) :
    encodeSet o (xs.map (Prod.map lab lab)) = encodeSet o (ys.map (Prod.map lab' lab')) := by
  have h := reindex.map (Prod.map lab' lab')
  have same : Prod.map lab' lab' ∘ Prod.map move move = Prod.map lab lab := by
    funext p
    simp [Prod.map, stable]
  rw [List.map_map, same] at h
  exact encodeSet_perm o h

end Antecedent.ScientificIdentity
