/-
An abstract model of a proposal's retained producer requirement. Identities and
coordinates are opaque values; list equality means exact ordered equality.
This does not prove that the implementation performs these checks, that a
producer is truthful, or any property of serialization, hashes or floating point.
-/
import Std.Tactic

namespace Antecedent.ProposalBinding

inductive Representation where
  | mean | marginalDraws | jointDraws
  deriving DecidableEq

inductive SampleRule where
  | exact | upToPlanned
  deriving DecidableEq

structure Requirement (Identity Coordinate : Type) where
  protocol : Identity
  coordinates : List Coordinate
  representation : Representation
  sampleRule : SampleRule
  cap : Nat

structure Offered (Identity Coordinate : Type) where
  protocol : Identity
  coordinates : List Coordinate
  representation : Representation
  enrolled : Nat

def countAdmissible (rule : SampleRule) (cap enrolled : Nat) : Prop :=
  0 < enrolled ∧ enrolled ≤ cap ∧ (rule = .exact → enrolled = cap)

def admitted {Identity Coordinate : Type} (r : Requirement Identity Coordinate)
    (o : Offered Identity Coordinate) : Prop :=
  r.protocol = o.protocol ∧ r.coordinates = o.coordinates ∧
  r.representation = o.representation ∧ countAdmissible r.sampleRule r.cap o.enrolled

/-- A model admission preserves the protocol, ordered coordinates and representation. -/
theorem admitted_preserves_binding {Identity Coordinate : Type}
    (r : Requirement Identity Coordinate) (o : Offered Identity Coordinate)
    (h : admitted r o) : r.protocol = o.protocol ∧ r.coordinates = o.coordinates ∧
      r.representation = o.representation := by
  exact ⟨h.1, h.2.1, h.2.2.1⟩

/-- Substituting any unequal ordered coordinate list is refused. -/
theorem changed_coordinates_refused {Identity Coordinate : Type}
    (r : Requirement Identity Coordinate) (o : Offered Identity Coordinate)
    (different : r.coordinates ≠ o.coordinates) : ¬ admitted r o := by
  intro h
  exact different h.2.1

/-- A different representation cannot satisfy the same requirement. -/
theorem changed_representation_refused {Identity Coordinate : Type}
    (r : Requirement Identity Coordinate) (o : Offered Identity Coordinate)
    (different : r.representation ≠ o.representation) : ¬ admitted r o := by
  intro h
  exact different h.2.2.1

/-- Exact enrollment is positive and equals the planned cap. -/
theorem exact_count_iff (cap enrolled : Nat) :
    countAdmissible .exact cap enrolled ↔ 0 < enrolled ∧ enrolled = cap := by
  simp [countAdmissible]
  omega

/-- A capped enrollment is positive and does not exceed the planned cap. -/
theorem capped_count_iff (cap enrolled : Nat) :
    countAdmissible .upToPlanned cap enrolled ↔ 0 < enrolled ∧ enrolled ≤ cap := by
  simp [countAdmissible]

/-- Every admissible count lies in the same positive bounded interval. -/
theorem count_within_cap (rule : SampleRule) (cap enrolled : Nat)
    (h : countAdmissible rule cap enrolled) : 0 < enrolled ∧ enrolled ≤ cap := by
  exact ⟨h.1, h.2.1⟩

end Antecedent.ProposalBinding
