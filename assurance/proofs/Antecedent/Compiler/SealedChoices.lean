/-
Dispatch consumes the choices the study sealed.

A choice is frozen, supplied when execution starts, or deferred until an atom is
concrete. The sealed binding holds the frozen choices. A per-atom identifier or
estimator is not in that binding: a program that defers atom operations chooses
it when the atom is concrete. Substituting a frozen choice is refused before
the route runs. Supplying the deferred atom choice is not that substitution.
-/

namespace Antecedent.Compiler.SealedChoices

inductive Choice where
  | identifier | estimator | inference | missingness | validation | folds | resampling
  deriving DecidableEq, Repr

inductive Class where
  | frozen | supplied | deferred
  deriving DecidableEq, Repr

inductive Depth where
  | complete | atomsDeferred
  deriving DecidableEq, Repr

/-- The sealed binding's class for each choice. Atom identifier and estimator
    are deferred, so they are not fields of this binding. -/
def sealedClass : Choice → Class
  | .identifier => .frozen
  | .estimator => .frozen
  | .inference => .frozen
  | .missingness => .frozen
  | .validation => .frozen
  | .folds => .frozen
  | .resampling => .frozen

def atomClass (depth : Depth) : Choice → Class
  | .identifier => if depth = .atomsDeferred then .deferred else .frozen
  | .estimator => if depth = .atomsDeferred then .deferred else .frozen
  | choice => sealedClass choice

def admits (depth : Depth) (choice : Choice) (same : Bool) : Bool :=
  same || atomClass depth choice = .deferred

theorem frozen_substitution_refused (choice : Choice) :
    admits .complete choice false = false := by
  cases choice <;> rfl

theorem deferred_atom_choice_is_supplied (choice : Choice)
    (h : choice = .identifier ∨ choice = .estimator) :
    admits .atomsDeferred choice false = true := by
  cases h <;> subst choice <;> rfl

theorem other_choices_stay_frozen (choice : Choice)
    (h : choice ≠ .identifier ∧ choice ≠ .estimator) :
    atomClass .atomsDeferred choice = .frozen := by
  cases choice <;> simp_all [atomClass, sealedClass]

end Antecedent.Compiler.SealedChoices
