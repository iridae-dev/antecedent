import Antecedent.Composition
import Antecedent.ArtifactAuthority

/-
Admission of one action outcome.

The reading, subject and basis of a single-world port are the composition rule's
decide check (`admits` / `admitsBool`), which the translated admission kernel implements.
A cross-world port is a counterfactual reading with one disturbance coupling; it is not
an interventional decide check. Regime, population and the other coordinates are the
asked quantity. An observational law is admitted only when ignorability and positivity
are both bound to that population, those regimes and that conditioning, and the
standing rank is not raised. Withdrawing the evidence refuses current use. The stored
declaration still answers the same port, so historical verification still succeeds.
-/

namespace Antecedent.Compiler.DecisionInputs

open Antecedent.Composition
open Antecedent.ArtifactAuthority

/-- The world an action outcome reads. Regime `0` is the observed regime. -/
inductive World where
  | interventional (regime : Nat)
  | counterfactual (regime : Nat) (coupling : Nat)
  deriving DecidableEq, Repr

def World.reading : World → Reading
  | .interventional _ => .interventional
  | .counterfactual _ _ => .counterfactual

def World.regime : World → Nat
  | .interventional regime => regime
  | .counterfactual regime _ => regime

def World.coupling : World → Option Nat
  | .interventional _ => none
  | .counterfactual _ coupling => some coupling

/-- Population, regime and the other coordinates of one outcome column. -/
structure Coord where
  population : Nat
  regime : Nat
  variableId : Nat
  horizon : Nat
  functional : Nat
  conditioning : Nat
  deriving DecidableEq, Repr

/-- Ignorability and positivity bound to one population, the regimes they license,
    and the conditioning of the columns. -/
structure BoundPremises where
  ignorability : Bool
  positivity : Bool
  population : Nat
  regimes : List Nat
  conditioning : Nat
  deriving DecidableEq, Repr

/-- Evidence offered to one port. `coupling` is the disturbance coupling of a
    counterfactual reading. -/
structure Offered where
  decl : Decl
  coord : Coord
  coupling : Option Nat
  premises : Option BoundPremises

/-- What the action asks. -/
structure Asked where
  world : World
  coord : Coord
  targetPopulation : Nat
  priorCoupling : Option Nat
  deriving DecidableEq, Repr

def premisesBound (p : BoundPremises) (coord : Coord) (regime : Nat) : Bool :=
  p.ignorability && p.positivity &&
    (p.population == coord.population) &&
    (p.conditioning == coord.conditioning) &&
    p.regimes.contains regime

/-- Ignorability without positivity does not supply the reading. Positivity alone is
    a different premise and does not block a reading the declaration already has. -/
def bridgeComplete : Option BoundPremises → Bool
  | none => true
  | some p => !p.ignorability || p.positivity

/-- An observational column is licensed in the action's regime only by the bound
    premises. A declaration that already names its regime keeps that column. -/
def licensedCoord (o : Offered) (a : Asked) : Coord :=
  if o.decl.reading = .observational then { o.coord with regime := a.world.regime } else o.coord

/-- The declaration the port reads. `none` is a refusal. -/
def effective? (o : Offered) (a : Asked) : Option Decl :=
  if o.decl.reading = .observational then
    match o.premises with
    | none => none
    | some p =>
      if premisesBound p o.coord a.world.regime then
        some { o.decl with
          reading := a.world.reading
          subjectOutcome := true
          basisPredictive := true
          regime := a.world.regime }
      else none
  else if bridgeComplete o.premises then some o.decl else none

def couplingOk (o : Offered) (a : Asked) : Bool :=
  match a.world.coupling with
  | none => true
  | some coupling =>
      o.coupling == some coupling &&
        match a.priorCoupling with
        | none => true
        | some prior => prior == coupling

/-- Single-world reading, subject and basis are the decide kernel. A cross-world
    port names a counterfactual reading instead, and still requires an outcome of a
    predictive basis. -/
def kernelOk (d : Decl) (a : Asked) : Bool :=
  decide (d.reading = a.world.reading) && d.subjectOutcome && d.basisPredictive &&
    match a.world with
    | .interventional _ => admitsBool .decide (factsOf d)
    | .counterfactual _ _ => true

def admittedBool (o : Offered) (a : Asked) : Bool :=
  match effective? o a with
  | none => false
  | some d =>
      kernelOk d a &&
        (licensedCoord o a == a.coord) &&
        (a.coord.population == a.targetPopulation) &&
        (a.coord.regime == a.world.regime) &&
        couplingOk o a &&
        decide (d.standing ≤ o.decl.standing)

def admitted (o : Offered) (a : Asked) : Prop := admittedBool o a = true

/-- How the same port is presented. Composition appends the condition operation's
    obligations and does not change the fields this predicate reads. Robust and
    retained presentations carry the same declaration. -/
inductive Form where
  | direct
  | composed
  | robust
  | retained
  deriving DecidableEq, Repr

def present : Form → Offered → Offered
  | .direct, o => o
  | .composed, o =>
      { o with
        decl := { apply (.defaultOp .condition) o.decl with obligations := o.decl.obligations } }
  | .robust, o => o
  | .retained, o => o

theorem present_keeps (f : Form) (o : Offered) :
    (present f o).decl.reading = o.decl.reading ∧
    (present f o).decl.subjectOutcome = o.decl.subjectOutcome ∧
    (present f o).decl.basisPredictive = o.decl.basisPredictive ∧
    (present f o).decl.modelBacked = o.decl.modelBacked ∧
    (present f o).decl.regime = o.decl.regime ∧
    (present f o).decl.standing = o.decl.standing ∧
    (present f o).coord = o.coord ∧
    (present f o).coupling = o.coupling ∧
    (present f o).premises = o.premises := by
  cases f <;>
    simp [present, apply, nextReading, nextRegime, nextStanding, Group.standingEffect, StandingEffect.of, Group.op]

theorem condition_reading (d : Decl) :
    (apply (.defaultOp .condition) d).reading = d.reading := by
  simp [apply, nextReading, Group.op]

theorem condition_standing (d : Decl) :
    (apply (.defaultOp .condition) d).standing = d.standing := by
  simp [apply, nextStanding, Group.standingEffect, StandingEffect.of, Group.op]

theorem condition_subject (d : Decl) :
    (apply (.defaultOp .condition) d).subjectOutcome = d.subjectOutcome ∧
    (apply (.defaultOp .condition) d).basisPredictive = d.basisPredictive ∧
    (apply (.defaultOp .condition) d).modelBacked = d.modelBacked ∧
    (apply (.defaultOp .condition) d).ops = d.ops := by
  simp [apply]

theorem composed_decl (d : Decl) :
    { apply (.defaultOp .condition) d with obligations := d.obligations } = d := by
  simp [apply, nextReading, nextRegime, nextStanding, Group.standingEffect, StandingEffect.of, Group.op]

theorem forms_agree (f : Form) (o : Offered) (a : Asked) :
    admittedBool (present f o) a = admittedBool o a := by
  cases f with
  | direct | robust | retained => rfl
  | composed => simp [present, composed_decl]

theorem observational_without_bridge (o : Offered) (a : Asked)
    (hr : o.decl.reading = .observational) (hp : o.premises = none) :
    admittedBool o a = false := by
  simp [admittedBool, effective?, hr, hp]

theorem decide_does_not_raise (d : Decl) :
    (apply (.defaultOp .decide) d).standing ≤ d.standing :=
  apply_standing _ _

theorem licensed_does_not_raise (o : Offered) (a : Asked) (d : Decl)
    (h : effective? o a = some d) : d.standing = o.decl.standing := by
  unfold effective? at h
  by_cases hr : o.decl.reading = .observational
  · simp [hr] at h
    cases hp : o.premises with
    | none => simp [hp] at h
    | some p =>
      simp [hp] at h
      by_cases hb : premisesBound p o.coord a.world.regime = true
      · simp [hb] at h
        rw [← h]
      · simp [hb] at h
  · simp [hr] at h
    by_cases hb : bridgeComplete o.premises = true
    · simp [hb] at h
      rw [← h]
    · simp [hb] at h

theorem and_true {a b : Bool} (h : a && b = true) : a = true ∧ b = true := by
  cases a <;> cases b <;> simp_all

theorem admitted_respects (o : Offered) (a : Asked) (d : Decl)
    (h : admitted o a) (he : effective? o a = some d) :
    d.reading = a.world.reading ∧ d.subjectOutcome = true ∧ d.basisPredictive = true ∧
    licensedCoord o a = a.coord ∧ a.coord.population = a.targetPopulation ∧
    a.coord.regime = a.world.regime ∧ couplingOk o a = true ∧
    d.standing ≤ o.decl.standing := by
  simp only [admitted, admittedBool, he] at h
  obtain ⟨hrest, hstanding⟩ := and_true h
  obtain ⟨hrest, hcoupling⟩ := and_true hrest
  obtain ⟨hrest, hregime⟩ := and_true hrest
  obtain ⟨hrest, hpop⟩ := and_true hrest
  obtain ⟨hk, hcoord⟩ := and_true hrest
  simp only [kernelOk] at hk
  obtain ⟨hrest, _hkernel⟩ := and_true hk
  obtain ⟨hrest, hbasis⟩ := and_true hrest
  obtain ⟨hreading, hsubject⟩ := and_true hrest
  have hreading' : d.reading = a.world.reading := of_decide_eq_true hreading
  have hcoord' : licensedCoord o a = a.coord := of_decide_eq_true hcoord
  have hpop' : a.coord.population = a.targetPopulation := of_decide_eq_true hpop
  have hregime' : a.coord.regime = a.world.regime := of_decide_eq_true hregime
  have hstanding' : d.standing ≤ o.decl.standing := of_decide_eq_true hstanding
  exact ⟨hreading', hsubject, hbasis, hcoord', hpop', hregime', hcoupling, hstanding'⟩

theorem interventional_uses_decide_kernel (o : Offered) (a : Asked) (d : Decl) (regime : Nat)
    (hw : a.world = .interventional regime) (he : effective? o a = some d)
    (h : admitted o a) : admits .decide d := by
  simp only [admitted, admittedBool, he, hw, kernelOk] at h
  obtain ⟨hrest, _⟩ := and_true h
  obtain ⟨hrest, _⟩ := and_true hrest
  obtain ⟨hrest, _⟩ := and_true hrest
  obtain ⟨hrest, _⟩ := and_true hrest
  obtain ⟨hk, _⟩ := and_true hrest
  obtain ⟨_hrest, hkernel⟩ := and_true hk
  exact (projection_iff .decide d).mp hkernel

/-- Current reuse is refused after withdrawal. The offered port is unchanged, so a
    historical check of that port still succeeds. -/
theorem withdrawal_invalidates_current_use (o : Offered) (a : Asked) (s : State) (bytes : Nat)
    (hstore : s.stored = some bytes) (hadmit : admitted o a) :
    step { s with withdrawn := true, planStale := true } .reuseCurrent = .error .currentRefused ∧
      step { s with withdrawn := true, planStale := true } .replay =
        .ok { s with withdrawn := true, planStale := true } ∧
      admitted o a := by
  exact ⟨(withdrawal_blocks_current_reuse_and_replay_holds s bytes hstore).1,
    (withdrawal_blocks_current_reuse_and_replay_holds s bytes hstore).2, hadmit⟩

def obsCoord : Coord :=
  { population := 1, regime := 0, variableId := 7, horizon := 0, functional := 1, conditioning := 3 }

def askedCoord : Coord := { obsCoord with regime := 2 }

def boundPair : BoundPremises :=
  { ignorability := true, positivity := true, population := 1, regimes := [2], conditioning := 3 }

def observationalOffer : Offered :=
  { decl :=
      { ops := [], modelBacked := false, reading := .observational, subjectOutcome := true,
        basisPredictive := true, regime := 0, obligations := [], standing := 3 }
    coord := obsCoord, coupling := none, premises := some boundPair }

def askedInterventional : Asked :=
  { world := .interventional 2, coord := askedCoord, targetPopulation := 1, priorCoupling := none }

def nativeOffer : Offered :=
  { decl :=
      { observationalOffer.decl with reading := .interventional, regime := 2, standing := 3 }
    coord := askedCoord, coupling := none, premises := none }

def askedCounterfactual : Asked :=
  { world := .counterfactual 2 9, coord := askedCoord, targetPopulation := 1, priorCoupling := none }

def coupledOffer : Offered :=
  { nativeOffer with
    decl := { nativeOffer.decl with reading := .counterfactual }
    coupling := some 9 }

theorem bridge_matches : admittedBool observationalOffer askedInterventional = true := by
  decide

theorem bare_observational_mismatches :
    admittedBool { observationalOffer with premises := none } askedInterventional = false := by
  decide

theorem positivity_missing_mismatches :
    admittedBool
      { observationalOffer with
        premises := some { boundPair with positivity := false } }
      askedInterventional = false := by
  decide

theorem population_mismatches :
    admittedBool observationalOffer { askedInterventional with targetPopulation := 9 } = false := by
  decide

theorem regime_mismatches :
    admittedBool observationalOffer
      { askedInterventional with world := .interventional 4 } = false := by
  decide

theorem coordinate_mismatches :
    admittedBool observationalOffer
      { askedInterventional with
        coord := { askedCoord with variableId := 8 } } = false := by
  decide

theorem native_matches : admittedBool nativeOffer askedInterventional = true := by
  decide

theorem coupling_matches : admittedBool coupledOffer askedCounterfactual = true := by
  decide

theorem coupling_mismatches :
    admittedBool coupledOffer { askedCounterfactual with priorCoupling := some 1 } = false := by
  decide

theorem standing_is_the_input :
    (effective? observationalOffer askedInterventional).map (·.standing) =
      some observationalOffer.decl.standing := by
  decide

theorem forms_match_the_bridge (f : Form) :
    admittedBool (present f observationalOffer) askedInterventional = true := by
  cases f <;> decide

theorem forms_reject_the_bare_observation (f : Form) :
    admittedBool (present f { observationalOffer with premises := none }) askedInterventional =
      false := by
  cases f <;> decide

end Antecedent.Compiler.DecisionInputs
