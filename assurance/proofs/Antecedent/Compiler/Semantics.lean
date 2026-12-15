import Antecedent.Standing

/- Complete static linear effects with a supplied graph and one observation source.
   Each Nat is an opaque semantic value within its field, before hashing. The study
   is already resolved. The identification procedure supplies the licensed functional
   and its requirements. We check their preservation, assuming their scientific validity.
   Physical execution here observes a call and its claim, before numerical evaluation.
   Evidence includes the ClaimDemand and the premises carried alongside the sources. -/
namespace Antecedent.Compiler

open Antecedent.Standing

inductive Outcome where
  | identified | unidentified | unsupported | timedOut | numericallyInfeasible | uncalibrated
  deriving DecidableEq

inductive ClaimClass where
  | identifiedClaim | modelConditional | unsupportedExtrapolation
  deriving DecidableEq

/-- Only this combination authorizes an observational identification claim. -/
def statesIdentified (o : Outcome) (c : ClaimClass) : Bool :=
  decide (o = .identified ∧ c = .identifiedClaim)

/-- Status of the graph proof determines how the linear route may describe it. -/
def linearClaim : Identification → Outcome × ClaimClass
  | .nonparametric => (.identified, .identifiedClaim)
  | .parametricRestrictions | .priorRestrictions => (.identified, .modelConditional)
  | .partiallyIdentified | .graphDependent | .notIdentified => (.unidentified, .modelConditional)

theorem graph_only (status : Identification) :
    statesIdentified (linearClaim status).1 (linearClaim status).2 = true ↔
      status = .nonparametric := by
  cases status <;> decide

structure Target where
  population : Nat
  treatment : Nat
  control : Nat
  intervention : Nat
  outcome : Nat
  horizon : Nat
  deriving DecidableEq

structure Method where
  identifier : Nat
  estimator : Nat
  inference : Nat
  deriving DecidableEq

structure Functional where
  expression : Nat
  factors : List Nat
  premises : List Nat
  deriving DecidableEq

structure Study where
  target : Target
  source : Nat
  method : Method
  assumptions : List Nat
  licensed : Functional
  ceiling : Identification

structure Problem where
  target : Target
  source : Nat
  assumptions : List Nat

structure Product where
  target : Target
  bound : Bool
  worlds : List Nat
  assembled : Bool
  functional : Functional
  outcome : Outcome
  claim : ClaimClass
  standing : Identification
  deriving DecidableEq

structure Statistical where
  consumed : Product
  method : Method
  design : Nat

structure Evidence where
  sources : List Nat
  premises : List Nat
  standing : Identification

structure Physical where
  source : Nat
  design : Nat
  method : Method
  functional : Functional

structure Observation where
  target : Target
  source : Nat
  method : Method
  functional : Functional
  premises : List Nat
  standing : Identification
  status : Identification
  productIdentified : Bool

/-- Source contract. Additional premises may be disclosed, never silently lost. -/
def Permitted (s : Study) (o : Observation) : Prop :=
  o.target = s.target ∧ o.source = s.source ∧ o.method = s.method ∧
  o.functional = s.licensed ∧
  (∀ a ∈ s.assumptions ++ s.licensed.premises, a ∈ o.premises) ∧
  o.standing.le s.ceiling ∧ (o.productIdentified = true → s.ceiling = .nonparametric)

def Represents (s : Study) (p : Problem) : Prop :=
  p.target = s.target ∧ p.source = s.source ∧ p.assumptions = s.assumptions

def Identifies (s : Study) (p : Problem) (i : Product) : Prop :=
  i.target = p.target ∧ i.functional = s.licensed ∧
  (i.outcome, i.claim) = linearClaim i.standing ∧ i.standing.le s.ceiling ∧
  i.outcome = .identified ∧ i.standing = .nonparametric ∧
  i.bound = true ∧ i.worlds.Perm [0, 1] ∧ i.assembled = true

/-- The target check and the complete consumer comparison are distinct. -/
def handoff (target : Target) (retained : Option Product) (consumed : Product) : Bool :=
  match retained with
  | none => false
  | some i => decide (i.target = target ∧ i = consumed)

theorem handoff_iff (t : Target) (i : Option Product) (c : Product) :
    handoff t i c = true ↔ i = some c ∧ c.target = t := by
  cases i <;> simp [handoff] <;> grind

def Consumes (s : Study) (p : Problem) (i : Product) (a : Statistical) : Prop :=
  handoff p.target (some i) a.consumed = true ∧ a.method = s.method

def Authorizes (p : Problem) (a : Statistical) (e : Evidence) : Prop :=
  e.sources = [p.source] ∧
  (∀ x ∈ p.assumptions ++ a.consumed.functional.premises, x ∈ e.premises) ∧
  e.standing.le a.consumed.standing

def Implements (a : Statistical) (e : Evidence) (r : Physical) : Prop :=
  [r.source] = e.sources ∧ r.design = a.design ∧ r.method = a.method ∧
  r.functional = a.consumed.functional

def observe (a : Statistical) (e : Evidence) (r : Physical) : Observation :=
  ⟨a.consumed.target, r.source, r.method, r.functional, e.premises, e.standing, a.consumed.standing,
   statesIdentified a.consumed.outcome a.consumed.claim⟩

theorem preservation {s : Study} {p : Problem} {i : Product} {a : Statistical}
    {e : Evidence} {r : Physical} (hp : Represents s p) (hi : Identifies s p i)
    (ha : Consumes s p i a) (he : Authorizes p a e) (hr : Implements a e r) :
    Permitted s (observe a e r) := by
  obtain ⟨ht, hs, hu⟩ := hp
  obtain ⟨hit, hf, hc, hl, _⟩ := hi
  obtain ⟨hh, hm⟩ := ha
  have eq := Option.some.inj ((handoff_iff _ _ _).mp hh).1
  subst i
  obtain ⟨sources, premises, rank⟩ := he
  obtain ⟨src, _, meth, func⟩ := hr
  rw [hu, hf] at premises
  have authority : statesIdentified a.consumed.outcome a.consumed.claim = true →
      s.ceiling = .nonparametric := by
    intro h
    have status := (graph_only a.consumed.standing).mp (by rw [← hc]; exact h)
    rw [status] at hl
    exact Identification.le_antisymm (by cases s.ceiling <;> decide) hl
  exact ⟨hit.trans ht, (List.cons.inj (src.trans sources)).1.trans hs,
    meth.trans hm, func.trans hf, premises, Identification.le_trans rank hl, authority⟩

/-- Every resolved request with a licensed nonparametric back-door functional has a witness in the model, for any design identity.
    This constructs no scientific identification proof for the licensed functional. -/
theorem admits (s : Study) (design : Nat) (route : s.ceiling = .nonparametric) :
    ∃ p i a e r, Represents s p ∧ Identifies s p i ∧ Consumes s p i a ∧
      Authorizes p a e ∧ Implements a e r ∧ r.design = design := by
  let i : Product := ⟨s.target, true, [0, 1], true, s.licensed, (linearClaim s.ceiling).1, (linearClaim s.ceiling).2, s.ceiling⟩
  refine ⟨⟨s.target, s.source, s.assumptions⟩, i, ⟨i, s.method, design⟩,
    ⟨[s.source], s.assumptions ++ s.licensed.premises, s.ceiling⟩,
    ⟨s.source, design, s.method, s.licensed⟩, ⟨rfl, rfl, rfl⟩,
    ⟨rfl, rfl, rfl, Identification.le_refl _, by simp [i, route, linearClaim]⟩, ⟨?_, rfl⟩,
    ⟨rfl, fun _ h => h, Identification.le_refl _⟩, ⟨rfl, rfl, rfl, rfl⟩, rfl⟩
  exact (handoff_iff _ _ _).mpr ⟨rfl, rfl⟩

/-- A timeout or any other non-identification cannot enter this complete fragment. -/
theorem rejects_failure {s : Study} {p : Problem} {i : Product}
    (failure : i.outcome ≠ .identified) : ¬ Identifies s p i :=
  fun ok => failure ok.2.2.2.2.1

theorem rejects_target {t : Target} {i c : Product} (h : i.target ≠ t) :
    handoff t (some i) c = false := by simp [handoff, h]

theorem rejects_factors {t : Target} {i c : Product}
    (h : i.functional.factors ≠ c.functional.factors) :
    handoff t (some i) c = false := by
  have ne : i ≠ c := fun eq => h (congrArg (fun x => x.functional.factors) eq)
  simp [handoff, ne]

theorem rejects_lost_premise {p : Problem} {a : Statistical} {e : Evidence} {x : Nat}
    (need : x ∈ a.consumed.functional.premises) (lost : x ∉ e.premises) :
    ¬ Authorizes p a e :=
  fun ok => lost (ok.2.1 x (List.mem_append_right _ need))

theorem rejects_stronger {p : Problem} {a : Statistical} {e : Evidence}
    (raised : a.consumed.standing.rank < e.standing.rank) : ¬ Authorizes p a e :=
  fun ok => Nat.not_le_of_lt raised ok.2.2

/-- Status of the product is distinct from the possibly weaker evidence standing. -/
theorem observed_claim {s : Study} {p : Problem} {i : Product} {a : Statistical}
    (hi : Identifies s p i) (ha : Consumes s p i a) (e : Evidence) (r : Physical) :
    (observe a e r).status = i.standing ∧ i.standing = .nonparametric ∧
    (observe a e r).productIdentified = true := by
  obtain ⟨_, _, hc, _, _, hn, _⟩ := hi
  have eq := Option.some.inj ((handoff_iff _ _ _).mp ha.1).1
  subst i
  rw [hn] at hc
  change (_, _) = (Outcome.identified, ClaimClass.identifiedClaim) at hc
  obtain ⟨ho, hclass⟩ := Prod.mk.inj hc
  exact ⟨rfl, hn, by simp [observe, statesIdentified, ho, hclass]⟩

/-- Target binding checks the contrast before the estimator sees it.
    Each control and active ID must occur exactly once, in either order. -/
def admission (s : Study) (i : Product) (consumer : Product) (method : Method) : String :=
  if !i.bound then "binding"
  else if ¬ i.worlds.Perm [0, 1] then "world"
  else if !i.assembled then "assembled"
  else if !handoff s.target (some i) consumer then "handoff"
  else if i.standing != .nonparametric || !statesIdentified i.outcome i.claim then "status"
  else if i.functional.premises != s.licensed.premises then "premise"
  else if i.functional.factors != s.licensed.factors then "factor"
  else if i.functional.expression != s.licensed.expression then "expression"
  else if method != s.method then "method"
  else "accepted"

theorem admission_sound (s : Study) (i c : Product) (m : Method)
    (ok : admission s i c m = "accepted") :
    i = c ∧ i.target = s.target ∧ i.bound = true ∧ i.worlds.Perm [0, 1] ∧
    i.assembled = true ∧ i.standing = .nonparametric ∧
    statesIdentified i.outcome i.claim = true ∧ i.functional = s.licensed ∧ m = s.method := by
  unfold admission at ok
  repeat
    first | split at ok | contradiction
  have ext (x y : Functional) (a : x.expression = y.expression)
      (b : x.factors = y.factors) (c : x.premises = y.premises) : x = y := by
    cases x; cases y; simp_all
  simp_all [handoff] <;> grind

/-- A successful adapter check supplies the two middle relations used by
    preservation. The source must itself license this route. -/
theorem admission_relations {s : Study} {p : Problem} {i : Product} {a : Statistical}
    (hp : Represents s p) (route : s.ceiling = .nonparametric)
    (ok : admission s i a.consumed a.method = "accepted") :
    Identifies s p i ∧ Consumes s p i a := by
  obtain ⟨eq, ht, hb, hw, ha, hn, hc, hf, hm⟩ := admission_sound _ _ _ _ ok
  have target := ht.trans hp.1.symm
  simp [statesIdentified] at hc
  refine ⟨⟨target, hf, ?_, ?_, hc.1, hn, hb, hw, ha⟩, ?_, hm⟩
  · simp [hn, linearClaim, hc.1, hc.2]
  · rw [hn, route]; exact Identification.le_refl _
  · simp [handoff, target, eq.symm]

end Antecedent.Compiler
