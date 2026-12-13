/-
Scientific quantities, assumptions, obligations, what a contract means, and how
transformation reports compose.

A contract states a claim about a quantity that holds whenever its premises hold.
Its obligations record which premises are not yet discharged. A transformation of
a contract is described by a report: per semantic layer, what the transformation
did (preserved, weakened, invalidated, refused, ...), and the obligations it
introduced or kept. This file proves that the meaning of a contract depends on
every premise (dropping one is not sound in general), and that composing
transformation reports deletes no obligation record, keeps every unresolved
obligation (or, when an earlier unresolved record differs from it only in its
description, that record), never erases an effect recorded on a layer, and never
clears a refusal: a chain of transformations cannot end with a stronger standing
than any step left it.

Records are keyed by id and scope (the binding). Composition inserts the records one
at a time into a book, deciding each with `obligationDecision`:
* an identical record, or an unresolved record that differs from an unresolved record
  with its key only in its description, is skipped (the earliest is kept);
* a resolved record that carries evidence and shares the key of an unresolved record
  is appended as its discharge, and the unresolved record stays;
* a record whose id is present under another scope is a conflict: both are kept and
  the composition is refused;
* any other record is appended.
Nothing is ever removed from the book. The order of the result and the refusal
message are not modelled.

Rust counterparts:
* `Quantity`           ↔ `antecedent_contract::quantity::ScientificQuantity`
* `AssumptionStatus`   ↔ `antecedent_core::assumption::AssumptionStatus`
* `ObligationKind`     ↔ `antecedent_contract::obligation::ObligationKind`
* `Obligation.unresolved` ↔ `ObligationRecord::is_unresolved`
* `Report.compose`     ↔ `antecedent_contract::transform::TransformationReport::compose`
* `addObligation`      ↔ `ObligationBook::insert` (private), applying the decision
* `obligationConflict`, `dischargeValid`, `obligationDecision`, `obligationUnresolved` ↔
  `antecedent_contract::transform::{obligation_conflict, discharge_valid, obligation_decision}` and
  `antecedent_contract::obligation::obligation_unresolved` (proved equal in `assurance/proofs/rust`)
* `Obligation.onlyDescriptionDiffers` ↔ `differs_only_in_description`, with `rest` standing for the
  source, required check, evidence text and assumption, which the model does not separate.
The composition is exercised on the production code by the adversarial campaign
(`assurance/adversarial/adversarial_campaign.toml`, `contract.*` cases).
-/

namespace Antecedent.Contract

/-- What a number is about. Every field is part of its meaning: a change of population,
regime, horizon, functional, conditioning or transform is a different quantity. -/
structure Quantity where
  variableId : String
  units : String
  population : String
  regime : String
  horizon : Nat
  functional : String
  conditioning : List (String × String)
  transform : String
  deriving DecidableEq

/-- Status of an assumption. -/
inductive AssumptionStatus where
  | declared
  | supported
  | contradicted
  | untestable
  deriving DecidableEq, Repr

/-- How an obligation came about. -/
inductive ObligationKind where
  | userAssertion
  | graphicalImplication
  | empiricalDiagnostic
  | failedCheck
  | uncheckable
  | checkNotRun
  deriving DecidableEq, Repr

def ObligationKind.unresolved : ObligationKind → Bool
  | .checkNotRun | .failedCheck => true
  | _ => false

/-- One part of a binding in which two scopes can disagree. The order is the order the
production disagreement reports. -/
inductive Component where
  | population | regime | quantity | units | horizon | step | binding | scope
  deriving DecidableEq, Repr

/-- The components of a coordinate built from a quantity. Digests are numbers: the model
compares them, and does not reimplement the hash. -/
structure Components where
  population : Nat
  regime : Nat
  quantity : Nat
  units : Nat
  horizon : Nat
  step : Nat
  deriving DecidableEq, Repr

/-- A bound coordinate. `fromQuantity` carries its components. `passedOn` carries the canonical
stream of the scope it was passed on from, the claim it came from and the operation: the
production hash is applied to that stream, and a collision is outside this model. -/
inductive Coordinate where
  | fromQuantity (components : Components)
  | passedOn (previous : List Nat) (origin : Nat) (operation : Nat)
  deriving DecidableEq, Repr

/-- The scope of an obligation. A bound scope is a coordinate, not a bare number. -/
inductive Scope where
  | program | factor | atom
  | horizon (step : Nat)
  | bound (coordinate : Coordinate)
  deriving DecidableEq, Repr

/-- One obligation a contract or claim carries. Its key is its id and scope (the binding);
`hasEvidence` says whether it carries non-empty evidence; `rest` stands for the fields that
are neither named here nor the description (source, required check, evidence text,
assumption). -/
structure Obligation where
  id : String
  scope : Scope
  kind : ObligationKind
  status : AssumptionStatus
  hasEvidence : Bool
  rest : Nat
  description : Nat
  deriving DecidableEq

/-- Unresolved: its check did not run or failed, or its assumption is only declared or is
contradicted. -/
def Obligation.unresolved (o : Obligation) : Bool :=
  o.kind.unresolved || o.status == .declared || o.status == .contradicted

/-- A contract: a claim about a quantity, under premises. -/
structure Contract (World : Type) where
  quantity : Quantity
  premises : List (World → Prop)
  claim : World → Prop

/-- What a contract means: in every world where all its premises hold, its claim holds. -/
def Contract.Means {W : Type} (c : Contract W) : Prop :=
  ∀ w, (∀ p ∈ c.premises, p w) → c.claim w

/-- Adding a premise keeps a contract's meaning. -/
theorem Contract.means_add_premise {W : Type} {c : Contract W} (h : c.Means) (p : W → Prop) :
    ({ c with premises := p :: c.premises } : Contract W).Means := by
  intro w hw
  exact h w (fun q hq => hw q (List.mem_cons_of_mem _ hq))

/--
Dropping a premise is not sound in general: there is a contract that means what it
says whose claim fails once a premise is removed. A transformation that loses a
required premise must refuse, or carry it as an unresolved obligation.
-/
theorem Contract.drop_premise_unsound :
    ∃ (c : Contract Bool) (p : Bool → Prop), c.premises = [p] ∧ c.Means ∧
      ¬ ({ c with premises := [] } : Contract Bool).Means := by
  let q : Quantity := ⟨"", "", "", "", 0, "", [], ""⟩
  refine ⟨⟨q, [fun w => w = true], fun w => w = true⟩, fun w => w = true, rfl, ?_, ?_⟩
  · intro w hw
    exact hw _ (List.mem_singleton.2 rfl)
  · intro h
    have := h false (by simp)
    simp at this

/-- The semantic layers a transformation can affect. -/
inductive Layer where
  | target | identification | program | inference | support | data | execution | results
  deriving DecidableEq, Repr

/-- What a transformation did to a layer. Several effects may apply to one layer. -/
inductive Effect where
  | preserves | weakens | requiresReidentification | requiresReestimation | invalidates | refused
  deriving DecidableEq, Repr

/-- A transformation report: per-layer effects and the obligations it carries. -/
structure Report where
  effects : List (Layer × Effect)
  obligations : List Obligation

def Report.effectsOn (r : Report) (l : Layer) : List Effect :=
  (r.effects.filter (fun e => e.1 == l)).map (·.2)

def Report.refused (r : Report) : Bool :=
  r.effects.any (fun e => e.2 == .refused)

/-- The unresolved rule as the Rust check states it (`obligation_unresolved`). -/
def obligationUnresolved (k : ObligationKind) (s : AssumptionStatus) : Bool :=
  k.unresolved || s == .declared || s == .contradicted

theorem Obligation.unresolved_eq (o : Obligation) :
    o.unresolved = obligationUnresolved o.kind o.status := rfl

/-! ## The composition decision -/

/-- Two records have the same key: the same id under the same scope. -/
def Obligation.sameKey (a b : Obligation) : Bool := a.id == b.id && a.scope == b.scope

/-- Two records agree on every field except the description
(`differs_only_in_description`). -/
def Obligation.onlyDescriptionDiffers (a b : Obligation) : Bool :=
  decide ({ a with description := 0 } = { b with description := 0 })

/-- What composition does with one incoming obligation record (`ObligationDecision`). -/
inductive ObligationDecision where
  | skip
  | append
  | appendAsDischarge
  | conflict
  deriving DecidableEq, Repr

/-- The id is present, but not under the incoming record's scope (`obligation_conflict`). -/
def obligationConflict (sameId sameKey : Bool) : Bool := sameId && !sameKey

/-- An existing unresolved record, a resolved incoming record carrying evidence, and one key
(`discharge_valid`). -/
def dischargeValid (existingUnresolved incomingResolved evidencePresent sameKey : Bool) : Bool :=
  existingUnresolved && incomingResolved && evidencePresent && sameKey

/-- The decision as the Rust check states it (`obligation_decision`), from: an identical record
is present, an unresolved record differing only in description is present, the id is present,
the key is present, the incoming record is resolved, the key has an unresolved record, the
incoming record carries evidence. -/
def obligationDecision (identical textOnlyDuplicate sameId sameKey incomingResolved
    keyHasUnresolved evidencePresent : Bool) : ObligationDecision :=
  if obligationConflict sameId sameKey then .conflict
  else if identical || textOnlyDuplicate then .skip
  else if dischargeValid keyHasUnresolved incomingResolved evidencePresent sameKey then
    .appendAsDischarge
  else .append

/-- The book after one decision: nothing is removed, and every outcome but a skip adds the
incoming record. -/
def ObligationDecision.apply (d : ObligationDecision) (acc : List Obligation) (o : Obligation) :
    List Obligation :=
  match d with
  | .skip => acc
  | .append => acc ++ [o]
  | .appendAsDischarge => acc ++ [o]
  | .conflict => acc ++ [o]

/-- Whether an unresolved incoming record repeats an unresolved record of the book except
for its description. -/
def textOnlyDuplicateIn (acc : List Obligation) (o : Obligation) : Bool :=
  o.unresolved && acc.any (fun r => r.unresolved && r.onlyDescriptionDiffers o)

/-- The decision for an incoming record, from the book (`ObligationBook::insert`). -/
def decisionFor (acc : List Obligation) (o : Obligation) : ObligationDecision :=
  obligationDecision (acc.contains o) (textOnlyDuplicateIn acc o)
    (acc.any fun r => r.id == o.id) (acc.any fun r => r.sameKey o)
    (!o.unresolved) (acc.any fun r => r.sameKey o && r.unresolved) o.hasEvidence

/-- Adding one incoming obligation to the book, as `ObligationBook::insert` does. -/
def addObligation (acc : List Obligation) (o : Obligation) : List Obligation :=
  (decisionFor acc o).apply acc o

/-- The composed records of a list of reports' records, in the order visited
(`TransformationReport::compose`). -/
def composeObligations (os : List Obligation) : List Obligation :=
  os.foldl addObligation []

/-- `r` then `s`: effects are unioned per layer and obligations composed in order. -/
def Report.compose (r s : Report) : Report where
  effects := r.effects ++ s.effects
  obligations := composeObligations (r.obligations ++ s.obligations)

/-! ## Facts about records and decisions -/

theorem Obligation.sameKey_refl (o : Obligation) : o.sameKey o = true := by
  simp [Obligation.sameKey]

theorem Obligation.onlyDescriptionDiffers_refl (o : Obligation) :
    o.onlyDescriptionDiffers o = true := by
  simp [Obligation.onlyDescriptionDiffers]

theorem Obligation.onlyDescriptionDiffers_trans {a b c : Obligation}
    (h1 : a.onlyDescriptionDiffers b = true) (h2 : b.onlyDescriptionDiffers c = true) :
    a.onlyDescriptionDiffers c = true := by
  simp only [Obligation.onlyDescriptionDiffers, decide_eq_true_eq] at h1 h2 ⊢
  exact h1.trans h2

/-- Records that differ only in their description have one key. -/
theorem Obligation.sameKey_of_onlyDescriptionDiffers {a b : Obligation}
    (h : a.onlyDescriptionDiffers b = true) : a.sameKey b = true := by
  simp only [Obligation.onlyDescriptionDiffers, decide_eq_true_eq] at h
  have h1 : a.id = b.id := by simpa using congrArg Obligation.id h
  have h2 : a.scope = b.scope := by simpa using congrArg Obligation.scope h
  simp [Obligation.sameKey, h1, h2]

/-- Only an identical record or a description-only repeat is skipped. -/
theorem decision_skip (i t sid sk r ku ev : Bool)
    (h : obligationDecision i t sid sk r ku ev = .skip) : i = true ∨ t = true := by
  cases i <;> cases t <;> cases sid <;> cases sk <;> cases r <;> cases ku <;> cases ev <;>
    simp_all [obligationDecision, obligationConflict, dischargeValid]

/-- A record whose id is present under another scope is a conflict. -/
theorem decision_conflict (i t r ku ev : Bool) :
    obligationDecision i t true false r ku ev = .conflict := by
  simp [obligationDecision, obligationConflict]

/-- A resolved record with evidence and the key of an unresolved record, not already present,
is a discharge. -/
theorem decision_discharge (sid : Bool) :
    obligationDecision false false sid true true true true = .appendAsDischarge := by
  cases sid <;> simp [obligationDecision, obligationConflict, dischargeValid]

/-- A discharge needs a new resolved record with evidence, and an unresolved record with its
key. -/
theorem decision_discharge_requires (i t sid sk r ku ev : Bool)
    (h : obligationDecision i t sid sk r ku ev = .appendAsDischarge) :
    i = false ∧ t = false ∧ sk = true ∧ r = true ∧ ku = true ∧ ev = true := by
  cases i <;> cases t <;> cases sid <;> cases sk <;> cases r <;> cases ku <;> cases ev <;>
    simp_all [obligationDecision, obligationConflict, dischargeValid]

theorem decisionFor_skip {acc : List Obligation} {o : Obligation}
    (h : decisionFor acc o = .skip) :
    acc.contains o = true ∨ textOnlyDuplicateIn acc o = true :=
  decision_skip _ _ _ _ _ _ _ h

/-! ## What the book keeps -/

theorem ObligationDecision.apply_keeps (d : ObligationDecision) (acc : List Obligation)
    (o e : Obligation) (he : e ∈ acc) : e ∈ d.apply acc o := by
  cases d <;> simp [ObligationDecision.apply, he]

/-- Adding an obligation deletes no record of the book, resolved or not. -/
theorem addObligation_keeps (acc : List Obligation) (o e : Obligation) (he : e ∈ acc) :
    e ∈ addObligation acc o :=
  ObligationDecision.apply_keeps _ _ _ _ he

theorem addObligation_of_ne_skip {acc : List Obligation} {o : Obligation}
    (h : decisionFor acc o ≠ .skip) : addObligation acc o = acc ++ [o] := by
  unfold addObligation
  cases hd : decisionFor acc o with
  | skip => exact absurd hd h
  | append => rfl
  | appendAsDischarge => rfl
  | conflict => rfl

/-- A resolved incoming record is always in the book afterwards. -/
theorem addObligation_resolved_kept (acc : List Obligation) (o : Obligation)
    (h : o.unresolved = false) : o ∈ addObligation acc o := by
  by_cases hs : decisionFor acc o = .skip
  · rcases decisionFor_skip hs with hi | ht
    · have hm : o ∈ acc := List.contains_iff_mem.1 hi
      have hsk : addObligation acc o = acc := by
        unfold addObligation
        simp [hs, ObligationDecision.apply]
      rw [hsk]
      exact hm
    · simp [textOnlyDuplicateIn, h] at ht
  · rw [addObligation_of_ne_skip hs]
    simp

/-- An unresolved incoming record is in the book afterwards, or an unresolved record of the
book that differs from it only in its description stands for it. -/
theorem addObligation_represents_unresolved (acc : List Obligation) (o : Obligation)
    (hu : o.unresolved = true) :
    ∃ r ∈ addObligation acc o, r.unresolved = true ∧ r.onlyDescriptionDiffers o = true := by
  by_cases hs : decisionFor acc o = .skip
  · have hsk : addObligation acc o = acc := by
      unfold addObligation
      simp [hs, ObligationDecision.apply]
    rw [hsk]
    rcases decisionFor_skip hs with hi | ht
    · exact ⟨o, List.contains_iff_mem.1 hi, hu, Obligation.onlyDescriptionDiffers_refl o⟩
    · simp only [textOnlyDuplicateIn, hu, Bool.true_and, List.any_eq_true,
        Bool.and_eq_true] at ht
      obtain ⟨x, hx, hxu, hxd⟩ := ht
      exact ⟨x, hx, hxu, hxd⟩
  · rw [addObligation_of_ne_skip hs]
    exact ⟨o, by simp, hu, Obligation.onlyDescriptionDiffers_refl o⟩

/-- Some record with the incoming record's key is in the book afterwards. -/
theorem addObligation_key_present (acc : List Obligation) (o : Obligation) :
    ∃ r ∈ addObligation acc o, r.sameKey o = true := by
  by_cases hs : decisionFor acc o = .skip
  · have hsk : addObligation acc o = acc := by
      unfold addObligation
      simp [hs, ObligationDecision.apply]
    rw [hsk]
    rcases decisionFor_skip hs with hi | ht
    · exact ⟨o, List.contains_iff_mem.1 hi, Obligation.sameKey_refl o⟩
    · simp only [textOnlyDuplicateIn, List.any_eq_true, Bool.and_eq_true] at ht
      obtain ⟨_, x, hx, _, hxd⟩ := ht
      exact ⟨x, hx, Obligation.sameKey_of_onlyDescriptionDiffers hxd⟩
  · rw [addObligation_of_ne_skip hs]
    exact ⟨o, by simp, Obligation.sameKey_refl o⟩

/-! ## Discharge -/

/-- A discharge is made only by a resolved record that carries evidence, over an unresolved
record with its key. -/
theorem discharge_requires {acc : List Obligation} {o : Obligation}
    (h : decisionFor acc o = .appendAsDischarge) :
    o.unresolved = false ∧ o.hasEvidence = true ∧
      ∃ r ∈ acc, r.sameKey o = true ∧ r.unresolved = true := by
  obtain ⟨_, _, _, hr, hku, hev⟩ := decision_discharge_requires _ _ _ _ _ _ _ h
  have hres : o.unresolved = false := by simpa using hr
  obtain ⟨x, hx, hxd⟩ := List.any_eq_true.1 hku
  have hx' : x.sameKey o = true ∧ x.unresolved = true := by
    simpa [Bool.and_eq_true] using hxd
  exact ⟨hres, hev, x, hx, hx'.1, hx'.2⟩

/-- A resolved record that carries evidence discharges an unresolved record with its key: the
resolved record is appended and the unresolved record stays. -/
theorem discharge_appends (acc : List Obligation) (o r : Obligation) (hr : r ∈ acc)
    (hk : r.sameKey o = true) (hu : r.unresolved = true) (hres : o.unresolved = false)
    (hev : o.hasEvidence = true) (hnew : o ∉ acc) :
    decisionFor acc o = .appendAsDischarge ∧ o ∈ addObligation acc o ∧
      r ∈ addObligation acc o := by
  have hc : acc.contains o = false := by
    cases h : acc.contains o
    · rfl
    · exact absurd (List.contains_iff_mem.1 h) hnew
  have ht : textOnlyDuplicateIn acc o = false := by simp [textOnlyDuplicateIn, hres]
  have hsk : (acc.any fun x => x.sameKey o) = true := List.any_eq_true.2 ⟨r, hr, hk⟩
  have hku : (acc.any fun x => x.sameKey o && x.unresolved) = true :=
    List.any_eq_true.2 ⟨r, hr, by simp [hk, hu]⟩
  have hd : decisionFor acc o = .appendAsDischarge := by
    unfold decisionFor
    rw [hc, ht, hsk, hku, hres, hev]
    exact decision_discharge _
  have hadd : addObligation acc o = acc ++ [o] :=
    addObligation_of_ne_skip (by simp [hd])
  refine ⟨hd, ?_, ?_⟩
  · rw [hadd]; simp
  · rw [hadd]; simp [hr]

/-- Without evidence a resolved record discharges nothing. -/
theorem no_discharge_without_evidence (acc : List Obligation) (o : Obligation)
    (h : o.hasEvidence = false) : decisionFor acc o ≠ .appendAsDischarge := by
  intro hd
  have := (discharge_requires hd).2.1
  simp [h] at this

/-! ## Binding conflicts -/

/-- Some id is held under two scopes. -/
abbrev Conflicted (b : List Obligation) : Prop :=
  ∃ x ∈ b, ∃ y ∈ b, x.id = y.id ∧ x.scope ≠ y.scope

theorem Conflicted.mono {a b : List Obligation} (h : ∀ e ∈ a, e ∈ b) (ha : Conflicted a) :
    Conflicted b := by
  obtain ⟨x, hx, y, hy, h1, h2⟩ := ha
  exact ⟨x, h x hx, y, h y hy, h1, h2⟩

/-- An incoming record whose id is held under another scope makes the book conflicted: both
records are kept. -/
theorem add_conflict (acc : List Obligation) (o r : Obligation) (hr : r ∈ acc)
    (hid : r.id = o.id) (hscope : r.scope ≠ o.scope) : Conflicted (addObligation acc o) := by
  by_cases hk : ∃ r' ∈ acc, r'.sameKey o = true
  · obtain ⟨r', hr', hk'⟩ := hk
    simp only [Obligation.sameKey, Bool.and_eq_true, beq_iff_eq] at hk'
    have hacc : Conflicted acc :=
      ⟨r, hr, r', hr', by rw [hid, hk'.1], by rw [hk'.2]; exact hscope⟩
    exact hacc.mono (fun e he => addObligation_keeps acc o e he)
  · have hsk : (acc.any fun x => x.sameKey o) = false := by
      cases hany : (acc.any fun x => x.sameKey o) with
      | false => rfl
      | true => exact absurd (List.any_eq_true.1 hany) hk
    have hsid : (acc.any fun x => x.id == o.id) = true :=
      List.any_eq_true.2 ⟨r, hr, by simp [hid]⟩
    have hd : decisionFor acc o = .conflict := by
      unfold decisionFor
      rw [hsk, hsid]
      exact decision_conflict _ _ _ _ _
    have hadd : addObligation acc o = acc ++ [o] :=
      addObligation_of_ne_skip (by simp [hd])
    rw [hadd]
    exact ⟨r, List.mem_append_left _ hr, o, by simp, hid, hscope⟩

/-! ## Folding a list of records -/

theorem foldl_keeps (os acc : List Obligation) (e : Obligation) (he : e ∈ acc) :
    e ∈ os.foldl addObligation acc := by
  induction os generalizing acc with
  | nil => exact he
  | cons o os ih => exact ih _ (addObligation_keeps acc o e he)

/-- A resolved record of the list is in the composed book. -/
theorem foldl_keeps_resolved (os acc : List Obligation) (e : Obligation)
    (he : e ∈ os) (hr : e.unresolved = false) : e ∈ os.foldl addObligation acc := by
  induction os generalizing acc with
  | nil => simp at he
  | cons o os ih =>
    rcases List.mem_cons.1 he with rfl | h
    · exact foldl_keeps os _ e (addObligation_resolved_kept acc e hr)
    · exact ih _ h

/-- An unresolved record of the list is in the composed book, or an unresolved record that
differs from it only in its description stands for it. -/
theorem foldl_represents_unresolved (os acc : List Obligation) (e : Obligation)
    (he : e ∈ os) (hu : e.unresolved = true) :
    ∃ x ∈ os.foldl addObligation acc, x.unresolved = true ∧ x.onlyDescriptionDiffers e = true := by
  induction os generalizing acc with
  | nil => simp at he
  | cons o os ih =>
    rcases List.mem_cons.1 he with rfl | h
    · obtain ⟨x, hx, h1, h2⟩ := addObligation_represents_unresolved acc e hu
      exact ⟨x, foldl_keeps os _ x hx, h1, h2⟩
    · exact ih _ h

/-- Every key of the list has a record in the composed book. -/
theorem foldl_key_present (os acc : List Obligation) (e : Obligation) (he : e ∈ os) :
    ∃ x ∈ os.foldl addObligation acc, x.sameKey e = true := by
  induction os generalizing acc with
  | nil => simp at he
  | cons o os ih =>
    rcases List.mem_cons.1 he with rfl | h
    · obtain ⟨x, hx, hk⟩ := addObligation_key_present acc e
      exact ⟨x, foldl_keeps os _ x hx, hk⟩
    · exact ih _ h

/-- Two records of the list with one id and different scopes leave the composed book
conflicted, with both bindings kept. -/
theorem foldl_conflict (os acc : List Obligation) (o1 o2 : Obligation)
    (h1 : o1 ∈ os) (h2 : o2 ∈ os) (hid : o1.id = o2.id) (hs : o1.scope ≠ o2.scope) :
    Conflicted (os.foldl addObligation acc) := by
  obtain ⟨r1, hr1, k1⟩ := foldl_key_present os acc o1 h1
  obtain ⟨r2, hr2, k2⟩ := foldl_key_present os acc o2 h2
  simp only [Obligation.sameKey, Bool.and_eq_true, beq_iff_eq] at k1 k2
  exact ⟨r1, hr1, r2, hr2, by rw [k1.1, k2.1, hid], by rw [k1.2, k2.2]; exact hs⟩

/-- Composition deletes no unresolved obligation of either report: each is in the composed
report, or an unresolved record that differs from it only in its description is. -/
theorem compose_keeps_unresolved (r s : Report) (e : Obligation)
    (he : e ∈ r.obligations ∨ e ∈ s.obligations) (hu : e.unresolved = true) :
    ∃ x ∈ (r.compose s).obligations, x.unresolved = true ∧
      x.onlyDescriptionDiffers e = true := by
  have hm : e ∈ r.obligations ++ s.obligations := by
    rcases he with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ h
  exact foldl_represents_unresolved _ [] e hm hu

/-- A resolved record of either report is never deleted. -/
theorem compose_keeps_resolved (r s : Report) (e : Obligation)
    (he : e ∈ r.obligations ∨ e ∈ s.obligations) (hr : e.unresolved = false) :
    e ∈ (r.compose s).obligations := by
  have hm : e ∈ r.obligations ++ s.obligations := by
    rcases he with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ h
  exact foldl_keeps_resolved _ [] e hm hr

/-- One id under two scopes in the two reports leaves the composed report holding both
bindings, which the production composition refuses. -/
theorem compose_conflict (r s : Report) (o1 o2 : Obligation)
    (h1 : o1 ∈ r.obligations ∨ o1 ∈ s.obligations)
    (h2 : o2 ∈ r.obligations ∨ o2 ∈ s.obligations)
    (hid : o1.id = o2.id) (hs : o1.scope ≠ o2.scope) :
    Conflicted (r.compose s).obligations := by
  have hm : ∀ e, (e ∈ r.obligations ∨ e ∈ s.obligations) → e ∈ r.obligations ++ s.obligations := by
    intro e he
    rcases he with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ h
  exact foldl_conflict _ [] o1 o2 (hm o1 h1) (hm o2 h2) hid hs

/-- Composition records exactly the effects either report recorded on each layer. -/
theorem compose_effects (r s : Report) (l : Layer) (x : Effect) :
    x ∈ (r.compose s).effectsOn l ↔ x ∈ r.effectsOn l ∨ x ∈ s.effectsOn l := by
  simp [Report.compose, Report.effectsOn, List.filter_append]

/-- A refusal anywhere in a composition refuses it. -/
theorem compose_refused (r s : Report) (h : r.refused = true ∨ s.refused = true) :
    (r.compose s).refused = true := by
  simp only [Report.refused, Report.compose, List.any_append, Bool.or_eq_true] at *
  exact h

/-- A chain of transformations, composed left to right from a first report. -/
def chain (first : Report) (rest : List Report) : Report :=
  rest.foldl Report.compose first

/-- No unresolved obligation of any step of a chain is dropped: each is in the chain's report,
or an unresolved record that differs from it only in its description is. -/
theorem chain_keeps_unresolved (first : Report) (rest : List Report) (e : Obligation)
    (he : e ∈ first.obligations ∨ ∃ r ∈ rest, e ∈ r.obligations) (hu : e.unresolved = true) :
    ∃ x ∈ (chain first rest).obligations, x.unresolved = true ∧
      x.onlyDescriptionDiffers e = true := by
  induction rest generalizing first e with
  | nil =>
    rcases he with h | ⟨r, hr, _⟩
    · exact ⟨e, h, hu, Obligation.onlyDescriptionDiffers_refl e⟩
    · simp at hr
  | cons r rest ih =>
    rcases he with h | ⟨r', hr', h'⟩
    · obtain ⟨x, hx, hxu, hxd⟩ := compose_keeps_unresolved first r e (Or.inl h) hu
      obtain ⟨y, hy, hyu, hyd⟩ := ih (first.compose r) x (Or.inl hx) hxu
      exact ⟨y, hy, hyu, Obligation.onlyDescriptionDiffers_trans hyd hxd⟩
    · rcases List.mem_cons.1 hr' with h'' | hmem
      · rw [h''] at h'
        obtain ⟨x, hx, hxu, hxd⟩ := compose_keeps_unresolved first r e (Or.inr h') hu
        obtain ⟨y, hy, hyu, hyd⟩ := ih (first.compose r) x (Or.inl hx) hxu
        exact ⟨y, hy, hyu, Obligation.onlyDescriptionDiffers_trans hyd hxd⟩
      · exact ih (first.compose r) e (Or.inr ⟨r', hmem, h'⟩) hu

/-- An effect recorded by any step of a chain is recorded by the chain. -/
theorem chain_keeps_effects (first : Report) (rest : List Report) (l : Layer) (x : Effect)
    (hx : x ∈ first.effectsOn l ∨ ∃ r ∈ rest, x ∈ r.effectsOn l) :
    x ∈ (chain first rest).effectsOn l := by
  induction rest generalizing first with
  | nil =>
    rcases hx with h | ⟨r, hr, _⟩
    · exact h
    · simp at hr
  | cons r rest ih =>
    apply ih
    rcases hx with h | ⟨r', hr', h'⟩
    · exact Or.inl ((compose_effects _ _ _ _).2 (Or.inl h))
    · rcases List.mem_cons.1 hr' with rfl | hmem
      · exact Or.inl ((compose_effects _ _ _ _).2 (Or.inr h'))
      · exact Or.inr ⟨r', hmem, h'⟩

/-! ## The typed coordinate -/

def flag (differs : Bool) (component : Component) : List Component :=
  if differs then [component] else []

/-- The components in which two quantity coordinates differ, in the production order. -/
def componentsDiffer (a b : Components) : List Component :=
  flag (a.population != b.population) .population ++
  flag (a.regime != b.regime) .regime ++
  flag (a.quantity != b.quantity) .quantity ++
  flag (a.units != b.units) .units ++
  flag (a.horizon != b.horizon) .horizon ++
  flag (a.step != b.step) .step

theorem append_nil {α : Type} (xs ys : List α) : xs ++ ys = [] ↔ xs = [] ∧ ys = [] := by
  cases xs <;> simp

theorem flag_nil (differs : Bool) (component : Component) :
    flag differs component = [] ↔ differs = false := by
  cases differs <;> simp [flag]

theorem nat_bne_false {a b : Nat} : (a != b) = false ↔ a = b := by
  simp

theorem componentsDiffer_nil (a b : Components) :
    componentsDiffer a b = [] ↔ a = b := by
  simp only [componentsDiffer, append_nil, flag_nil, nat_bne_false]
  constructor
  · intro h
    cases a
    cases b
    simp_all
  · intro h
    subst h
    simp

/-- Where two scopes disagree. Empty exactly when they are the same scope. -/
def disagreement (a b : Scope) : List Component :=
  match a, b with
  | .bound (.fromQuantity x), .bound (.fromQuantity y) => componentsDiffer x y
  | .bound x, .bound y => if x == y then [] else [.binding]
  | .horizon x, .horizon y => if x == y then [] else [.horizon]
  | _, _ => if a == b then [] else [.scope]

theorem disagreement_nil (a b : Scope) : disagreement a b = [] ↔ a = b := by
  cases a <;> cases b <;> try simp [disagreement]
  case bound.bound c1 c2 =>
    cases c1 <;> cases c2 <;> simp [componentsDiffer_nil]

/-- The canonical stream a passed-on coordinate is hashed from. -/
def encode : Scope → List Nat
  | .program => [0]
  | .factor => [1]
  | .atom => [2]
  | .horizon n => [3, n]
  | .bound (.fromQuantity c) => [4, c.population, c.regime, c.quantity, c.units, c.horizon, c.step]
  | .bound (.passedOn previous origin operation) => [5, origin, operation] ++ previous

/-- The scope `obligation_passed_on` returns: a bound coordinate with no components, whose
stream is the previous scope, the origin and the operation. -/
def passedOn (previous : Scope) (origin operation : Nat) : Scope :=
  .bound (.passedOn (encode previous) origin operation)

def decode : List Nat → Option Scope
  | [0] => some .program
  | [1] => some .factor
  | [2] => some .atom
  | [3, n] => some (.horizon n)
  | [4, population, regime, quantity, units, horizon, step] =>
    some (.bound (.fromQuantity ⟨population, regime, quantity, units, horizon, step⟩))
  | 5 :: origin :: operation :: previous => some (.bound (.passedOn previous origin operation))
  | _ => none

theorem decode_encode (a : Scope) : decode (encode a) = some a := by
  cases a with
  | program => rfl
  | factor => rfl
  | atom => rfl
  | horizon _ => rfl
  | bound coordinate =>
    cases coordinate with
    | fromQuantity components => cases components; rfl
    | passedOn _ _ _ => rfl

theorem encode_injective (a b : Scope) (h : encode a = encode b) : a = b := by
  have hdecode := congrArg decode h
  simpa [decode_encode] using hdecode

theorem passed_on_eq (p1 p2 : Scope) (o1 o2 op1 op2 : Nat) :
    passedOn p1 o1 op1 = passedOn p2 o2 op2 ↔ p1 = p2 ∧ o1 = o2 ∧ op1 = op2 := by
  constructor
  · intro h
    simp [passedOn] at h
    rcases h with ⟨hcode, rfl, rfl⟩
    exact ⟨encode_injective _ _ hcode, rfl, rfl⟩
  · intro ⟨hp, ho, hop⟩
    simp [passedOn, hp, ho, hop]

theorem passed_on_not_from_quantity (previous : Scope) (origin operation : Nat)
    (components : Components) :
    passedOn previous origin operation ≠ .bound (.fromQuantity components) := by
  simp [passedOn]

/-! ## The union a derived law carries -/

/-- An obligation a law declaration carries: the identity of the record and its kind tag. -/
structure ObligationRef where
  digest : Nat
  kind : Nat
  deriving DecidableEq, Repr

def appears : List (List ObligationRef) → ObligationRef → Bool
  | [], _ => false
  | head :: tail, item => decide (item ∈ head) || appears tail item

/-- `LawDeclaration::derived` keeps the union of the primary parent's obligations, the other
parents' obligations and the obligations the operation adds. -/
def derivedCarries (primary : List ObligationRef) (others : List (List ObligationRef))
    (added : List ObligationRef) (item : ObligationRef) : Bool :=
  appears ([primary] ++ others ++ [added]) item

theorem appears_iff (lists : List (List ObligationRef)) (item : ObligationRef) :
    appears lists item = true ↔ ∃ list ∈ lists, item ∈ list := by
  induction lists with
  | nil => simp [appears]
  | cons head tail ih =>
    simp only [appears, Bool.or_eq_true, decide_eq_true_eq, List.mem_cons]
    constructor
    · intro h
      rcases h with hhead | htail
      · exact ⟨head, Or.inl rfl, hhead⟩
      · rcases ih.mp htail with ⟨list, hmem, hitem⟩
        exact ⟨list, Or.inr hmem, hitem⟩
    · intro ⟨list, hmem, hitem⟩
      rcases hmem with rfl | htail
      · exact Or.inl hitem
      · exact Or.inr (ih.mpr ⟨list, htail, hitem⟩)

theorem mem_sources (primary : List ObligationRef) (others : List (List ObligationRef))
    (added : List ObligationRef) (list : List ObligationRef) :
    list ∈ [primary] ++ others ++ [added] ↔ list = primary ∨ list ∈ others ∨ list = added := by
  simp [List.mem_append]

theorem derived_carries_iff (primary : List ObligationRef) (others : List (List ObligationRef))
    (added : List ObligationRef) (item : ObligationRef) :
    derivedCarries primary others added item = true ↔
      item ∈ primary ∨ (∃ list ∈ others, item ∈ list) ∨ item ∈ added := by
  unfold derivedCarries
  simp only [appears_iff, mem_sources]
  constructor
  · intro ⟨list, hmem, hitem⟩
    rcases hmem with rfl | hrest
    · exact Or.inl hitem
    · rcases hrest with hother | rfl
      · exact Or.inr (Or.inl ⟨list, hother, hitem⟩)
      · exact Or.inr (Or.inr hitem)
  · intro h
    rcases h with hprimary | hrest
    · exact ⟨primary, Or.inl rfl, hprimary⟩
    · rcases hrest with ⟨list, hmem, hitem⟩ | hadded
      · exact ⟨list, Or.inr (Or.inl hmem), hitem⟩
      · exact ⟨added, Or.inr (Or.inr rfl), hadded⟩

end Antecedent.Contract
