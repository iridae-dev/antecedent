/-
The composition rule (ADR 0049).

Admission is a predicate on a declaration. An admitted operation yields a declared
law whose reading, regime and obligations are the ones the operation specifies.
No operation raises standing. Both hold for a sequence of every length.

The operation names are the names of `TableOperation`. Supplies are the ones
`admit` reads. Digests are numbers. The production hash is not this proof.
-/

namespace Antecedent.Composition

/-- An operation of the table in ADR 0049. -/
inductive Operation where
  | transport
  | condition
  | rollForward
  | nowcast
  | aggregate
  | reconcile
  | stack
  | intervene
  | counterfactual
  | interval
  | assess
  | decide
  | attribute
  deriving DecidableEq, Repr

/-- The name `TableOperation::name` returns. -/
def Operation.name : Operation → String
  | .transport => "transport"
  | .condition => "condition"
  | .rollForward => "roll_forward"
  | .nowcast => "nowcast"
  | .aggregate => "aggregate"
  | .reconcile => "reconcile"
  | .stack => "stack"
  | .intervene => "intervene"
  | .counterfactual => "counterfactual"
  | .interval => "interval"
  | .assess => "assess"
  | .decide => "decide"
  | .attribute => "attribute"

theorem names_match :
    Operation.transport.name = "transport" ∧
    Operation.condition.name = "condition" ∧
    Operation.rollForward.name = "roll_forward" ∧
    Operation.nowcast.name = "nowcast" ∧
    Operation.aggregate.name = "aggregate" ∧
    Operation.reconcile.name = "reconcile" ∧
    Operation.stack.name = "stack" ∧
    Operation.intervene.name = "intervene" ∧
    Operation.counterfactual.name = "counterfactual" ∧
    Operation.interval.name = "interval" ∧
    Operation.assess.name = "assess" ∧
    Operation.decide.name = "decide" ∧
    Operation.attribute.name = "attribute" := by
  decide

/-- An operation a law may declare. -/
inductive LawOp where
  | conditionalLaw
  | interventionLaw
  | linearMap
  | mean
  | quantile
  | cdf
  deriving DecidableEq, Repr

/-- The world a quantity lives in. -/
inductive Reading where
  | observational
  | interventional
  | counterfactual
  deriving DecidableEq, Repr

/-- How a missing premise is supplied. -/
inductive Supply where
  | derive
  | test
  | assume
  | evidence
  | none
  deriving DecidableEq, Repr

/-- What an operation does to standing. -/
inductive StandingEffect where
  | preserves
  | breaks
  | unmeasurable
  deriving DecidableEq, Repr

/-- A declaration admission reads. Standing is a rank: a larger number is higher. -/
structure Decl where
  ops : List LawOp
  modelBacked : Bool
  reading : Reading
  subjectOutcome : Bool
  basisPredictive : Bool
  regime : Nat
  obligations : List Nat
  standing : Nat

def StandingEffect.of : Operation → StandingEffect
  | .transport | .reconcile | .stack | .interval => .breaks
  | .assess | .attribute => .unmeasurable
  | .condition | .rollForward | .nowcast | .aggregate | .intervene | .counterfactual | .decide =>
    .preserves

/-- The standing of the output. A break or an unmeasurable result carries the floor. -/
def nextStanding (op : Operation) (d : Decl) : Nat :=
  match StandingEffect.of op with
  | .preserves => d.standing
  | .breaks | .unmeasurable => 0

def nextReading (op : Operation) (d : Decl) : Reading :=
  match op with
  | .intervene => .interventional
  | .nowcast => .observational
  | .counterfactual => .counterfactual
  | .rollForward => if d.regime = 0 then .observational else .interventional
  | .transport | .condition | .aggregate | .reconcile | .stack | .interval | .assess
    | .decide | .attribute =>
    d.reading

/-- Intervene replaces the regime; a nowcast reads the observed regime. -/
def nextRegime (op : Operation) (d : Decl) : Nat :=
  match op with
  | .intervene => d.regime + 1
  | .nowcast => 0
  | .transport | .condition | .rollForward | .aggregate | .reconcile | .stack
    | .counterfactual | .interval | .assess | .decide | .attribute =>
    d.regime

/-- The obligation the operation itself adds. Input obligations are kept in front of it. -/
def added : Operation → List Nat
  | .transport => [1]
  | .condition => [2]
  | .rollForward => [3]
  | .nowcast => [4]
  | .aggregate => [5]
  | .reconcile => [6]
  | .stack => [7]
  | .intervene => [8]
  | .counterfactual => [9]
  | .interval => [10]
  | .assess => [11]
  | .decide => [12]
  | .attribute => [13]

/-- The declared law an operation yields. -/
def apply (op : Operation) (d : Decl) : Decl :=
  { d with
    reading := nextReading op d
    regime := nextRegime op d
    obligations := d.obligations ++ added op
    standing := nextStanding op d }

/-- Whether the output is a law. Interval, assess, decide and attribute return reports. -/
def carriesLaw : Operation → Bool
  | .interval | .assess | .decide | .attribute => false
  | .transport | .condition | .rollForward | .nowcast | .aggregate | .reconcile | .stack
    | .intervene | .counterfactual =>
    true

/-- Admission is a predicate on the declaration. It is the check `admit` reads. -/
def admits (op : Operation) (d : Decl) : Prop :=
  match op with
  | .condition => LawOp.conditionalLaw ∈ d.ops
  | .rollForward | .nowcast | .counterfactual => d.modelBacked = true
  | .aggregate | .reconcile => LawOp.linearMap ∈ d.ops
  | .intervene => LawOp.interventionLaw ∈ d.ops
  | .interval => LawOp.mean ∈ d.ops ∨ LawOp.quantile ∈ d.ops
  | .decide => d.reading = .interventional ∧ d.subjectOutcome = true ∧ d.basisPredictive = true
  | .transport | .stack | .assess | .attribute => True

/-- The supply of the premise the admission check names, where it names one. -/
def checkSupply : Operation → Supply
  | .aggregate | .reconcile => .derive
  | .condition | .rollForward | .nowcast | .intervene | .counterfactual | .interval | .decide =>
    .assume
  | .transport | .stack | .assess | .attribute => .none

theorem check_supply :
    checkSupply .aggregate = .derive ∧
    checkSupply .reconcile = .derive ∧
    checkSupply .condition = .assume ∧
    checkSupply .intervene = .assume ∧
    checkSupply .interval = .assume ∧
    checkSupply .decide = .assume ∧
    checkSupply .transport = .none := by
  decide

theorem apply_standing (op : Operation) (d : Decl) :
    (apply op d).standing ≤ d.standing := by
  cases op <;> simp [apply, nextStanding, StandingEffect.of]

theorem apply_obligations (op : Operation) (d : Decl) (o : Nat) (h : o ∈ d.obligations) :
    o ∈ (apply op d).obligations := by
  simp [apply, List.mem_append]
  exact Or.inl h

theorem apply_reading (op : Operation) (d : Decl) :
    (apply op d).reading = nextReading op d := by
  simp [apply]

theorem apply_regime (op : Operation) (d : Decl) :
    (apply op d).regime = nextRegime op d := by
  simp [apply]

/-- An admitted operation yields the declared law the specification names. -/
theorem admitted_yields (op : Operation) (d : Decl) (_h : admits op d) :
    (apply op d).reading = nextReading op d ∧
    (apply op d).regime = nextRegime op d ∧
    (apply op d).obligations = d.obligations ++ added op ∧
    (apply op d).standing = nextStanding op d ∧
    (carriesLaw op = true ∨ op = .interval ∨ op = .assess ∨ op = .decide ∨ op = .attribute) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact apply_reading op d
  · exact apply_regime op d
  · simp [apply]
  · simp [apply]
  · cases op <;> decide

/-- A sequence of operations, of any length. -/
def run : List Operation → Decl → Decl
  | [] => id
  | op :: rest => fun d => run rest (apply op d)

theorem run_standing (ops : List Operation) (d : Decl) :
    (run ops d).standing ≤ d.standing := by
  induction ops generalizing d with
  | nil => exact Nat.le_refl _
  | cons op rest ih =>
    exact Nat.le_trans (ih (apply op d)) (apply_standing op d)

theorem run_obligations (ops : List Operation) (d : Decl) (o : Nat) (h : o ∈ d.obligations) :
    o ∈ (run ops d).obligations := by
  induction ops generalizing d with
  | nil => simpa [run] using h
  | cons op rest ih =>
    exact ih (apply op d) (apply_obligations op d o h)

/-- No operation in a sequence raises standing, and every obligation is kept. -/
theorem sequence_keeps (ops : List Operation) (d : Decl) (o : Nat) (h : o ∈ d.obligations) :
    (run ops d).standing ≤ d.standing ∧ o ∈ (run ops d).obligations :=
  ⟨run_standing ops d, run_obligations ops d o h⟩

/-- A declaration check the kernel decides. -/
inductive KCheck where
  | conditionalLaw
  | interventionLaw
  | linearMap
  | meanOrQuantile
  | quantileOrCdf
  | modelBacked
  | readingInterventional
  | subjectOutcome
  | basisPredictive
  deriving DecidableEq, Repr

/-- The facts the kernel reads off a declaration. -/
structure KFacts where
  conditionalLaw : Bool
  interventionLaw : Bool
  linearMap : Bool
  mean : Bool
  quantile : Bool
  cdf : Bool
  modelBacked : Bool
  readingInterventional : Bool
  subjectOutcome : Bool
  basisPredictive : Bool

/-- Whether the check fails. This is `admission::check_fails`. -/
def checkFails (check : KCheck) (facts : KFacts) : Bool :=
  match check with
  | .conditionalLaw => !facts.conditionalLaw
  | .interventionLaw => !facts.interventionLaw
  | .linearMap => !facts.linearMap
  | .meanOrQuantile => !(facts.mean || facts.quantile)
  | .quantileOrCdf => !(facts.quantile || facts.cdf)
  | .modelBacked => !facts.modelBacked
  | .readingInterventional => !facts.readingInterventional
  | .subjectOutcome => !facts.subjectOutcome
  | .basisPredictive => !facts.basisPredictive

/-- Whether the operation admits the facts. This is `admission::admits`. -/
def admitsBool (op : Operation) (facts : KFacts) : Bool :=
  match op with
  | .condition => !checkFails .conditionalLaw facts
  | .rollForward | .nowcast | .counterfactual => !checkFails .modelBacked facts
  | .aggregate | .reconcile => !checkFails .linearMap facts
  | .intervene => !checkFails .interventionLaw facts
  | .interval => !checkFails .meanOrQuantile facts
  | .decide =>
    !checkFails .readingInterventional facts && !checkFails .subjectOutcome facts &&
      !checkFails .basisPredictive facts
  | .transport | .stack | .assess | .attribute => true

end Antecedent.Composition
