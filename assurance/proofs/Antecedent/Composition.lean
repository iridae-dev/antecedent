/-
The composition rule (ADR 0049).

Admission is a predicate on a declaration. An admitted operation yields a declared
law whose reading, regime and obligations are the ones the operation specifies.
No operation raises standing. Both hold for a sequence of every length.

The operation names are the names of `TableOperation`. Supplies are the ones
`admit` reads. Concrete digests and evidence are outside this model.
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
  obligations : List String
  standing : Nat

def StandingEffect.of : Operation → StandingEffect
  | .transport | .reconcile | .stack | .interval => .breaks
  | .assess | .attribute => .unmeasurable
  | .condition | .rollForward | .nowcast | .aggregate | .intervene | .counterfactual | .decide =>
    .preserves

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
  | .counterfactual => max 1 d.regime
  | .transport | .condition | .rollForward | .aggregate | .reconcile | .stack
    | .interval | .assess | .decide | .attribute =>
    d.regime

/-- The default interval group is conformal. Model-based intervals use the
    quantile-or-CDF kernel check, never the default predictor check. -/
inductive Group where
  | defaultOp (operation : Operation)
  | modelBased
  deriving DecidableEq, Repr

def Group.op : Group → Operation
  | .defaultOp op => op
  | .modelBased => .interval

def Group.standingEffect : Group → StandingEffect
  | .defaultOp op => StandingEffect.of op
  | .modelBased => .unmeasurable

/-- The standing of the output. A break or an unmeasurable result carries the floor.
    It reads the group's own effect: a model-based interval is unmeasurable, a
    conformal one breaks. -/
def nextStanding (g : Group) (d : Decl) : Nat :=
  match g.standingEffect with
  | .preserves => d.standing
  | .breaks | .unmeasurable => 0

/-- Possible obligation kinds of the method. A concrete request supplies
    the evidence and scope of each actual obligation. -/
def Group.added : Group → List String
  | .modelBased => []
  | .defaultOp op => match op with
    | .transport => ["selection_diagram", "invariance", "no_unmodelled_selection", "positivity", "member_prior"]
    | .condition => ["measurement_model", "noise_variance", "missing_at_random"]
    | .rollForward => ["mechanism_constancy", "initial_state", "parameter_treatment", "model_correctness"]
    | .nowcast => ["missing_at_random", "preliminary_measures_revised", "parameter_treatment", "model_correctness"]
    | .aggregate => ["units_mapping", "population_partition", "independence"]
    | .reconcile => ["unbiased_base_forecasts", "error_covariance_estimator", "normal_approximation"]
    | .stack => ["fit_dependence", "weights_across_populations"]
    | .intervene => ["identification", "positivity", "domain", "modularity", "ignorability_given_conditioning"]
    | .counterfactual => ["coupling", "rank_preservation"]
    | .interval => ["exchangeability", "calibration_regime", "calibration_population", "dependence"]
    | .assess => ["regime_equivalence", "dependence_design"]
    | .decide | .attribute => []

/-- The declared law an operation yields. -/
def apply (g : Group) (d : Decl) : Decl :=
  { d with
    reading := nextReading g.op d
    regime := nextRegime g.op d
    obligations := d.obligations ++ g.added
    standing := nextStanding g d }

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

theorem apply_standing (g : Group) (d : Decl) :
    (apply g d).standing ≤ d.standing := by
  simp [apply, nextStanding]
  split <;> simp

theorem apply_obligations (g : Group) (d : Decl) (o : String) (h : o ∈ d.obligations) :
    o ∈ (apply g d).obligations := by
  simp [apply, List.mem_append]
  exact Or.inl h

theorem apply_reading (g : Group) (d : Decl) :
    (apply g d).reading = nextReading g.op d := by
  simp [apply]

theorem apply_regime (g : Group) (d : Decl) :
    (apply g d).regime = nextRegime g.op d := by
  simp [apply]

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

def factsOf (d : Decl) : KFacts :=
  ⟨decide (.conditionalLaw ∈ d.ops), decide (.interventionLaw ∈ d.ops),
   decide (.linearMap ∈ d.ops), decide (.mean ∈ d.ops), decide (.quantile ∈ d.ops),
   decide (.cdf ∈ d.ops), d.modelBacked, decide (d.reading = .interventional),
   d.subjectOutcome, d.basisPredictive⟩

def admitsGroup (g : Group) (d : Decl) : Prop :=
  match g with
  | .defaultOp op => admits op d
  | .modelBased => .quantile ∈ d.ops ∨ .cdf ∈ d.ops

def accepts (g : Group) (d : Decl) : Bool :=
  match g with
  | .defaultOp op => admitsBool op (factsOf d)
  | .modelBased => !checkFails .quantileOrCdf (factsOf d)

theorem projection_iff (op : Operation) (d : Decl) :
    admitsBool op (factsOf d) = true ↔ admits op d := by
  cases op <;> simp [admitsBool, admits, factsOf, checkFails, and_assoc]

theorem accepts_iff (g : Group) (d : Decl) :
    accepts g d = true ↔ admitsGroup g d := by
  cases g with
  | defaultOp op => exact projection_iff op d
  | modelBased => simp [accepts, admitsGroup, checkFails, factsOf]

/-- The order and supply of all declaration checks. Concrete request
    premises (such as independent calibration rows) are decided later. -/
def Group.checks : Group → List (KCheck × Supply)
  | .modelBased => [(.quantileOrCdf, .none)]
  | .defaultOp op => match op with
    | .condition => [(.conditionalLaw, .assume)]
    | .rollForward | .nowcast | .counterfactual => [(.modelBacked, .assume)]
    | .aggregate | .reconcile => [(.linearMap, .derive)]
    | .intervene => [(.interventionLaw, .assume)]
    | .interval => [(.meanOrQuantile, .assume)]
    | .decide => [(.readingInterventional, .assume), (.subjectOutcome, .none),
                  (.basisPredictive, .assume)]
    | .transport | .stack | .assess | .attribute => []

def unmet (g : Group) (d : Decl) : List (KCheck × Supply) :=
  g.checks.filter fun pair => checkFails pair.1 (factsOf d)

theorem check_supply (g : Group) (d : Decl) (k : KCheck) (s : Supply) :
    (k, s) ∈ unmet g d ↔ (k, s) ∈ g.checks ∧ checkFails k (factsOf d) = true := by
  simp [unmet]

theorem unmet_empty_iff (g : Group) (d : Decl) :
    unmet g d = [] ↔ admitsGroup g d := by
  rw [← accepts_iff]
  cases g with
  | modelBased => simp [unmet, Group.checks, accepts, List.filter_eq_nil_iff]
  | defaultOp op =>
    cases op <;> simp [unmet, Group.checks, accepts, admitsBool, List.filter_eq_nil_iff,
      and_assoc]

/-- Capabilities of the produced form come from the selected method. They must
    be read again before the next admission, even when the reading is unchanged. -/
structure OutputFacts where
  ops : List LawOp
  modelBacked : Bool
  subjectOutcome : Bool
  basisPredictive : Bool

def advance (g : Group) (d : Decl) (out : OutputFacts) : Decl :=
  { apply g d with
    ops := out.ops, modelBacked := out.modelBacked,
    subjectOutcome := out.subjectOutcome, basisPredictive := out.basisPredictive }

/-- Zero represents an entirely observed regime. A counterfactual has at
    least one scheduled coordinate, even when its input was observational. -/
def compatible (d : Decl) : Prop := d.reading = .observational ↔ d.regime = 0

theorem advance_compatible (g : Group) (d : Decl) (out : OutputFacts)
    (h : compatible d) : compatible (advance g d out) := by
  unfold compatible at *
  cases hg : g.op <;>
    simp [advance, apply, nextReading, nextRegime, hg, h] <;> split <;> simp_all

inductive StepResult where
  | refused
  | terminal (report : Decl)
  | law (next : Decl)

def step (g : Group) (d : Decl) (out : OutputFacts) : StepResult :=
  if accepts g d then
    if carriesLaw g.op then .law (advance g d out) else .terminal (advance g d out)
  else .refused

theorem admitted_yields (g : Group) (d : Decl) (out : OutputFacts)
    (h : admitsGroup g d) :
    step g d out = (if carriesLaw g.op then .law (advance g d out)
                    else .terminal (advance g d out)) := by
  simp [step, (accepts_iff g d).mpr h]

/-- A terminal result can finish a sequence but cannot feed another operation. -/
def run : List (Group × OutputFacts) → Decl → StepResult
  | [], d => .law d
  | (g, out) :: rest, d =>
    match step g d out with
    | .refused => .refused
    | .terminal report => if rest.isEmpty then .terminal report else .refused
    | .law next => run rest next

theorem rejected_stops (g : Group) (d : Decl) (out : OutputFacts) (rest)
    (h : ¬ admitsGroup g d) : run ((g, out) :: rest) d = .refused := by
  simp [run, step, accepts_iff, h]

theorem terminal_stops (g : Group) (d : Decl) (out : OutputFacts) (next rest)
    (h : carriesLaw g.op = false) :
    run ((g, out) :: next :: rest) d = .refused := by
  cases ha : accepts g d <;> simp [run, step, h, ha]

/-- Declarative legality uses only the premises of each group. A report
    consumes the final input and never supplies a law to another step. -/
def Legal : List (Group × OutputFacts) → Decl → Prop
  | [], _ => True
  | (g, out) :: rest, d =>
    admitsGroup g d ∧
      if carriesLaw g.op then Legal rest (advance g d out) else rest = []

theorem run_iff_legal (ops : List (Group × OutputFacts)) (d : Decl) :
    run ops d ≠ .refused ↔ Legal ops d := by
  induction ops generalizing d with
  | nil => simp [run, Legal]
  | cons pair rest ih =>
    obtain ⟨g, out⟩ := pair
    by_cases h : admitsGroup g d
    · rw [run, admitted_yields g d out h, Legal]
      cases hc : carriesLaw g.op
      · cases rest <;> simp [h]
      · simpa [h] using ih (advance g d out)
    · rw [rejected_stops g d out rest h, Legal]
      simp [h]

def Preserves (source : Decl) (result : StepResult) : Prop :=
  match result with
  | .refused => True
  | .terminal d | .law d =>
    d.standing ≤ source.standing ∧ ∀ o ∈ source.obligations, o ∈ d.obligations

theorem sequence_keeps (ops : List (Group × OutputFacts)) (d : Decl) :
    Preserves d (run ops d) := by
  induction ops generalizing d with
  | nil => exact ⟨Nat.le_refl _, fun _ h => h⟩
  | cons pair rest ih =>
    obtain ⟨g, out⟩ := pair
    have low : (advance g d out).standing ≤ d.standing := apply_standing g d
    have keep : ∀ o ∈ d.obligations, o ∈ (advance g d out).obligations :=
      apply_obligations g d
    by_cases h : admitsGroup g d
    · rw [run, admitted_yields g d out h]
      cases hc : carriesLaw g.op with
      | false =>
        cases rest with
        | nil => exact ⟨low, keep⟩
        | cons => exact True.intro
      | true =>
        change Preserves d (run rest (advance g d out))
        specialize ih (advance g d out)
        generalize run rest (advance g d out) = result at ih ⊢
        cases result <;> simp only [Preserves] at ih ⊢ <;> try trivial
        all_goals
          exact ⟨Nat.le_trans ih.1 low, fun o ho => ih.2 o (keep o ho)⟩
    · rw [rejected_stops g d out rest h]
      exact True.intro

/-- A successful sequence appends exactly the declared lists, in order,
    including repeated kinds from distinct steps. -/
def resultingObligations : StepResult → Option (List String)
  | .refused => none
  | .law d | .terminal d => some d.obligations

theorem sequence_obligations (ops : List (Group × OutputFacts)) (d : Decl)
    (h : Legal ops d) :
    resultingObligations (run ops d) =
      some (d.obligations ++ ops.flatMap fun p => p.1.added) := by
  induction ops generalizing d with
  | nil => simp [run, resultingObligations]
  | cons pair rest ih =>
    obtain ⟨g, out⟩ := pair
    rw [Legal] at h
    rw [run, admitted_yields g d out h.1]
    cases hc : carriesLaw g.op with
    | false =>
      have empty : rest = [] := by simpa [hc] using h.2
      subst rest
      simp [resultingObligations, advance, apply]
    | true =>
      have tail : Legal rest (advance g d out) := by simpa [hc] using h.2
      simpa [advance, apply, List.append_assoc] using ih (advance g d out) tail

/-- Production declarations sort and deduplicate concrete obligations.
    Replay compares the set of kinds after this projection. -/
theorem resulting_kinds (ops : List (Group × OutputFacts)) (d : Decl)
    (h : Legal ops d) (kind : String) :
    kind ∈ (resultingObligations (run ops d)).getD [] ↔
      kind ∈ d.obligations ∨ ∃ p ∈ ops, kind ∈ p.1.added := by
  rw [sequence_obligations ops d h]
  simp

/-- A producer can be replaced without inspecting its history. Roll-forward
also needs the regime's zero test to determine the next reading. -/
def SameShape (a b : Decl) : Prop :=
  factsOf a = factsOf b ∧ (a.regime = 0 ↔ b.regime = 0)

theorem advance_shape (g : Group) (out : OutputFacts) (a b : Decl) (h : SameShape a b) :
    SameShape (advance g a out) (advance g b out) := by
  obtain ⟨facts, hz⟩ := h
  have hr := congrArg KFacts.readingInterventional facts
  change decide (a.reading = .interventional) = decide (b.reading = .interventional) at hr
  cases hg : g.op <;>
    simp [SameShape, factsOf, advance, apply, nextReading, nextRegime, hg, hz, hr]

theorem continuation_iff (xs : List (Group × OutputFacts)) (a b : Decl) (h : SameShape a b) :
    Legal xs a ↔ Legal xs b := by
  induction xs generalizing a b with
  | nil => simp [Legal]
  | cons p xs ih =>
    obtain ⟨g, out⟩ := p
    have same : accepts g a = accepts g b := by unfold accepts; rw [h.1]
    simp only [Legal, ← accepts_iff, same, ih _ _ (advance_shape g out a b h)]

theorem run_append_law (xs ys : List (Group × OutputFacts)) (a b : Decl)
    (h : run xs a = .law b) : run (xs ++ ys) a = run ys b := by
  induction xs generalizing a with
  | nil => simp [run] at h; subst a; rfl
  | cons p xs ih =>
    obtain ⟨g, out⟩ := p
    cases hs : step g a out with
    | refused => simp [run, hs] at h
    | terminal report => cases xs <;> simp [run, hs] at h
    | law next => simp [run, hs] at h ⊢; exact ih next h

theorem replace_prefix (xs ys tail : List (Group × OutputFacts)) (a b x y : Decl)
    (hx : run xs a = .law x) (hy : run ys b = .law y) (shape : SameShape x y) :
    run (xs ++ tail) a ≠ .refused ↔ run (ys ++ tail) b ≠ .refused := by
  rw [run_append_law xs tail a x hx, run_append_law ys tail b y hy,
      run_iff_legal, run_iff_legal]
  exact continuation_iff tail x y shape

end Antecedent.Composition
