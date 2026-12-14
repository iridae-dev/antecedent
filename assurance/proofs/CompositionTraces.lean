import Antecedent.Composition
import Lean

/-!
The finite declaration adapter. A transition returns either the failed checks, a terminal
report, or the next fixture. The Rust replay expands this graph into all pairs and exactly
the triples with a surviving prefix. Names below are independent of the Rust specifications.
Only the first method of a carrying group is exercised.
-/
open Antecedent.Composition Lean

namespace CompositionTraces

def groups : List Group :=
  [.defaultOp .transport, .defaultOp .condition, .defaultOp .rollForward, .defaultOp .nowcast,
   .defaultOp .aggregate, .defaultOp .reconcile, .defaultOp .stack, .defaultOp .intervene,
   .defaultOp .counterfactual, .defaultOp .interval, .modelBased, .defaultOp .assess,
   .defaultOp .decide, .defaultOp .attribute]

def idOf : Group → String
  | .defaultOp .interval => "interval.conformal"
  | .modelBased => "interval.model_based"
  | .defaultOp op => op.name

def premise : KCheck → String
  | .quantileOrCdf => "quantile_or_cdf"
  | .conditionalLaw => "conditional_law"
  | .interventionLaw => "intervention_law"
  | .modelBacked => "model"
  | .linearMap => "linear_map"
  | .meanOrQuantile => "predictor"
  | .readingInterventional => "observational_outcome"
  | .subjectOutcome => "subject"
  | .basisPredictive => "predictive_basis"

def supplyName : Supply → String
  | .derive => "derive"
  | .test => "test"
  | .assume => "assume"
  | .evidence => "evidence"
  | .none => "none"

def reasons (checks : List (KCheck × Supply)) : List Json :=
  checks.map fun (c, supply) =>
    Json.mkObj [("premise", .str (premise c)), ("supply", .str (supplyName supply))]

def output : Group → String
  | .modelBased => "no_coverage"
  | .defaultOp op => match op with
    | .transport | .interval => "not_measured"
    | .condition | .nowcast | .aggregate | .reconcile | .intervene => "exact"
    | .rollForward | .stack | .counterfactual => "model_conditional"
    | .assess => "attests"
    | .decide => "terminal"
    | .attribute => "no_coverage"

def forms := ["moments", "gaussian", "mixture", "table", "location_scale", "product", "draws"]

def ops (form : String) (model : Bool) : List LawOp :=
  let base : List LawOp := match form with
    | "moments" => [.mean, .linearMap]
    | "product" => [.mean]
    | "draws" => [.linearMap]
    | _ => [.mean, .linearMap, .quantile, .cdf]
  if model then base ++ [.conditionalLaw, .interventionLaw] else base

def fixtures : List (String × Decl) :=
  forms.flatMap fun form =>
  [false, true].flatMap fun model =>
  [Reading.observational, .interventional, .counterfactual].flatMap fun r =>
  [(true, true), (true, false), (false, true)].map fun (s, b) =>
  (form, ⟨ops form model, model, r, s, b, if r == .observational then 0 else 1, [], 1⟩)

def fixture (form : String) (d : Decl) : Json :=
  Json.mkObj [("form", .str form), ("model_backed", .bool d.modelBacked),
    ("reading", .str (match d.reading with
      | .observational => "observational" | .interventional => "interventional"
      | .counterfactual => "counterfactual")),
    ("subject", .str (if d.subjectOutcome then "outcome" else "parameter")),
    ("basis", .str (if d.basisPredictive then "predictive" else "posterior"))]

def transition (g : Group) (form : String) (d : Decl) : Json :=
  let next := match g.op with
    | .rollForward | .nowcast => "gaussian"
    | .stack => "mixture"
    | .reconcile | .counterfactual => "draws"
    | _ => form
  let model := d.modelBacked && (g.op == .transport || g.op == .intervene)
  let out : OutputFacts := ⟨ops next model, model, g.op == .nowcast || d.subjectOutcome,
                             g.op == .nowcast || d.basisPredictive⟩
  match step g d out with
  | .refused => Json.mkObj [("reasons", toJson (reasons (unmet g d)))]
  | .terminal _ => .null
  | .law law =>
    let index := fixtures.findIdx fun (f, t) =>
      f == next && t.modelBacked == law.modelBacked && t.reading == law.reading &&
      t.subjectOutcome == law.subjectOutcome && t.basisPredictive == law.basisPredictive &&
      t.ops == law.ops
    Json.mkObj [("next", toJson index), ("observed", .bool (law.regime == 0))]

def row (g : Group) : Json := Json.mkObj [
  ("id", .str (idOf g)), ("checks", toJson (reasons g.checks)),
  ("obligations", toJson g.added),
  ("standing", .str (match g.standingEffect with
    | .preserves => "preserves" | .breaks => "breaks" | .unmeasurable => "unmeasurable")),
  ("output", .str (output g)), ("steps", toJson (fixtures.map (Function.uncurry (transition g))))]

end CompositionTraces

open CompositionTraces in
def main (args : List String) : IO Unit := do
  let rows := String.intercalate ",\n" (groups.map fun g => (row g).compress)
  let cases := (toJson (fixtures.map (Function.uncurry fixture))).compress
  IO.FS.writeFile (args.headD "traces/composition_traces.json")
    ("{\"fixtures\":" ++ cases ++ ",\n\"groups\":[\n" ++ rows ++ "\n]}\n")
