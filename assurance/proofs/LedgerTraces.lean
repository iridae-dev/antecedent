import Antecedent.LedgerMachine

/-!
Enumerates the operation sequences of the evidence-ledger transition system and writes them,
with the model's expected outcome after every step, to the trace file that the production
ledger is replayed against.

    lake exe ledger_traces [path]

writes `traces/ledger_machine_traces.json` by default. Each scope fixes a prefix (operations
applied first, in every trace), an alphabet of operations and a length; the file lists every
sequence of up to that many alphabet operations after the prefix, shortest first, and within a
length in the order of the alphabet. A record `[parent, symbol, outcome]` is the trace of its
parent followed by the alphabet operation `symbol`; a prefix operation has `symbol` equal to
`-1 - its position in the prefix`. Records are in order, so a parent precedes its children.
The outcome after a step is the refusal detail or `ok`, then the status of every source in
the ledger and of every result: stored, and `>` the effective status when a pending
reclassification would give another.
-/

open Antecedent.LedgerMachine

/-! ## The sources the sequences draw on -/

/-- The declaration behind each source number. A number always stands for one declaration; a
parent has a smaller number than its child. -/
def catalogue : List Decl :=
  [ { id := 0, kind := .fittedModel, parents := [], transported := false }
  , { id := 1, kind := .fittedModel, parents := [], transported := false }
  , { id := 2, kind := .fittedModel, parents := [0], transported := false }
  , { id := 3, kind := .fittedModel, parents := [], transported := false }
  , { id := 4, kind := .prior, parents := [], transported := false }
  , { id := 5, kind := .fittedModel, parents := [], transported := true }
  , { id := 6, kind := .fittedModel, parents := [], transported := true }
  , { id := 7, kind := .fittedModel, parents := [4, 1], transported := false }
  , { id := 8, kind := .fittedModel, parents := [0, 1, 4], transported := false }
  , { id := 9, kind := .fittedModel, parents := [0, 0], transported := false } ]

def decl (i : Nat) : Decl :=
  (catalogue.find? (fun d => d.id == i)).getD
    { id := i, kind := .fittedModel, parents := [], transported := false }

/-! ## Operations -/

def add (i : Nat) : LedgerOperation := .add (decl i)
def update (t r : Nat) : LedgerOperation := .update t (decl r)
def replaceOp (t r : Nat) : LedgerOperation := .replace t (decl r)
def supersede (t r : Nat) : LedgerOperation := .supersede t (decl r)
def withdraw (t : Nat) : LedgerOperation := .withdraw t true
def combine (r : Nat) (o : Synthesis) (replaces : Option Nat := none) : LedgerOperation :=
  .combine { result := r, operation := o, replaces := replaces }

/-- A scope of the enumeration. -/
structure Scope where
  name : String
  prefixOps : List LedgerOperation
  alphabet : List LedgerOperation
  length : Nat

def scopes : List Scope :=
  [ { name := "sources"
      prefixOps := []
      alphabet :=
        [ add 0, add 1, add 2, update 0 3, replaceOp 1 3, supersede 0 3, withdraw 0
        , replaceOp 0 2
        , combine 0 (.statisticalPooling [1, 2])
        , combine 1 (.repeatedObservationUse [0, 1] true) ]
      length := 4 }
  , { name := "results"
      prefixOps := [add 0, add 1, add 4, add 5]
      alphabet :=
        [ combine 0 (.statisticalPooling [0, 1])
        , combine 1 (.evidenceReuse 0)
        , combine 2 (.statisticalPooling [0, 1]) (some 0)
        , combine 3 (.bayesianBorrowing [4] [1])
        , combine 4 (.causalTransport [5] [1])
        , combine 5 (.evidenceReuse 1)
        , withdraw 1
        , .revalidateDownstream ]
      length := 5 }
  , { name := "refusals"
      prefixOps := [add 0, add 1, add 4, add 5, add 6]
      alphabet :=
        [ combine 0 (.statisticalPooling [0, 1])
        , combine 1 (.statisticalPooling [0])
        , combine 2 (.statisticalPooling [0, 0])
        , combine 3 (.bayesianBorrowing [4] [1])
        , combine 4 (.bayesianBorrowing [4] [])
        , combine 5 (.bayesianBorrowing [0] [1])
        , combine 6 (.causalTransport [5] [1])
        , combine 7 (.causalTransport [] [1])
        , combine 8 (.causalTransport [1] [0])
        , combine 9 (.causalTransport [5] [6])
        , combine 10 (.causalTransport [5] [5])
        , combine 11 (.repeatedObservationUse [0, 1] true)
        , combine 12 (.repeatedObservationUse [0] false)
        , combine 13 (.evidenceReuse 7)
        , withdraw 4
        , withdraw 1
        , withdraw 9
        , .withdraw 0 false
        , supersede 4 3
        , replaceOp 4 3
        , .revalidateDownstream ]
      length := 3 }
  , { name := "parents"
      prefixOps := [add 4, add 1, add 0, add 7, add 8, add 3]
      alphabet :=
        [ withdraw 1
        , withdraw 0
        , combine 0 (.statisticalPooling [8, 3])
        , combine 1 (.statisticalPooling [7, 3]) ]
      length := 2 }
  , { name := "repeated_parent"
      prefixOps := [add 0]
      alphabet := [add 9]
      length := 1 } ]

/-! ## Checks on the scopes -/

def declsOf : LedgerOperation → List Decl
  | .add d | .update _ d | .replace _ d | .supersede _ d => [d]
  | _ => []

def combinesOf : List LedgerOperation → List CombinationRequest
  | [] => []
  | .combine r :: rest => r :: combinesOf rest
  | _ :: rest => combinesOf rest

/-- Every declaration is the catalogue's, a parent has a smaller number than its child, and
within a scope every result number names one combination. -/
def scopesConsistent : Bool :=
  catalogue.all (fun d => d.parents.all fun p => p < d.id) &&
  scopes.all fun sc =>
    let ops := sc.prefixOps ++ sc.alphabet
    (ops.flatMap declsOf).all (fun d => catalogue.contains d) &&
    (combinesOf ops).all (fun r => (combinesOf ops).all (fun r' => r.result != r'.result || r == r'))

/-! ## Rendering -/

def natList (l : List Nat) : String := "[" ++ ",".intercalate (l.map toString) ++ "]"

def optNat : Option Nat → String
  | none => "null"
  | some n => toString n

def obj (fields : List (String × String)) : String :=
  "{" ++ ",".intercalate (fields.map fun (k, v) => "\"" ++ k ++ "\":" ++ v) ++ "}"

def str (s : String) : String := "\"" ++ s ++ "\""

def kindName : Kind → String
  | .observationSet => "observation_set"
  | .prior => "prior"
  | .fittedModel => "fitted_model"

def declJson (d : Decl) : String :=
  obj [("id", toString d.id), ("kind", str (kindName d.kind)), ("parents", natList d.parents),
       ("transported", toString d.transported)]

def synthJson : Synthesis → String
  | .statisticalPooling s => obj [("kind", str "statistical_pooling"), ("sources", natList s)]
  | .bayesianBorrowing p l =>
    obj [("kind", str "bayesian_borrowing"), ("priors", natList p), ("likelihood", natList l)]
  | .causalTransport t n =>
    obj [("kind", str "causal_transport"), ("transported", natList t), ("native", natList n)]
  | .evidenceReuse o => obj [("kind", str "evidence_reuse"), ("of", toString o)]
  | .repeatedObservationUse s st =>
    obj [("kind", str "repeated_observation_use"), ("sources", natList s),
         ("stage_stated", toString st)]

def opJson : LedgerOperation → String
  | .add d => obj [("op", str "add"), ("source", toString d.id)]
  | .update t d => obj [("op", str "update"), ("target", toString t), ("replacement", toString d.id)]
  | .replace t d => obj [("op", str "replace"), ("target", toString t), ("replacement", toString d.id)]
  | .withdraw t r => obj [("op", str "withdraw"), ("target", toString t), ("reason_stated", toString r)]
  | .supersede t d => obj [("op", str "supersede"), ("target", toString t), ("replacement", toString d.id)]
  | .revalidateDownstream => obj [("op", str "revalidate_downstream")]
  | .combine r =>
    obj [("op", str "combine"), ("result", toString r.result), ("operation", synthJson r.operation),
         ("replaces", optNat r.replaces)]

def showSourceStatus : SourceStatus → String
  | .active => "A"
  | .withdrawn o => s!"W{o}"
  | .superseded b o => s!"S{b}.{o}"
  | .replaced b o => s!"R{b}.{o}"
  | .updated b o => s!"U{b}.{o}"

def showResultStatus : ResultStatus → String
  | .valid => "V"
  | .needsRecompute c => s!"N{c}"
  | .withdrawn c => s!"W{c}"
  | .replaced b o => s!"P{b}.{o}"

def showSources (s : State) : String :=
  let sorted := (s.sources.toArray.qsort (fun a b => a.decl.id < b.decl.id)).toList
  " ".intercalate (sorted.map fun e => s!"s{e.decl.id}{showSourceStatus e.status}")

def showResults (s : State) : String :=
  let sorted := (s.results.toArray.qsort (fun a b => a.id < b.id)).toList
  " ".intercalate (sorted.map fun e =>
    let stored := showResultStatus e.status
    match effStatus s e.id with
    | some eff => if eff = e.status then s!"r{e.id}{stored}" else s!"r{e.id}{stored}>{showResultStatus eff}"
    | none => s!"r{e.id}{stored}")

/-- The expected outcome after a step: `ok` or the refusal detail, the sources, the results. -/
def outcome (s : State) (r : Option Refusal) : String :=
  (match r with | none => "ok" | some r => r.detail) ++ "|" ++ showSources s ++ "|" ++ showResults s

/-! ## Enumeration -/

structure Tally where
  records : Nat := 0
  accepted : Nat := 0
  refused : Nat := 0
  details : List String := []

def Tally.note (t : Tally) (r : Option Refusal) : Tally :=
  match r with
  | none => { t with records := t.records + 1, accepted := t.accepted + 1 }
  | some r =>
    { t with
      records := t.records + 1
      refused := t.refused + 1
      details := if t.details.contains r.detail then t.details else t.details ++ [r.detail] }

/-- One record of the trace file. -/
def record (parent symbol : Int) (out : String) : String :=
  "[" ++ toString parent ++ "," ++ toString symbol ++ "," ++ str out ++ "]"

/-- Write one scope and return its tally. -/
def writeScope (h : IO.FS.Handle) (sc : Scope) (firstScope : Bool) : IO Tally := do
  h.putStr ((if firstScope then "" else ",\n") ++ "{")
  h.putStr ("\"name\":" ++ str sc.name ++ ",\n")
  h.putStr ("\"prefix\":[" ++ ",".intercalate (sc.prefixOps.map opJson) ++ "],\n")
  h.putStr ("\"alphabet\":[" ++ ",\n".intercalate (sc.alphabet.map opJson) ++ "],\n")
  h.putStr ("\"length\":" ++ toString sc.length ++ ",\n")
  h.putStr "\"records\":[\n"
  let mut tally : Tally := {}
  let mut index : Nat := 0
  let mut state : State := State.empty
  let mut node : Int := -1
  -- the prefix is a chain of records
  for op in sc.prefixOps do
    let (s', r) := apply state op
    tally := tally.note r
    h.putStr ((if index == 0 then "" else ",\n") ++ record node (-1 - (index : Int)) (outcome s' r))
    node := index
    state := s'
    index := index + 1
  let mut level : Array (Int × State) := #[(node, state)]
  for _ in List.range sc.length do
    let mut next : Array (Int × State) := #[]
    for (parent, ps) in level do
      let mut symbol : Nat := 0
      for op in sc.alphabet do
        let (s', r) := apply ps op
        tally := tally.note r
        h.putStr ((if index == 0 then "" else ",\n") ++ record parent symbol (outcome s' r))
        next := next.push ((index : Int), s')
        index := index + 1
        symbol := symbol + 1
    level := next
  h.putStr "\n],\n"
  h.putStr ("\"counts\":" ++ obj [("records", toString tally.records),
    ("accepted", toString tally.accepted), ("refused", toString tally.refused),
    ("refusals_seen", "[" ++ ",".intercalate (tally.details.map str) ++ "]")] ++ "}")
  return tally

def main (args : List String) : IO UInt32 := do
  if !scopesConsistent then
    IO.eprintln "the scopes are inconsistent with the catalogue"
    return 1
  let path := args.headD "traces/ledger_machine_traces.json"
  IO.FS.withFile path .write fun h => do
    h.putStr "{\n\"format\":\"ledger_machine_traces\",\n"
    h.putStr ("\"description\":" ++ str ("Every sequence of up to `length` operations from `alphabet` after `prefix`, shortest first, with the outcome the evidence-ledger specification expects after each step. A record is [parent record or -1, alphabet position (a prefix operation is -1 - its position), outcome]. An outcome is `ok` or the refusal detail, `|`, the sources (s<number> then A, W<op>, S<successor>.<op>, R<successor>.<op> or U<successor>.<op>), `|`, the results (r<number> then V, N<op>, W<op> or P<result>.<op>, then `>` and the effective status when a pending reclassification gives another). An <op> is a position in the ledger log. Sources are examined in the order of their numbers.") ++ ",\n")
    h.putStr ("\"catalogue\":[" ++ ",\n".intercalate (catalogue.map declJson) ++ "],\n")
    h.putStr "\"scopes\":[\n"
    let mut first := true
    for sc in scopes do
      let _ ← writeScope h sc first
      first := false
    h.putStr "\n]}\n"
  return 0
