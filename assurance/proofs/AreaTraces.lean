import Antecedent.ArtifactAuthority
import Antecedent.PreparedReuse

/-!
Enumerates the operation sequences of the prepared-study, artifact-authority, identity, and
reuse machines and writes the outcomes their specifications expect.

These are not evidence-ledger operations, so they are not scopes of `LedgerTraces.lean`.
Evidence sequences stay in `traces/ledger_machine_traces.json`. Composition uses a separate
declaration graph and the corresponding production admission table.

    lake env lean --run AreaTraces.lean [path]

writes `traces/operation_traces.json` by default. A record is
`[parent or -1, alphabet index (a prefix step is -1 minus its prefix index), status]`.
-/

def str (s : String) : String := "\"" ++ s ++ "\""

def obj (fields : List (String × String)) : String :=
  "{" ++ ",".intercalate (fields.map fun (k, v) => "\"" ++ k ++ "\":" ++ v) ++ "}"

def jsBool : Bool → String
  | true => "true"
  | false => "false"

def record (parent symbol : Int) (status : String) : String :=
  "[" ++ toString parent ++ "," ++ toString symbol ++ "," ++ str status ++ "]"

def noteStatus (seen : List String) (status : String) : List String :=
  if seen.contains status then seen else seen ++ [status]

/-- Write one scope. `step` returns the next state and the status the specification expects. -/
def writeScope {S α} (h : IO.FS.Handle) (firstScope : Bool) (name : String)
    (prefixOps : List (α × String)) (alphabet : List (α × String)) (len : Nat) (init : S)
    (step : S → α → S × String) : IO Unit := do
  h.putStr ((if firstScope then "" else ",\n") ++ "{")
  h.putStr ("\"name\":" ++ str name ++ ",")
  h.putStr ("\"prefix\":[" ++ ",".intercalate (prefixOps.map (·.2)) ++ "],")
  h.putStr ("\"alphabet\":[" ++ ",".intercalate (alphabet.map (·.2)) ++ "],")
  h.putStr ("\"length\":" ++ toString len ++ ",")
  h.putStr "\"records\":["
  let mut state : S := init
  let mut node : Int := -1
  let mut index : Nat := 0
  let mut statuses : List String := []
  for (op, _) in prefixOps do
    let next := step state op
    statuses := noteStatus statuses next.2
    h.putStr ((if index == 0 then "" else ",") ++ record node (-1 - (index : Int)) next.2)
    node := index
    state := next.1
    index := index + 1
  let mut level : Array (Int × S) := #[(node, state)]
  for _ in List.range len do
    let mut nextLevel : Array (Int × S) := #[]
    for (parent, here) in level do
      let mut symbol : Nat := 0
      for (op, _) in alphabet do
        let next := step here op
        statuses := noteStatus statuses next.2
        h.putStr ((if index == 0 then "" else ",") ++ record parent (symbol : Int) next.2)
        nextLevel := nextLevel.push (index, next.1)
        index := index + 1
        symbol := symbol + 1
    level := nextLevel
  let listed := ",".intercalate (statuses.map str)
  h.putStr ("],\"counts\":" ++ obj [("records", toString index), ("statuses", "[" ++ listed ++ "]")] ++ "}")

namespace Prepared

open Antecedent.PreparedReuse

def refusal : Refusal → String
  | .schemaMismatch => "schemaMismatch"
  | .modalityMismatch => "modalityMismatch"
  | .retargetRefused => "retargetRefused"
  | .reuseRefused => "reuseRefused"

/-- The specification's step, plus whether this study still carries the prepare-time score
table. A successful `branch` is `rebind_data`, which prepares the new rows and does not carry
that table, so a later legal retarget is the production refusal `score_table_unavailable`. -/
structure Hold where
  state : State
  table : Bool

def spec (s : State) (op : Op) : State × String :=
  match step s op with
  | .error r => (s, refusal r)
  | .ok s' => (s', if State.current s' then "current" else "stale")

def init : Hold :=
  { state :=
      { modality := .tabular
        schema := 0
        deps := { source := 0, assumptions := 0, target := 0 }
        fit := none }
    table := false }

def go (s : Hold) (op : Op) : Hold × String :=
  match op with
  | .prepare =>
    let next := spec s.state op
    ({ state := next.1, table := true }, next.2)
  | .branch _ _ =>
    let next := spec s.state op
    let table := if next.2 == "schemaMismatch" then s.table else false
    ({ state := next.1, table := table }, next.2)
  | .retarget _ true =>
    if s.table then
      let next := spec s.state op
      ({ s with state := next.1 }, next.2)
    else
      (s, "retargetRefused")
  | _ =>
    let next := spec s.state op
    ({ s with state := next.1 }, next.2)

def json : Op → String
  | .prepare => obj [("op", str "prepare")]
  | .branch source schema =>
    obj [("op", str "branch"), ("source", toString source), ("schema", toString schema)]
  | .rebind source schema =>
    obj [("op", str "rebind"), ("source", toString source), ("schema", toString schema)]
  | .retarget target legal =>
    obj [("op", str "retarget"), ("target", toString target), ("legal", jsBool legal)]
  | .changeAssumption assumptions =>
    obj [("op", str "changeAssumption"), ("assumptions", toString assumptions)]
  | .reuse => obj [("op", str "reuse")]

def tagged (op : Op) : Op × String := (op, json op)

/-- Branch, retarget, rebind, and an assumption change, then reuse, for two steps. -/
def alphabet : List Op :=
  [ .branch 1 0
  , .branch 0 0
  , .branch 1 1
  , .rebind 1 0
  , .retarget 1 true
  , .retarget 1 false
  , .changeAssumption 1
  , .reuse ]

/-- A dependency change and the reuse that follows it. No step restores the prepared fit. -/
def reuseAlphabet : List Op :=
  [ .branch 1 0, .retarget 1 true, .changeAssumption 1, .reuse ]

end Prepared

namespace Artifact

open Antecedent.ArtifactAuthority

def refusal : Outcome → String
  | .bound => "bound"
  | .openAdmission => "openAdmission"
  | .mismatch => "mismatch"
  | .missing => "missing"
  | .notSealed => "notSealed"
  | .currentRefused => "currentRefused"
  | .stale => "stale"

def go (s : State) (op : Op) : State × String :=
  match step s op with
  | .error r => (s, refusal r)
  | .ok s' =>
    (s',
      match op with
      | .loadExpecting _ => "bound"
      | .loadOpen _ => "openAdmission"
      | _ => "ok")

def json : Op → String
  | .exportBytes bytes => obj [("op", str "exportBytes"), ("bytes", toString bytes)]
  | .sealArtifact => obj [("op", str "sealArtifact")]
  | .loadExpecting presented =>
    obj [("op", str "loadExpecting"), ("presented", toString presented)]
  | .loadOpen presented => obj [("op", str "loadOpen"), ("presented", toString presented)]
  | .replay => obj [("op", str "replay")]
  | .reuseCurrent => obj [("op", str "reuseCurrent")]
  | .withdraw => obj [("op", str "withdraw")]

def tagged (op : Op) : Op × String := (op, json op)

def alphabet : List Op :=
  [ .exportBytes 2
  , .loadExpecting 1
  , .loadExpecting 2
  , .loadOpen 1
  , .loadOpen 2
  , .replay
  , .reuseCurrent
  , .withdraw ]

end Artifact

namespace Identity

/-- A declaration: parent ids in a written order, and a label. Identity sorts the parents. -/
structure Decl where
  parents : List Nat
  label : Nat
deriving DecidableEq, Repr

def origin : Decl := { parents := [0, 1, 2], label := 0 }

def sorted (xs : List Nat) : List Nat :=
  (xs.toArray.qsort (fun a b => decide (a < b))).toList

def same (a b : Decl) : Bool :=
  a.label == b.label && sorted a.parents == sorted b.parents

def swapAt (xs : List Nat) (i : Nat) : List Nat :=
  match xs[i]?, xs[i + 1]? with
  | some a, some b => (xs.set i b).set (i + 1) a
  | _, _ => xs

def replaceAt (xs : List Nat) (i v : Nat) : List Nat :=
  if i < xs.length then xs.set i v else xs

inductive Op where
  | swap (i : Nat)
  | replace (i v : Nat)
  | relabel (label : Nat)
deriving DecidableEq, Repr

def step (s : Decl) : Op → Decl
  | .swap i => { s with parents := swapAt s.parents i }
  | .replace i v => { s with parents := replaceAt s.parents i v }
  | .relabel label => { s with label := label }

def go (s : Decl) (op : Op) : Decl × String :=
  let s' := step s op
  (s', if same s' origin then "same" else "changed")

def json : Op → String
  | .swap i => obj [("op", str "swap"), ("i", toString i)]
  | .replace i v =>
    obj [("op", str "replace"), ("i", toString i), ("value", toString v)]
  | .relabel label => obj [("op", str "relabel"), ("label", toString label)]

def tagged (op : Op) : Op × String := (op, json op)

/-- An adjacent reorder keeps the identity. Replacing a parent or the label changes it. -/
def alphabet : List Op :=
  [ .swap 0, .swap 1, .replace 0 3, .relabel 1 ]

end Identity

def main (args : List String) : IO UInt32 := do
  let path := args.headD "traces/operation_traces.json"
  IO.FS.withFile path .write fun h => do
    h.putStr "{\n"
    h.putStr ("\"format\":" ++ str "operation_traces" ++ ",\n")
    h.putStr ("\"description\":" ++ str "Every sequence of up to length operations from the alphabet after the prefix, shortest first. A record is [parent record or -1, alphabet index (a prefix step is -1 minus its prefix index), status]. Statuses are what the specification expects. Evidence sequences are replayed from ledger_machine_traces.json. Composition sequences are the generated pairs and reachable triples in contract/composition_acceptance.json." ++ ",\n")
    h.putStr "\"areas\":[\n"
    h.putStr (obj [("area", str "evidence"), ("trace", str "ledger_machine_traces.json")] ++ ",\n")
    h.putStr (obj [("area", str "prepared"), ("scope", str "prepared")] ++ ",\n")
    h.putStr (obj [("area", str "artifact"), ("scope", str "artifact")] ++ ",\n")
    h.putStr (obj [("area", str "identity"), ("scope", str "identity")] ++ ",\n")
    h.putStr (obj [("area", str "reuse"), ("scope", str "reuse")] ++ ",\n")
    h.putStr (obj [("area", str "composition"), ("trace", str "contract/composition_acceptance.json")] ++ "\n],\n")
    h.putStr "\"scopes\":[\n"
    writeScope h true "prepared" [Prepared.tagged .prepare] (Prepared.alphabet.map Prepared.tagged) 2
      Prepared.init Prepared.go
    writeScope h false "artifact"
      ([.exportBytes 1, .sealArtifact].map Artifact.tagged) (Artifact.alphabet.map Artifact.tagged) 2
      Antecedent.ArtifactAuthority.State.empty Artifact.go
    writeScope h false "identity" [] (Identity.alphabet.map Identity.tagged) 2 Identity.origin
      Identity.go
    writeScope h false "reuse" [Prepared.tagged .prepare] (Prepared.reuseAlphabet.map Prepared.tagged)
      2 Prepared.init Prepared.go
    h.putStr "\n]}\n"
  return 0
