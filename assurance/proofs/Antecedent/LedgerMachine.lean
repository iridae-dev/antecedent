import Antecedent.Revalidation

/-!
The evidence ledger as a transition system.

`step` takes a ledger state and one operation and returns either the next state or a
refusal. The operation names are the variants of
`antecedent_contract::evidence_ledger::LedgerOperation`; the refusal names are the last
segments of the production refusal details (`evidence_ledger.unknown_source` is
`unknownSource`); the status names are those of `SourceStatus` and `ResultStatus`; the loss
classes and the status step are the ones `Antecedent.Revalidation` already states for
`loss_class` and `status_step`.

## What the specification keeps

* Sources with a content identity, a kind, the parent list the declaration names
  (`Lineage::parents`) and a flag saying whether they carry a transport identity. The loss
  of a source joins the loss of every parent.
* The five combination forms (pooling, borrowing, transport, reuse, repeated use), the
  combination-time refusals that depend on the standing of sources and results, and the
  loss classes that classify a result when a source is retired.
* Retirement (update, replace, supersede, withdraw) and the walk that reclassifies results,
  in registration order, with a result that cites another result taking that result's class.
* The deferred reclassification that a recomputing combination leaves pending
  (`standings_stale`), and the effective class a reader sees while it is pending.
* The applied-operation log.

## What is checked, and what is not

* The parent list. Checked by `lost_parent_refuses_child` and
  `withdrawn_parent_refuses_child`: a child anywhere in the ledger is lost once any parent
  it names is lost on the older entries, whether or not a newer source sits in front of
  it, and a combination that names the child is refused. A permanent loss (withdrawal) is
  refused as `sourceWithdrawn`; any other loss (update, replace, supersede) is a loss too.
  A parent named twice is refused as `repeatedSource`, as a derived source and a
  prior-plus-likelihood with the same source twice are. The walk reads older entries
  because a parent was registered before the child.
* Identities. A source, a result and an operation are small natural numbers. Not checked
  here. Checked by `identity.relevant_change_breaks_digest` and
  `identity.lists_cannot_trade_elements`: a relevant change changes the digest and an
  irrelevant reorder does not. One number stands for one declaration because the trace
  enumeration gives each number one declaration.
* Canonical digests and every encoding, including the head hash chain, and `state_digest`.
  Not checked here, because the theorems quantify over identities and the digest rule is
  the identity-site check above.
* Shared storage (`Arc`) of observation rows. Not checked as its own rule, because the
  scientific object is whether two sources share observations.
* Observations, overlap, mass and pooling dependence. Not in this machine, because they
  decide one combination's admission and do not return a result to valid. Checked by
  `mass_accounting_counts_each_observation_once`, `independent_disjoint_sources_pool`,
  `unknown_overlap_is_never_promoted_to_independent`, `lineage_must_agree_with_declared_rows`
  and the re-entry tests in `crates/antecedent-contract/tests/evidence_ledger.rs`.
* Lineage beyond the parent list: a transform's identity, a subset's rows, a derived
  source that names no parents, and a prior-plus-likelihood whose prior is not a prior.
  Not in this machine. The row checks are the overlap tests above. The declaration
  rules are checked by `a_lineage_names_each_parent_once_and_a_prior_is_a_prior`. A
  repeated parent is also refused by this machine (`repeatedSource`).
* Kinds. The model keeps an observation set, a prior and a model-or-claim. `Experiment`
  is data, as an observation set is, and `ExternalClaim` may be superseded, as a fitted
  model may. Exact kind match is not that collapse: a claim does not supersede a model.
  Checked by `update_replace_and_supersede_have_distinct_rules`.
* Text. A label, a stage and a withdrawal reason are only "stated or not". Not a theorem
  of authority, because the words are not what the transition reads.
* Examination order. Listed sources are examined in increasing identity order (`sortIds`).
  Not a theorem. The replay's precondition is that the digests it builds sort as the
  numbers do.
* Decoder size limits. Not checked here, because the ledger does not apply them.

## Bounds

A seeded fault is caught by the shortest pattern that exhibits it, on an alphabet that
contains the operation the fault is in. Confirmation that a planted fault is caught is a
separate check from stating the bound.

* Dependency on this machine: length 2. The alphabet withdraws one parent of a
  prior-plus-likelihood and one parent of a source derived from three parents, including a
  parent that is not the first, and then uses the child. A newer source is already
  registered, so the child is not the newest entry. A change of a parent's standing
  followed by a use is that pattern.
* Authority on this machine: length 2, a withdrawal or a supersession followed by a use.
  The scopes over the seven operations stay at lengths 4, 5 and 3, which already include a
  combination that leaves reclassification pending.
* Identity: the identity-site pair, a relevant change beside an irrelevant reorder. Not a
  longer trace of this machine.
* Authority of a stored artifact that still replays after withdrawal: length 3, withdrawal,
  then a historical replay, then a current use that must be refused, on the artifact
  alphabet. Not this machine.

State lists are most recent first. A source's parents and a result's cited result were
registered before it, so they sit further down the list; the lineage walk and the
reclassification walk are structural recursions on that order.
-/

namespace Antecedent.LedgerMachine

open Antecedent.Revalidation

/-! ## Vocabulary -/

/-- `SourceKind`, with the kinds that behave alike collapsed. -/
inductive Kind where
  | observationSet
  | prior
  | fittedModel
  deriving DecidableEq, Repr

/-- `SourceKind::is_model_or_claim`: the kinds a supersession may replace. -/
def Kind.isModelOrClaim : Kind → Bool
  | .fittedModel => true
  | _ => false

/-- A source declaration: its number, kind, the parents `Lineage::parents` returns
(`Original` is the empty list) and whether it carries a transport identity. -/
structure Decl where
  id : Nat
  kind : Kind
  parents : List Nat
  transported : Bool
  deriving DecidableEq, Repr

/-- `SourceStatus`. A payload `op` is the position in the log of the operation that moved the
source; `successor` is the source that took its place. -/
inductive SourceStatus where
  | active
  | withdrawn (op : Nat)
  | superseded (successor op : Nat)
  | replaced (successor op : Nat)
  | updated (successor op : Nat)
  deriving DecidableEq, Repr

/-- The five combination forms of `SynthesisOperation`. -/
inductive Synthesis where
  | statisticalPooling (sources : List Nat)
  | bayesianBorrowing (priors likelihood : List Nat)
  | causalTransport (transported native : List Nat)
  | evidenceReuse (of : Nat)
  | repeatedObservationUse (sources : List Nat) (stageStated : Bool)
  deriving DecidableEq, Repr

/-- `CombinationRequest`: the number of the result it registers, the combination and the
result it recomputes. -/
structure CombinationRequest where
  result : Nat
  operation : Synthesis
  replaces : Option Nat
  deriving DecidableEq, Repr

/-- `LedgerOperation`: the seven operations, with the names of the production variants. -/
inductive LedgerOperation where
  | add (source : Decl)
  | update (target : Nat) (replacement : Decl)
  | replace (target : Nat) (replacement : Decl)
  | withdraw (target : Nat) (reasonStated : Bool)
  | supersede (target : Nat) (replacement : Decl)
  | revalidateDownstream
  | combine (request : CombinationRequest)
  deriving DecidableEq, Repr

/-- `ResultStatus`. -/
inductive ResultStatus where
  | valid
  | needsRecompute (cause : Nat)
  | withdrawn (cause : Nat)
  | replaced (successor op : Nat)
  deriving DecidableEq, Repr

/-- `ResultStatus::revalidation`. -/
def ResultStatus.revalidation : ResultStatus → Revalidation
  | .valid => .stillValid
  | .needsRecompute _ => .recompute
  | .withdrawn _ => .withdrawn
  | .replaced _ _ => .withdrawn

/-- A withdrawn or replaced result is terminal: reclassification skips it. -/
def ResultStatus.isTerminal : ResultStatus → Bool
  | .withdrawn _ => true
  | .replaced _ _ => true
  | _ => false

/-- The refusals, named after the production details `evidence_ledger.<name>`. -/
inductive Refusal where
  | unknownSource
  | sourceWithdrawn
  | sourceSuperseded
  | duplicateSource
  | invalidDeclaration
  | supersedeKindMismatch
  | kindMismatch
  | unknownResult
  | resultNotValid
  | duplicateResult
  | operationArity
  | repeatedSource
  | transportIdentityMissing
  | transportedAsNative
  | nativeAndTransported
  deriving DecidableEq, Repr

/-- The namespaced production detail of a refusal. -/
def Refusal.detail : Refusal → String
  | .unknownSource => "evidence_ledger.unknown_source"
  | .sourceWithdrawn => "evidence_ledger.source_withdrawn"
  | .sourceSuperseded => "evidence_ledger.source_superseded"
  | .duplicateSource => "evidence_ledger.duplicate_source"
  | .invalidDeclaration => "evidence_ledger.invalid_declaration"
  | .supersedeKindMismatch => "evidence_ledger.supersede_kind_mismatch"
  | .kindMismatch => "evidence_ledger.kind_mismatch"
  | .unknownResult => "evidence_ledger.unknown_result"
  | .resultNotValid => "evidence_ledger.result_not_valid"
  | .duplicateResult => "evidence_ledger.duplicate_result"
  | .operationArity => "evidence_ledger.operation_arity"
  | .repeatedSource => "evidence_ledger.repeated_source"
  | .transportIdentityMissing => "evidence_ledger.transport_identity_missing"
  | .transportedAsNative => "evidence_ledger.transported_as_native"
  | .nativeAndTransported => "evidence_ledger.native_and_transported"

/-! ## State -/

/-- One source of the ledger. `addedBy` is the position of the operation that added it. -/
structure SourceEntry where
  decl : Decl
  status : SourceStatus
  addedBy : Nat
  deriving DecidableEq, Repr

/-- One registered result: its number, combination, the result it recomputes, the position of
the operation that registered it, and its stored status. -/
structure ResultEntry where
  id : Nat
  operation : Synthesis
  replaces : Option Nat
  createdBy : Nat
  status : ResultStatus
  deriving DecidableEq, Repr

/-- The ledger. `sources` and `results` are most recent first; `log` holds the applied
operations, most recent first; `stale` is `standings_stale`. -/
structure State where
  sources : List SourceEntry
  results : List ResultEntry
  log : List LedgerOperation
  stale : Bool
  deriving DecidableEq, Repr

/-- `EvidenceLedger::new`. -/
def State.empty : State := { sources := [], results := [], log := [], stale := false }

/-- `EvidenceLedger::source`: the entry of a source number. -/
def lookup (ss : List SourceEntry) (i : Nat) : Option SourceEntry :=
  ss.find? (fun e => e.decl.id == i)

/-- `EvidenceLedger::result`. -/
def findResult (rs : List ResultEntry) (i : Nat) : Option ResultEntry :=
  rs.find? (fun e => e.id == i)

/-- Change the status of the entry with this number, leaving the rest as they are. -/
def setStatus (f : SourceStatus → SourceStatus) (t : Nat) : List SourceEntry → List SourceEntry
  | [] => []
  | e :: rest =>
    if e.decl.id = t then { e with status := f e.status } :: rest else e :: setStatus f t rest

/-- The same for results. -/
def setResultStatus (f : ResultStatus → ResultStatus) (t : Nat) :
    List ResultEntry → List ResultEntry
  | [] => []
  | e :: rest =>
    if e.id = t then { e with status := f e.status } :: rest else e :: setResultStatus f t rest

/-! ## Lineage and loss -/

/-- How a retired source is lost to a result (`Loss`). -/
inductive Loss where
  | permanent
  | replaceable
  deriving DecidableEq, Repr

/-- The worse of two losses: a permanent loss dominates, then a replaceable one. -/
def Loss.join : Option Loss → Option Loss → Option Loss
  | some .permanent, _ => some .permanent
  | _, some .permanent => some .permanent
  | some .replaceable, _ => some .replaceable
  | _, some .replaceable => some .replaceable
  | none, none => none

/-- What a source's own status loses. -/
def SourceStatus.loss : SourceStatus → Option Loss
  | .active => none
  | .withdrawn _ => some .permanent
  | _ => some .replaceable

/-- The loss of each named parent, joined. `lossAt` is the loss walk on the older entries. -/
def parentLoss (lossAt : Nat → Option Loss) : List Nat → Option Loss
  | [] => none
  | p :: ps => Loss.join (lossAt p) (parentLoss lossAt ps)

/-- `EvidenceLedger::loss_of`: the loss of a source and of everything it was derived from.
The walk goes to each parent among the older entries. -/
def lossOf : List SourceEntry → Nat → Option Loss
  | [], _ => none
  | e :: rest, i =>
    if e.decl.id = i then
      Loss.join e.status.loss (parentLoss (lossOf rest) e.decl.parents)
    else lossOf rest i

/-- The ancestors named by a parent list, from the walk `membersAt` on the older entries. -/
def parentMembers (membersAt : Nat → List Nat) : List Nat → List Nat
  | [] => []
  | p :: ps => membersAt p ++ parentMembers membersAt ps

/-- The source numbers of a lineage closure (`lineage_closure`): the source and its
ancestors. -/
def members : List SourceEntry → Nat → List Nat
  | [], _ => []
  | e :: rest, i =>
    if e.decl.id = i then
      i :: parentMembers (members rest) e.decl.parents
    else members rest i

/-- A source is usable by a new declaration or combination when it is in the ledger and
neither it nor anything it derives from is retired (`require_usable`). -/
def requireUsable (ss : List SourceEntry) (i : Nat) : Option Refusal :=
  match lookup ss i with
  | none => some .unknownSource
  | some _ =>
    match lossOf ss i with
    | none => none
    | some .permanent => some .sourceWithdrawn
    | some .replaceable => some .sourceSuperseded

/-! ## Classification of results -/

/-- The sources a combination names directly (`SynthesisOperation::direct_sources`). -/
def Synthesis.directSources : Synthesis → List Nat
  | .statisticalPooling s => s
  | .bayesianBorrowing p l => p ++ l
  | .causalTransport t n => t ++ n
  | .evidenceReuse _ => []
  | .repeatedObservationUse s _ => s

/-- How many of `ids` are permanently lost. -/
def permCount (ss : List SourceEntry) (ids : List Nat) : Nat :=
  ids.countP (fun i => lossOf ss i == some .permanent)

/-- How many of `ids` are lost in any way. -/
def anyCount (ss : List SourceEntry) (ids : List Nat) : Nat :=
  ids.countP (fun i => lossOf ss i != none)

/-- `EvidenceLedger::source_loss_class`. -/
def sourceLossClass (ss : List SourceEntry) : Synthesis → Revalidation
  | .statisticalPooling s => lossClass (anyCount ss s) (s.length - permCount ss s) 2
  | .bayesianBorrowing p l =>
    lossClass (anyCount ss l + anyCount ss p) (l.length - permCount ss l) 1
  | .causalTransport t n =>
    lossClass (anyCount ss t + anyCount ss n) (t.length - permCount ss t) 1
  | .evidenceReuse _ => .stillValid
  | .repeatedObservationUse s _ => lossClass (anyCount ss s) (s.length - permCount ss s) 1

/-- The class a reclassification gives a result: a reuse takes the class of the result it
cites (recompute when that one was replaced, withdrawn when it is not in the ledger), any
other result the class of its sources. `older` holds the results registered before it, with
their classes already updated. -/
def classOf (ss : List SourceEntry) (older : List ResultEntry) (op : Synthesis) : Revalidation :=
  match op with
  | .evidenceReuse p =>
    match findResult older p with
    | some pe =>
      match pe.status with
      | .replaced _ _ => .recompute
      | st => st.revalidation
    | none => .withdrawn
  | op => sourceLossClass ss op

/-- The status a result takes when its class is `cls` (`status_step`). -/
def reclassStatus (cause : Nat) (cls : Revalidation) (cur : ResultStatus) : ResultStatus :=
  match statusStep cls cur.revalidation with
  | .withdraw => .withdrawn cause
  | .needRecompute => .needsRecompute cause
  | .keep => cur

/-- `EvidenceLedger::reclassify`: every result, oldest first, so a reuse reads the updated
status of the result it cites. Withdrawn and replaced results are skipped. -/
def reclassify (ss : List SourceEntry) (cause : Nat) : List ResultEntry → List ResultEntry
  | [] => []
  | e :: rest =>
    let rest' := reclassify ss cause rest
    (if e.status.isTerminal then e
      else { e with status := reclassStatus cause (classOf ss rest' e.operation) e.status })
      :: rest'

/-- `EvidenceLedger::effective_class`: the class of the result `i` as a reader sees it. When
the standings are current it is the stored class; while a reclassification is pending it is
the class that reclassification would give, computed without changing the ledger. -/
def effClass (ss : List SourceEntry) (stale : Bool) : List ResultEntry → Nat → Option Revalidation
  | [], _ => none
  | e :: rest, i =>
    if e.id = i then
      let cur := e.status.revalidation
      if !stale || e.status.isTerminal then some cur
      else
        let cls : Revalidation :=
          match e.operation with
          | .evidenceReuse p =>
            match findResult rest p with
            | some pe =>
              match pe.status with
              | .replaced _ _ => .recompute
              | _ => (effClass ss stale rest p).getD .withdrawn
            | none => .withdrawn
          | op => sourceLossClass ss op
        some ((statusStep cls cur).apply cur)
    else effClass ss stale rest i

/-- `EvidenceLedger::effective_status`: the stored status, or the status the pending
reclassification would give, attributed to the head operation. -/
def effStatus (s : State) (i : Nat) : Option ResultStatus :=
  match findResult s.results i, effClass s.sources s.stale s.results i with
  | some e, some cls =>
    some (if cls = e.status.revalidation then e.status
      else if cls = .withdrawn then .withdrawn (s.log.length - 1)
      else .needsRecompute (s.log.length - 1))
  | _, _ => none

/-! ## Checks -/

/-- Sort source numbers into increasing order. -/
def insertSorted (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertSorted x ys

/-- `sort_unstable` of the ledger, on source numbers. -/
def sortIds : List Nat → List Nat
  | [] => []
  | x :: xs => insertSorted x (sortIds xs)

/-- Whether a number is listed twice. -/
def hasDup : List Nat → Bool
  | [] => false
  | x :: xs => xs.contains x || hasDup xs

/-- `check_listed`: no source twice, and every source usable; the first that is not, in
canonical order, names the refusal. -/
def checkListed (ss : List SourceEntry) (ids : List Nat) : Option Refusal :=
  if hasDup ids then some .repeatedSource else (sortIds ids).findSome? (requireUsable ss)

/-- Every named parent is usable, or the first that is not. -/
def parentsUsable : List SourceEntry → List Nat → Option Refusal
  | _, [] => none
  | ss, p :: ps => (requireUsable ss p).or (parentsUsable ss ps)

/-- The refusals of `canonical_source` for a declaration: a parent is not named twice, each
parent must be usable, and a transport identity is not carried by raw observations. -/
def checkDecl (ss : List SourceEntry) (d : Decl) : Option Refusal :=
  (if hasDup d.parents then some .repeatedSource else parentsUsable ss d.parents).or
    (if d.transported && d.kind == Kind.observationSet then some .invalidDeclaration else none)

/-- Whether any named parent is the retired source, or is derived from it. -/
def derivesFromTarget (ss : List SourceEntry) (target : Nat) (parents : List Nat) : Bool :=
  parents.any fun p => p == target || decide (target ∈ members ss p)

/-- The four ways a source is retired. -/
inductive Retire where
  | update
  | replace
  | supersede
  | withdraw
  deriving DecidableEq, Repr

/-- The status a retirement gives its target. -/
def Retire.newStatus (r : Retire) (successor op : Nat) : SourceStatus :=
  match r with
  | .update => .updated successor op
  | .replace => .replaced successor op
  | .supersede => .superseded successor op
  | .withdraw => .withdrawn op

/-- The refusals of a replacement declaration `d` that takes the place of `target`, whose kind
is `kind`: it is a well-formed declaration, it does not derive from `target`, it has the kind
`target` has (a supersession needs a model or claim), and it is a new source. -/
def checkReplacement (ss : List SourceEntry) (r : Retire) (target : Nat) (kind : Kind)
    (d : Decl) : Option Refusal :=
  (checkDecl ss d).or <|
  if derivesFromTarget ss target d.parents then
    some .invalidDeclaration
  else if r == .supersede && !kind.isModelOrClaim then some .supersedeKindMismatch
  else if d.kind != kind then
    (if r == .supersede then some .supersedeKindMismatch else some .kindMismatch)
  else if (lookup ss d.id).isSome then some .duplicateSource
  else none

/-- `plan_retire`: the refusals of retiring `target`, with `repl` the replacement declaration
(none for a withdrawal). -/
def checkRetire (ss : List SourceEntry) (r : Retire) (target : Nat) (repl : Option Decl)
    (reasonStated : Bool) : Option Refusal :=
  match lookup ss target with
  | none => some .unknownSource
  | some existing =>
    let rest : Option Refusal :=
      if r == .withdraw && !reasonStated then some .invalidDeclaration
      else
        match repl with
        | none => none
        | some d => checkReplacement ss r target existing.decl.kind d
    match r, existing.status with
    | .withdraw, .withdrawn _ => some .sourceWithdrawn
    | .withdraw, _ => rest
    | _, .active => rest
    | _, _ => some .sourceSuperseded

/-- `check_combination`. -/
def checkCombination (s : State) (req : CombinationRequest) : Option Refusal :=
  let replaced : Option Refusal :=
    match req.replaces with
    | none => none
    | some r =>
      match findResult s.results r with
      | none => some .unknownResult
      | some e => match e.status with
        | .replaced _ _ => some .unknownResult
        | _ => none
  let ss := s.sources
  let body : Option Refusal :=
    match req.operation with
    | .statisticalPooling srcs =>
      if srcs.length < 2 then some .operationArity else checkListed ss srcs
    | .bayesianBorrowing pri lik =>
      if lik.isEmpty then some .operationArity
      else (checkListed ss (pri ++ lik)).or
        (if pri.any (fun p => match lookup ss p with
              | some e => e.decl.kind != Kind.prior
              | none => false)
          then some .invalidDeclaration else none)
    | .causalTransport tr na =>
      if tr.isEmpty then some .operationArity
      else if tr.any (fun i => na.contains i) then some .nativeAndTransported
      else
        (checkListed ss (tr ++ na)).or <|
        (if tr.any (fun i => match lookup ss i with
              | some e => !e.decl.transported
              | none => false)
          then some .transportIdentityMissing
          else if na.any (fun i => match lookup ss i with
              | some e => e.decl.transported
              | none => false)
          then some .transportedAsNative else none)
    | .evidenceReuse of =>
      match findResult s.results of with
      | none => some .unknownResult
      | some e =>
        if e.status = .valid ∧ effClass s.sources s.stale s.results of = some Revalidation.stillValid
        then none else some .resultNotValid
    | .repeatedObservationUse srcs stageStated =>
      if srcs.isEmpty || !stageStated then some .operationArity else checkListed ss srcs
  replaced.or (body.or (if (findResult s.results req.result).isSome then some .duplicateResult
    else none))

/-! ## The step function -/

/-- Record an applied operation. -/
def State.record (s : State) (op : LedgerOperation) : State :=
  { s with log := op :: s.log }

/-- Apply a retirement that passed its checks. -/
def applyRetire (s : State) (op : LedgerOperation) (r : Retire) (target : Nat)
    (repl : Option Decl) : State :=
  let pos := s.log.length
  let successor := match repl with | some d => d.id | none => 0
  let ss1 := setStatus (fun _ => r.newStatus successor pos) target s.sources
  let ss2 := match repl with
    | some d => { decl := d, status := .active, addedBy := pos } :: ss1
    | none => ss1
  { sources := ss2, results := reclassify ss2 pos s.results, log := op :: s.log, stale := false }

/-- One transition: the next state, or the refusal that leaves the state as it is
(`EvidenceLedger::apply`). -/
def step (s : State) (op : LedgerOperation) : Except Refusal State :=
  match op with
  | .add d =>
    match checkDecl s.sources d with
    | some r => .error r
    | none =>
      if (lookup s.sources d.id).isSome then .error .duplicateSource
      else .ok { s.record op with
        sources := { decl := d, status := .active, addedBy := s.log.length } :: s.sources }
  | .update target d =>
    match checkRetire s.sources .update target (some d) true with
    | some r => .error r
    | none => .ok (applyRetire s op .update target (some d))
  | .replace target d =>
    match checkRetire s.sources .replace target (some d) true with
    | some r => .error r
    | none => .ok (applyRetire s op .replace target (some d))
  | .supersede target d =>
    match checkRetire s.sources .supersede target (some d) true with
    | some r => .error r
    | none => .ok (applyRetire s op .supersede target (some d))
  | .withdraw target reasonStated =>
    match checkRetire s.sources .withdraw target none reasonStated with
    | some r => .error r
    | none => .ok (applyRetire s op .withdraw target none)
  | .revalidateDownstream =>
    if s.stale then
      .ok { s.record op with
        results := reclassify s.sources s.log.length s.results, stale := false }
    else .ok (s.record op)
  | .combine req =>
    match checkCombination s req with
    | some r => .error r
    | none =>
      let pos := s.log.length
      let older := match req.replaces with
        | some r => setResultStatus (fun _ => .replaced req.result pos) r s.results
        | none => s.results
      .ok { s.record op with
        results := { id := req.result, operation := req.operation, replaces := req.replaces,
                     createdBy := pos, status := .valid } :: older
        stale := s.stale || req.replaces.isSome }

/-- Apply an operation to a ledger; a refused operation leaves the ledger as it is and
reports its refusal. -/
def apply (s : State) (op : LedgerOperation) : State × Option Refusal :=
  match step s op with
  | .ok s' => (s', none)
  | .error r => (s, some r)

/-- The ledger after a sequence of operations. -/
def exec (s : State) : List LedgerOperation → State
  | [] => s
  | op :: ops => exec (apply s op).1 ops


/-! ## Lookups -/

theorem lookup_cons (e : SourceEntry) (ss : List SourceEntry) (i : Nat) :
    lookup (e :: ss) i = if e.decl.id = i then some e else lookup ss i := by
  by_cases h : e.decl.id = i <;> simp [lookup, h]

theorem findResult_cons (e : ResultEntry) (rs : List ResultEntry) (i : Nat) :
    findResult (e :: rs) i = if e.id = i then some e else findResult rs i := by
  by_cases h : e.id = i <;> simp [findResult, h]

theorem lookup_id {ss : List SourceEntry} {i : Nat} {e : SourceEntry}
    (h : lookup ss i = some e) : e.decl.id = i := by
  have := List.find?_some h
  simpa using this

theorem findResult_id {rs : List ResultEntry} {i : Nat} {e : ResultEntry}
    (h : findResult rs i = some e) : e.id = i := by
  have := List.find?_some h
  simpa using this

theorem lookup_isSome_iff (ss : List SourceEntry) (i : Nat) :
    (lookup ss i).isSome = true ↔ ∃ e ∈ ss, e.decl.id = i := by
  unfold lookup
  rw [List.find?_isSome]
  simp

theorem lookup_setStatus (f : SourceStatus → SourceStatus) (t : Nat) (ss : List SourceEntry)
    (i : Nat) :
    lookup (setStatus f t ss) i =
      if i = t then (lookup ss i).map (fun e => { e with status := f e.status })
      else lookup ss i := by
  induction ss with
  | nil => by_cases h : i = t <;> simp [setStatus, lookup, h]
  | cons e rest ih =>
    by_cases h1 : e.decl.id = t
    · by_cases h2 : i = t
      · subst h2; simp [setStatus, lookup_cons, h1]
      · have h3 : ¬ t = i := fun h => h2 h.symm
        simp [setStatus, lookup_cons, h1, h2, h3]
    · by_cases h2 : i = t
      · subst h2
        simp [setStatus, lookup_cons, h1, ih]
      · simp [setStatus, lookup_cons, h1, h2, ih]

/-! ## Loss -/

theorem join_eq_none {a b : Option Loss} (h : Loss.join a b = none) : a = none ∧ b = none := by
  cases a with
  | none => cases b with
    | none => exact ⟨rfl, rfl⟩
    | some l => cases l <;> simp [Loss.join] at h
  | some l => cases l <;> cases b <;> simp [Loss.join] at h <;> (try (rename_i l2; cases l2 <;> simp at h))

theorem status_loss_none {st : SourceStatus} (h : st.loss = none) : st = .active := by
  cases st <;> simp [SourceStatus.loss] at h ⊢

theorem lossOf_none_active {ss : List SourceEntry} {i : Nat} {e : SourceEntry}
    (h : lossOf ss i = none) (hl : lookup ss i = some e) : e.status = .active := by
  induction ss with
  | nil => simp [lookup] at hl
  | cons x rest ih =>
    rw [lookup_cons] at hl
    unfold lossOf at h
    by_cases hx : x.decl.id = i
    · simp only [hx, ↓reduceIte] at hl h
      have := (join_eq_none h).1
      cases hl
      exact status_loss_none this
    · simp only [hx, ↓reduceIte] at hl h
      exact ih h hl


/-! ## Classification -/

/-- Nothing a combination names directly is lost. -/
def LossFree (ss : List SourceEntry) (op : Synthesis) : Prop :=
  ∀ i ∈ op.directSources, lossOf ss i = none

theorem anyCount_zero {ss : List SourceEntry} {ids : List Nat}
    (h : anyCount ss ids = 0) : ∀ i ∈ ids, lossOf ss i = none := by
  unfold anyCount at h
  rw [List.countP_eq_zero] at h
  intro i hi
  have := h i hi
  simpa using this

theorem anyCount_add_zero {ss : List SourceEntry} {a b : List Nat}
    (h : anyCount ss a + anyCount ss b = 0) :
    (∀ i ∈ a, lossOf ss i = none) ∧ (∀ i ∈ b, lossOf ss i = none) :=
  ⟨anyCount_zero (by omega), anyCount_zero (by omega)⟩

/-- A combination whose sources are not lost is classed still valid, and only then. -/
theorem sourceLossClass_stillValid {ss : List SourceEntry} {op : Synthesis}
    (h : sourceLossClass ss op = .stillValid) : LossFree ss op := by
  cases op with
  | statisticalPooling s =>
    exact anyCount_zero ((lossClass_stillValid _ _ _).1 h)
  | bayesianBorrowing p l =>
    have := anyCount_add_zero ((lossClass_stillValid _ _ _).1 h)
    intro i hi
    simp only [Synthesis.directSources, List.mem_append] at hi
    rcases hi with hi | hi
    · exact this.2 i hi
    · exact this.1 i hi
  | causalTransport t n =>
    have := anyCount_add_zero ((lossClass_stillValid _ _ _).1 h)
    intro i hi
    simp only [Synthesis.directSources, List.mem_append] at hi
    rcases hi with hi | hi
    · exact this.1 i hi
    · exact this.2 i hi
  | evidenceReuse _ => intro i hi; simp [Synthesis.directSources] at hi
  | repeatedObservationUse s _ =>
    exact anyCount_zero ((lossClass_stillValid _ _ _).1 h)

theorem revalidation_stillValid {st : ResultStatus} (h : st.revalidation = .stillValid) :
    st = .valid := by
  cases st <;> simp [ResultStatus.revalidation] at h ⊢

theorem reclassStatus_valid {c : Nat} {cls : Revalidation} {cur : ResultStatus}
    (h : reclassStatus c cls cur = .valid) : cur = .valid ∧ cls = .stillValid := by
  cases cur <;> cases cls <;>
    simp [reclassStatus, statusStep, ResultStatus.revalidation] at h ⊢

/-- What a class of still valid says about the older results and the sources. -/
theorem classOf_stillValid {ss : List SourceEntry} {older : List ResultEntry} {op : Synthesis}
    (h : classOf ss older op = .stillValid) :
    LossFree ss op ∧ ∀ p, op = .evidenceReuse p →
      ∃ pe ∈ older, pe.id = p ∧ pe.status = .valid := by
  cases op with
  | evidenceReuse q =>
    refine ⟨fun i hi => by simp [Synthesis.directSources] at hi, ?_⟩
    intro p hp
    cases hp
    simp only [classOf] at h
    cases hf : findResult older q with
    | none => simp [hf] at h
    | some pe =>
      simp only [hf] at h
      refine ⟨pe, List.mem_of_find?_eq_some hf, findResult_id hf, ?_⟩
      cases hs : pe.status <;> simp [hs, ResultStatus.revalidation] at h ⊢
  | statisticalPooling s =>
    exact ⟨sourceLossClass_stillValid h, fun p hp => by cases hp⟩
  | bayesianBorrowing p l =>
    exact ⟨sourceLossClass_stillValid h, fun p hp => by cases hp⟩
  | causalTransport t n =>
    exact ⟨sourceLossClass_stillValid h, fun p hp => by cases hp⟩
  | repeatedObservationUse s _ =>
    exact ⟨sourceLossClass_stillValid h, fun p hp => by cases hp⟩

/-- Reclassification keeps each result's identity and combination, and a result that is valid
afterwards was valid before. -/
theorem reclassify_mem {ss : List SourceEntry} {c : Nat} {rs : List ResultEntry}
    {e' : ResultEntry} (h : e' ∈ reclassify ss c rs) :
    ∃ e ∈ rs, e'.id = e.id ∧ e'.operation = e.operation ∧
      (e'.status = .valid → e.status = .valid) := by
  induction rs with
  | nil => simp [reclassify] at h
  | cons e rest ih =>
    simp only [reclassify, List.mem_cons] at h
    rcases h with h | h
    · refine ⟨e, List.mem_cons_self .., ?_⟩
      by_cases ht : e.status.isTerminal = true
      · simp [ht] at h; subst h; exact ⟨rfl, rfl, id⟩
      · simp [ht] at h; subst h
        exact ⟨rfl, rfl, fun hv => (reclassStatus_valid hv).1⟩
    · obtain ⟨x, hx, h1, h2, h3⟩ := ih h
      exact ⟨x, List.mem_cons_of_mem _ hx, h1, h2, h3⟩

/-- After a reclassification a valid result has none of its sources lost, and a valid reuse
cites a valid result. -/
theorem reclassify_settled (ss : List SourceEntry) (c : Nat) (rs : List ResultEntry) :
    ∀ e' ∈ reclassify ss c rs, e'.status = .valid →
      LossFree ss e'.operation ∧ ∀ p, e'.operation = .evidenceReuse p →
        ∃ pe ∈ reclassify ss c rs, pe.id = p ∧ pe.status = .valid := by
  induction rs with
  | nil => simp [reclassify]
  | cons e rest ih =>
    intro e' he' hv
    simp only [reclassify, List.mem_cons] at he'
    rcases he' with he' | he'
    · by_cases ht : e.status.isTerminal = true
      · simp only [ht, ↓reduceIte] at he'
        subst he'
        cases hs : e'.status <;> simp [hs, ResultStatus.isTerminal] at ht hv
      · simp only [ht] at he'
        subst he'
        simp only [Bool.not_eq_true] at ht
        have := reclassStatus_valid hv
        obtain ⟨hl, hr⟩ := classOf_stillValid this.2
        refine ⟨hl, fun p hp => ?_⟩
        obtain ⟨pe, hpe, h1, h2⟩ := hr p hp
        exact ⟨pe, by simp [reclassify, hpe], h1, h2⟩
    · obtain ⟨hl, hr⟩ := ih e' he' hv
      refine ⟨hl, fun p hp => ?_⟩
      obtain ⟨pe, hpe, h1, h2⟩ := hr p hp
      exact ⟨pe, by simp [reclassify, hpe], h1, h2⟩


/-! ## What an accepted operation establishes -/

theorem requireUsable_none {ss : List SourceEntry} {i : Nat}
    (h : requireUsable ss i = none) : (lookup ss i).isSome = true ∧ lossOf ss i = none := by
  unfold requireUsable at h
  cases hl : lookup ss i with
  | none => simp [hl] at h
  | some e =>
    simp only [hl] at h
    cases hs : lossOf ss i with
    | none => simp
    | some l => cases l <;> simp [hs] at h

theorem mem_insertSorted {x y : Nat} {l : List Nat} : y ∈ insertSorted x l ↔ y = x ∨ y ∈ l := by
  induction l with
  | nil => simp [insertSorted]
  | cons a rest ih =>
    unfold insertSorted
    split <;> simp [ih, or_left_comm]

theorem mem_sortIds {y : Nat} {l : List Nat} : y ∈ sortIds l ↔ y ∈ l := by
  induction l with
  | nil => simp [sortIds]
  | cons a rest ih => simp [sortIds, mem_insertSorted, ih]

theorem checkListed_none {ss : List SourceEntry} {ids : List Nat}
    (h : checkListed ss ids = none) :
    ∀ i ∈ ids, (lookup ss i).isSome = true ∧ lossOf ss i = none := by
  unfold checkListed at h
  split at h
  · simp at h
  · rw [List.findSome?_eq_none_iff] at h
    intro i hi
    exact requireUsable_none (h i (mem_sortIds.2 hi))

/-- What a combination that is accepted rests on. -/
theorem checkCombination_none {s : State} {req : CombinationRequest}
    (h : checkCombination s req = none) :
    (∀ i ∈ req.operation.directSources,
        (lookup s.sources i).isSome = true ∧ lossOf s.sources i = none) ∧
    findResult s.results req.result = none ∧
    (∀ p, req.operation = .evidenceReuse p →
      ∃ pe, findResult s.results p = some pe ∧ pe.status = .valid) := by
  simp only [checkCombination, Option.or_eq_none_iff] at h
  obtain ⟨_, hbody, hdup⟩ := h
  refine ⟨?_, ?_, ?_⟩
  · cases hop : req.operation with
    | statisticalPooling srcs =>
      simp only [hop] at hbody
      split at hbody
      · simp at hbody
      · exact checkListed_none hbody
    | bayesianBorrowing pri lik =>
      simp only [hop] at hbody
      split at hbody
      · simp at hbody
      · intro i hi
        exact checkListed_none (Option.or_eq_none_iff.1 hbody).1 i (by simpa [Synthesis.directSources] using hi)
    | causalTransport tr na =>
      simp only [hop] at hbody
      split at hbody
      · simp at hbody
      · split at hbody
        · simp at hbody
        · intro i hi
          exact checkListed_none (Option.or_eq_none_iff.1 hbody).1 i (by simpa [Synthesis.directSources] using hi)
    | evidenceReuse q => intro i hi; simp [Synthesis.directSources] at hi
    | repeatedObservationUse srcs st =>
      simp only [hop] at hbody
      split at hbody
      · simp at hbody
      · exact checkListed_none hbody
  · cases hr : findResult s.results req.result with
    | none => rfl
    | some e => simp [hr] at hdup
  · intro p hp
    simp only [hp] at hbody
    cases hf : findResult s.results p with
    | none => simp [hf] at hbody
    | some pe =>
      refine ⟨pe, rfl, ?_⟩
      simp only [hf] at hbody
      by_cases hv : pe.status = .valid ∧
          effClass s.sources s.stale s.results p = some Revalidation.stillValid
      · exact hv.1
      · rw [ite_eq_right hv] at hbody
        cases hbody

/-- An accepted reuse cites a result whose effective class, after any pending
reclassification, is still valid. -/
theorem checkCombination_reuse_current {s : State} {req : CombinationRequest}
    (h : checkCombination s req = none) :
    ∀ p, req.operation = .evidenceReuse p →
      effClass s.sources s.stale s.results p = some Revalidation.stillValid := by
  simp only [checkCombination, Option.or_eq_none_iff] at h
  obtain ⟨_, hbody, _⟩ := h
  intro p hp
  simp only [hp] at hbody
  cases hf : findResult s.results p with
  | none => simp [hf] at hbody
  | some pe =>
    simp only [hf] at hbody
    by_cases hv : pe.status = .valid ∧
        effClass s.sources s.stale s.results p = some Revalidation.stillValid
    · exact hv.2
    · rw [ite_eq_right hv] at hbody
      cases hbody


theorem checkReplacement_fresh {ss : List SourceEntry} {r : Retire} {target : Nat}
    {kind : Kind} {d : Decl} (h : checkReplacement ss r target kind d = none) :
    lookup ss d.id = none := by
  unfold checkReplacement at h
  rw [Option.or_eq_none_iff] at h
  obtain ⟨_, h2⟩ := h
  cases hl : lookup ss d.id with
  | none => rfl
  | some e =>
    exfalso
    simp only [hl, Option.isSome_some] at h2
    split at h2 <;> (try split at h2) <;> (try split at h2) <;> (try split at h2) <;>
      (try split at h2) <;> (try split at h2) <;> simp_all

/-- What an accepted retirement establishes: the target is in the ledger and active (or, for
a withdrawal, not yet withdrawn), and a replacement is a new source. -/
theorem checkRetire_none {ss : List SourceEntry} {r : Retire} {target : Nat}
    {repl : Option Decl} {rs : Bool} (h : checkRetire ss r target repl rs = none) :
    ∃ e, lookup ss target = some e ∧
      (e.status = .active ∨ (r = .withdraw ∧ ∀ k, e.status ≠ .withdrawn k)) ∧
      ∀ d, repl = some d → lookup ss d.id = none := by
  unfold checkRetire at h
  cases hl : lookup ss target with
  | none => simp [hl] at h
  | some e =>
    simp only [hl] at h
    refine ⟨e, rfl, ?_, ?_⟩
    · cases r <;> cases hs : e.status <;> simp_all
    · intro d hd
      subst hd
      have key : checkReplacement ss r target e.decl.kind d = none := by
        cases r <;> cases hs : e.status <;> simp_all <;> (by_cases hrs : rs = false <;> simp_all)
      exact checkReplacement_fresh key


/-! ## The invariant -/

/-- What every reachable ledger satisfies:
* every source a result names directly is in the ledger;
* a stored-valid result has none of the sources it names lost, and so each is active
  (see `valid_result_sources_active`);
* when no reclassification is pending, a stored-valid reuse cites a stored-valid result. -/
def Inv (s : State) : Prop :=
  (∀ e ∈ s.results, ∀ i ∈ e.operation.directSources, (lookup s.sources i).isSome = true) ∧
  (∀ e ∈ s.results, e.status = .valid → LossFree s.sources e.operation) ∧
  (s.stale = false → ∀ e ∈ s.results, e.status = .valid → ∀ p, e.operation = .evidenceReuse p →
    ∃ pe ∈ s.results, pe.id = p ∧ pe.status = .valid)

theorem inv_empty : Inv State.empty := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [State.empty]

theorem known_setStatus {f : SourceStatus → SourceStatus} {t : Nat} {ss : List SourceEntry}
    {i : Nat} (h : (lookup ss i).isSome = true) : (lookup (setStatus f t ss) i).isSome = true := by
  rw [lookup_setStatus]
  split
  · cases hl : lookup ss i <;> simp_all
  · exact h

theorem known_cons {d : SourceEntry} {ss : List SourceEntry} {i : Nat}
    (h : (lookup ss i).isSome = true) : (lookup (d :: ss) i).isSome = true := by
  rw [lookup_cons]
  split <;> simp [h]

theorem inv_after_reclassify (ss2 : List SourceEntry) (rs : List ResultEntry) (c : Nat)
    (l : List LedgerOperation)
    (hk : ∀ e ∈ rs, ∀ i ∈ e.operation.directSources, (lookup ss2 i).isSome = true) :
    Inv { sources := ss2, results := reclassify ss2 c rs, log := l, stale := false } := by
  refine ⟨?_, ?_, ?_⟩
  · intro e' he' i hi
    obtain ⟨e, he, _, h2, _⟩ := reclassify_mem he'
    exact hk e he i (h2 ▸ hi)
  · intro e' he' hv
    exact (reclassify_settled ss2 c rs e' he' hv).1
  · intro _ e' he' hv p hp
    exact (reclassify_settled ss2 c rs e' he' hv).2 p hp

theorem inv_record {s : State} (op : LedgerOperation) (h : Inv s) : Inv (s.record op) := h

theorem mem_setResultStatus {f : ResultStatus → ResultStatus} {t : Nat} {rs : List ResultEntry}
    {e' : ResultEntry} (hf : ∀ st, f st ≠ .valid) (h : e' ∈ setResultStatus f t rs) :
    ∃ e ∈ rs, e'.id = e.id ∧ e'.operation = e.operation ∧ (e'.status = .valid → e.status = .valid) := by
  induction rs with
  | nil => simp [setResultStatus] at h
  | cons x rest ih =>
    unfold setResultStatus at h
    split at h
    · rcases List.mem_cons.1 h with h | h
      · subst h
        exact ⟨x, List.mem_cons_self .., rfl, rfl, fun hv => absurd hv (hf _)⟩
      · exact ⟨e', List.mem_cons_of_mem _ h, rfl, rfl, id⟩
    · rcases List.mem_cons.1 h with h | h
      · subst h; exact ⟨e', List.mem_cons_self .., rfl, rfl, id⟩
      · obtain ⟨y, hy, h1, h2, h3⟩ := ih h
        exact ⟨y, List.mem_cons_of_mem _ hy, h1, h2, h3⟩

theorem step_inv {s s' : State} {op : LedgerOperation} (h : step s op = .ok s') (hi : Inv s) :
    Inv s' := by
  obtain ⟨i0, i1, i2⟩ := hi
  cases op with
  | add d =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hcheck
      split at h
      · simp at h
      · rename_i hfresh
        cases h
        have hnone : lookup s.sources d.id = none := by simpa using hfresh
        refine ⟨?_, ?_, ?_⟩
        · intro e he i hi
          exact known_cons (i0 e he i hi)
        · intro e he hv i hi
          have hk := i0 e he i hi
          have hne : d.id ≠ i := by
            intro heq; rw [heq] at hnone; simp [hnone] at hk
          simp only [lossOf, hne, ↓reduceIte]
          exact i1 e he hv i hi
        · exact i2
  | update target d =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      apply inv_after_reclassify
      intro e he i hi
      apply known_cons; apply known_setStatus; exact i0 e he i hi
  | replace target d =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      apply inv_after_reclassify
      intro e he i hi
      apply known_cons; apply known_setStatus; exact i0 e he i hi
  | supersede target d =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      apply inv_after_reclassify
      intro e he i hi
      apply known_cons; apply known_setStatus; exact i0 e he i hi
  | withdraw target rsn =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      apply inv_after_reclassify
      intro e he i hi
      apply known_setStatus; exact i0 e he i hi
  | revalidateDownstream =>
    simp only [step] at h
    split at h
    · cases h
      apply inv_after_reclassify
      exact i0
    · cases h; exact ⟨i0, i1, i2⟩
  | combine req =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hcheck
      cases h
      obtain ⟨hs, hfresh, hreuse⟩ := checkCombination_none hcheck
      have hold : ∀ e ∈ (match req.replaces with
          | some r => setResultStatus (fun _ => ResultStatus.replaced req.result s.log.length) r
              s.results
          | none => s.results),
          ∃ x ∈ s.results, e.operation = x.operation ∧ (e.status = .valid → x.status = .valid) := by
        intro e he
        cases hr : req.replaces with
        | none => simp only [hr] at he; exact ⟨e, he, rfl, id⟩
        | some r =>
          simp only [hr] at he
          obtain ⟨x, hx, _, h2, h3⟩ := mem_setResultStatus (fun st => by simp) he
          exact ⟨x, hx, h2, h3⟩
      refine ⟨?_, ?_, ?_⟩
      · intro e he i hi
        rcases List.mem_cons.1 he with he | he
        · subst he; exact (hs i hi).1
        · obtain ⟨x, hx, h2, _⟩ := hold e he
          exact i0 x hx i (h2 ▸ hi)
      · intro e he hv
        rcases List.mem_cons.1 he with he | he
        · subst he
          intro i hi; exact (hs i hi).2
        · obtain ⟨x, hx, h2, h3⟩ := hold e he
          intro i hi
          exact i1 x hx (h3 hv) i (h2 ▸ hi)
      · intro hst e he hv p hp
        simp only [Bool.or_eq_false_iff] at hst
        obtain ⟨hst, hrp⟩ := hst
        have hrn : req.replaces = none := by
          cases hr : req.replaces with
          | none => rfl
          | some r => simp [hr] at hrp
        simp only [hrn] at he ⊢
        rcases List.mem_cons.1 he with he | he
        · subst he
          obtain ⟨pe, hpe, hpv⟩ := hreuse p hp
          exact ⟨pe, List.mem_cons_of_mem _ (List.mem_of_find?_eq_some hpe), findResult_id hpe, hpv⟩
        · obtain ⟨pe, hpe, h1, h2⟩ := i2 hst e he hv p hp
          exact ⟨pe, List.mem_cons_of_mem _ hpe, h1, h2⟩


/-! ## Single steps -/

/-- No result that has left the valid status comes back, and no result is lost. -/
def ResultsMono (s s' : State) : Prop :=
  ∀ i e, findResult s.results i = some e →
    ∃ e', findResult s'.results i = some e' ∧ (e'.status = .valid → e.status = .valid)

/-- No source is lost, none that is retired becomes active, and a withdrawn source stays as
it was. -/
def SourcesMono (s s' : State) : Prop :=
  ∀ i e, lookup s.sources i = some e →
    ∃ e', lookup s'.sources i = some e' ∧ (e.status ≠ .active → e'.status ≠ .active) ∧
      (∀ k, e.status = .withdrawn k → e'.status = .withdrawn k)

theorem findResult_reclassify {ss : List SourceEntry} {c : Nat} {rs : List ResultEntry}
    {i : Nat} {e : ResultEntry} (h : findResult rs i = some e) :
    ∃ e', findResult (reclassify ss c rs) i = some e' ∧ (e'.status = .valid → e.status = .valid) := by
  induction rs with
  | nil => simp [findResult] at h
  | cons x rest ih =>
    rw [findResult_cons] at h
    simp only [reclassify]
    by_cases hx : x.id = i
    · simp only [hx, ↓reduceIte, Option.some.injEq] at h
      subst h
      by_cases ht : x.status.isTerminal = true
      · refine ⟨x, ?_, id⟩
        simp [ht, findResult_cons, hx]
      · refine ⟨{ x with status := reclassStatus c (classOf ss (reclassify ss c rest) x.operation) x.status }, ?_, fun hv => (reclassStatus_valid hv).1⟩
        simp [ht, findResult_cons, hx]
    · simp only [hx, ↓reduceIte] at h
      obtain ⟨e', h1, h2⟩ := ih h
      refine ⟨e', ?_, h2⟩
      by_cases ht : x.status.isTerminal = true <;> simp [ht, findResult_cons, hx, h1]

theorem findResult_setResultStatus {f : ResultStatus → ResultStatus} (hf : ∀ st, f st ≠ .valid)
    {t : Nat} {rs : List ResultEntry} {i : Nat} {e : ResultEntry}
    (h : findResult rs i = some e) :
    ∃ e', findResult (setResultStatus f t rs) i = some e' ∧ (e'.status = .valid → e.status = .valid) := by
  induction rs with
  | nil => simp [findResult] at h
  | cons x rest ih =>
    rw [findResult_cons] at h
    unfold setResultStatus
    by_cases ht : x.id = t
    · rw [ite_eq_left ht, findResult_cons]
      by_cases hx : x.id = i
      · simp only [hx, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨{ x with status := f x.status }, by simp [hx], fun hv => absurd hv (hf _)⟩
      · simp only [hx, ↓reduceIte] at h
        exact ⟨e, by simp [hx, h], id⟩
    · rw [ite_eq_right ht, findResult_cons]
      by_cases hx : x.id = i
      · simp only [hx, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨_, by simp [hx], id⟩
      · simp only [hx, ↓reduceIte] at h
        obtain ⟨e', h1, h2⟩ := ih h
        exact ⟨e', by simp [hx, h1], h2⟩

theorem resultsMono_refl (s : State) : ResultsMono s s :=
  fun _ e h => ⟨e, h, id⟩

theorem resultsMono_trans {a b c : State} (h1 : ResultsMono a b) (h2 : ResultsMono b c) :
    ResultsMono a c := by
  intro i e he
  obtain ⟨e1, h1, h1'⟩ := h1 i e he
  obtain ⟨e2, h2, h2'⟩ := h2 i e1 h1
  exact ⟨e2, h2, fun hv => h1' (h2' hv)⟩

theorem sourcesMono_refl (s : State) : SourcesMono s s :=
  fun _ e h => ⟨e, h, id, fun _ => id⟩

theorem sourcesMono_trans {a b c : State} (h1 : SourcesMono a b) (h2 : SourcesMono b c) :
    SourcesMono a c := by
  intro i e he
  obtain ⟨e1, h1, h1a, h1w⟩ := h1 i e he
  obtain ⟨e2, h2, h2a, h2w⟩ := h2 i e1 h1
  exact ⟨e2, h2, fun hv => h2a (h1a hv), fun k hk => h2w k (h1w k hk)⟩

theorem retire_lookup {ss : List SourceEntry} {r : Retire} {target : Nat} {succ pos : Nat}
    {e0 : SourceEntry} (hl0 : lookup ss target = some e0)
    (hgate : e0.status = .active ∨ (r = .withdraw ∧ ∀ k, e0.status ≠ .withdrawn k))
    {i : Nat} {e : SourceEntry} (he : lookup ss i = some e) :
    ∃ e', lookup (setStatus (fun _ => r.newStatus succ pos) target ss) i = some e' ∧
      (e.status ≠ .active → e'.status ≠ .active) ∧
      (∀ k, e.status = .withdrawn k → e'.status = .withdrawn k) := by
  rw [lookup_setStatus]
  by_cases hi : i = target
  · subst hi
    have hee : e = e0 := by rw [hl0] at he; exact (Option.some.inj he).symm
    subst hee
    refine ⟨{ e with status := r.newStatus succ pos }, by simp [hl0], ?_, ?_⟩
    · intro hne
      rcases hgate with hg | ⟨hr, _⟩
      · exact absurd hg hne
      · subst hr; simp [Retire.newStatus]
    · intro k hk
      rcases hgate with hg | ⟨_, hg⟩
      · rw [hg] at hk; cases hk
      · exact absurd hk (hg k)
  · exact ⟨e, by simp [hi, he], id, fun _ => id⟩

theorem applyRetire_mono {s : State} {op : LedgerOperation} {r : Retire} {target : Nat}
    {repl : Option Decl} {rs : Bool} (h : checkRetire s.sources r target repl rs = none) :
    ResultsMono s (applyRetire s op r target repl) ∧
      SourcesMono s (applyRetire s op r target repl) := by
  obtain ⟨e0, hl0, hgate, hfresh⟩ := checkRetire_none h
  constructor
  · intro i e he
    exact findResult_reclassify he
  · intro i e he
    unfold applyRetire
    cases repl with
    | none =>
      obtain ⟨e', h1, h2, h3⟩ := retire_lookup hl0 hgate he
      exact ⟨e', h1, h2, h3⟩
    | some d =>
      have hfr := hfresh d rfl
      have hne : d.id ≠ i := by
        intro heq; rw [heq] at hfr; simp [hfr] at he
      obtain ⟨e', h1, h2, h3⟩ := retire_lookup (succ := d.id) (pos := s.log.length) hl0 hgate he
      exact ⟨e', by rw [lookup_cons]; simp [hne, h1], h2, h3⟩

theorem step_log {s s' : State} {op : LedgerOperation} (h : step s op = .ok s') :
    s'.log = op :: s.log := by
  cases op <;> simp only [step] at h <;> (try split at h) <;> (try split at h) <;>
    first | (simp at h; done) | (cases h; rfl)

theorem step_mono {s s' : State} {op : LedgerOperation} (h : step s op = .ok s') :
    ResultsMono s s' ∧ SourcesMono s s' := by
  cases op with
  | add d =>
    simp only [step] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · rename_i hfresh
        cases h
        have hnone : lookup s.sources d.id = none := by simpa using hfresh
        refine ⟨fun i e he => ⟨e, he, id⟩, ?_⟩
        intro i e he
        have hne : d.id ≠ i := by
          intro heq; rw [heq] at hnone; simp [hnone] at he
        exact ⟨e, by simp [lookup_cons, hne, he], id, fun _ => id⟩
  | update target d =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hc; cases h; exact applyRetire_mono hc
  | replace target d =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hc; cases h; exact applyRetire_mono hc
  | supersede target d =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hc; cases h; exact applyRetire_mono hc
  | withdraw target rsn =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hc; cases h; exact applyRetire_mono hc
  | revalidateDownstream =>
    simp only [step] at h
    split at h
    · cases h
      exact ⟨fun i e he => findResult_reclassify he, fun i e he => ⟨e, he, id, fun _ => id⟩⟩
    · cases h
      exact ⟨fun i e he => ⟨e, he, id⟩, fun i e he => ⟨e, he, id, fun _ => id⟩⟩
  | combine req =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hcheck
      cases h
      obtain ⟨_, hfresh, _⟩ := checkCombination_none hcheck
      refine ⟨?_, fun i e he => ⟨e, he, id, fun _ => id⟩⟩
      intro i e he
      have hne : req.result ≠ i := by
        intro heq; rw [heq] at hfresh; simp [hfresh] at he
      have hold : ∃ e', findResult (match req.replaces with
          | some r => setResultStatus (fun _ => ResultStatus.replaced req.result s.log.length) r
              s.results
          | none => s.results) i = some e' ∧ (e'.status = .valid → e.status = .valid) := by
        cases hr : req.replaces with
        | none => exact ⟨e, he, id⟩
        | some r => exact findResult_setResultStatus (fun st => by simp) he
      obtain ⟨e', h1, h2⟩ := hold
      exact ⟨e', by rw [findResult_cons]; dsimp only; simp only [hne, ↓reduceIte]; exact h1, h2⟩


/-! ## Sequences of every length -/

/-- `Reaches s t`: `t` follows from `s` by operations the ledger accepted. -/
inductive Reaches : State → State → Prop where
  | refl (s : State) : Reaches s s
  | accepted {s s' t : State} (op : LedgerOperation) :
      _root_.Antecedent.LedgerMachine.step s op = .ok s' → Reaches s' t → Reaches s t

/-- The ledgers that accepted operations can produce from the empty ledger. -/
def Reachable (s : State) : Prop := Reaches State.empty s

/-- A sequence of operations, accepted or refused, takes a ledger to a ledger reachable from
it. -/
theorem exec_reaches (s : State) (ops : List LedgerOperation) : Reaches s (exec s ops) := by
  induction ops generalizing s with
  | nil => exact .refl s
  | cons op ops ih =>
    simp only [exec, apply]
    cases hs : step s op with
    | error r => exact ih s
    | ok s' => exact .accepted op hs (ih s')

/-- A property that every accepted step preserves holds along every sequence. -/
theorem Reaches.invariant {P : State → Prop} (hstep : ∀ {s s' op}, step s op = .ok s' → P s → P s')
    {s t : State} (h : Reaches s t) (hs : P s) : P t := by
  induction h with
  | refl => exact hs
  | accepted op hst _ ih => exact ih (hstep hst hs)

/-- A relation that is reflexive and transitive and holds of every accepted step holds
between the ends of every sequence. -/
theorem Reaches.relation {R : State → State → Prop} (hrefl : ∀ s, R s s)
    (htrans : ∀ {a b c}, R a b → R b c → R a c)
    (hstep : ∀ {s s' op}, step s op = .ok s' → R s s') {s t : State} (h : Reaches s t) :
    R s t := by
  induction h with
  | refl => exact hrefl _
  | accepted op hst _ ih => exact htrans (hstep hst) ih

theorem reachable_inv {s : State} (h : Reachable s) : Inv s :=
  Reaches.invariant (fun hs hi => step_inv hs hi) h inv_empty

/-- A refused operation leaves the ledger exactly as it was. -/
theorem refusal_leaves_state {s : State} {op : LedgerOperation} {r : Refusal}
    (h : step s op = .error r) : apply s op = (s, some r) := by
  simp [apply, h]

/-- An accepted operation changes the ledger and reports no refusal. -/
theorem accepted_reports_none {s s' : State} {op : LedgerOperation}
    (h : step s op = .ok s') : apply s op = (s', none) := by
  simp [apply, h]

/-- A result that is not valid never becomes valid again, along any sequence of operations,
and no result is dropped. -/
theorem result_never_valid_again {s t : State} (h : Reaches s t) {i : Nat} {e : ResultEntry}
    (he : findResult s.results i = some e) (hne : e.status ≠ .valid) :
    ∃ e', findResult t.results i = some e' ∧ e'.status ≠ .valid := by
  have hr : ResultsMono s t :=
    Reaches.relation resultsMono_refl (fun a b => resultsMono_trans a b)
      (fun hs => (step_mono hs).1) h
  obtain ⟨e', h1, h2⟩ := hr i e he
  exact ⟨e', h1, fun hv => hne (h2 hv)⟩

/-- A source that is retired or withdrawn never becomes active again, and a withdrawn source
stays withdrawn by the same operation. -/
theorem source_never_active_again {s t : State} (h : Reaches s t) {i : Nat} {e : SourceEntry}
    (he : lookup s.sources i = some e) :
    ∃ e', lookup t.sources i = some e' ∧ (e.status ≠ .active → e'.status ≠ .active) ∧
      (∀ k, e.status = .withdrawn k → e'.status = .withdrawn k) := by
  have hr : SourcesMono s t :=
    Reaches.relation sourcesMono_refl (fun a b => sourcesMono_trans a b)
      (fun hs => (step_mono hs).2) h
  exact hr i e he

/-- The log grows by exactly the accepted operation. -/
theorem accepted_extends_log {s s' : State} {op : LedgerOperation} (h : step s op = .ok s') :
    s'.log = op :: s.log := step_log h

/-- The log is append-only: after any sequence the earlier log is a suffix of the new one
(the log lists the most recent operation first). -/
theorem log_append_only {s t : State} (h : Reaches s t) : s.log <:+ t.log := by
  induction h with
  | refl => exact List.suffix_refl _
  | accepted op hst _ ih =>
    rw [step_log hst] at ih
    exact (List.suffix_cons _ _).trans ih

/-- A valid result of any reachable ledger rests only on sources that are active, and on
sources none of whose lineage is retired. -/
theorem valid_result_sources_active {s : State} (h : Reachable s) {e : ResultEntry}
    (he : e ∈ s.results) (hv : e.status = .valid) :
    ∀ i ∈ e.operation.directSources, ∃ src, lookup s.sources i = some src ∧
      src.status = .active ∧ lossOf s.sources i = none := by
  obtain ⟨i0, i1, _⟩ := reachable_inv h
  intro i hi
  have hk := i0 e he i hi
  have hl := i1 e he hv i hi
  cases hs : lookup s.sources i with
  | none => simp [hs] at hk
  | some src => exact ⟨src, rfl, lossOf_none_active hl hs, hl⟩

/-- When no reclassification is pending, a valid reuse cites a valid result. -/
theorem valid_reuse_cites_valid {s : State} (h : Reachable s) (hst : s.stale = false)
    {e : ResultEntry} (he : e ∈ s.results) (hv : e.status = .valid) {p : Nat}
    (hp : e.operation = .evidenceReuse p) :
    ∃ pe ∈ s.results, pe.id = p ∧ pe.status = .valid :=
  (reachable_inv h).2.2 hst e he hv p hp

/-- A combination is accepted only over sources that are in the ledger and none of whose
lineage is retired: combining a withdrawn, superseded, replaced or updated source, or a source
derived from one, is refused. -/
theorem combine_requires_usable_sources {s s' : State} {req : CombinationRequest}
    (h : step s (.combine req) = .ok s') :
    ∀ i ∈ req.operation.directSources,
      (lookup s.sources i).isSome = true ∧ lossOf s.sources i = none := by
  simp only [step] at h
  split at h
  · simp at h
  · rename_i hcheck
    exact (checkCombination_none hcheck).1

theorem combine_refuses_retired_source (s : State) (req : CombinationRequest) {i : Nat}
    (hi : i ∈ req.operation.directSources) (hl : lossOf s.sources i ≠ none) :
    ∃ r, step s (.combine req) = .error r := by
  cases hs : step s (.combine req) with
  | error r => exact ⟨r, rfl⟩
  | ok s' => exact absurd (combine_requires_usable_sources hs i hi).2 hl

/-- Revalidation leaves the sources and results as they are when no reclassification is
pending, and otherwise leaves none pending. -/
theorem revalidate_current {s s' : State} (h : step s .revalidateDownstream = .ok s')
    (hst : s.stale = false) : s'.sources = s.sources ∧ s'.results = s.results := by
  simp only [step, hst] at h
  cases h; exact ⟨rfl, rfl⟩

theorem revalidate_clears_pending {s s' : State} (h : step s .revalidateDownstream = .ok s') :
    s'.stale = false := by
  simp only [step] at h
  split at h
  · cases h; rfl
  · rename_i hst; cases h; simpa [State.record] using hst

theorem apply_stillValid {cls cur : Revalidation}
    (h : (statusStep cls cur).apply cur = .stillValid) : cur = .stillValid := by
  cases cls <;> cases cur <;> simp_all [statusStep, StatusStep.apply]

/-- The effective class of a result is never better than its stored status. -/
theorem effClass_stillValid {ss : List SourceEntry} {stale : Bool} {rs : List ResultEntry}
    {i : Nat} (h : effClass ss stale rs i = some .stillValid) :
    ∃ e, findResult rs i = some e ∧ e.status = .valid := by
  induction rs with
  | nil => simp [effClass] at h
  | cons x rest ih =>
    unfold effClass at h
    by_cases hx : x.id = i
    · simp only [hx, ↓reduceIte] at h
      refine ⟨x, by simp [findResult_cons, hx], ?_⟩
      split at h
      · exact revalidation_stillValid (Option.some.inj h)
      · exact revalidation_stillValid (apply_stillValid (Option.some.inj h))
    · simp only [hx, ↓reduceIte] at h
      obtain ⟨e, h1, h2⟩ := ih h
      exact ⟨e, by simp [findResult_cons, hx, h1], h2⟩

/-- A result that a reader sees as valid rests only on active sources. -/
theorem usable_result_sources_active {s : State} (h : Reachable s) {i : Nat}
    (hu : effClass s.sources s.stale s.results i = some .stillValid) :
    ∃ e, findResult s.results i = some e ∧ e.status = .valid ∧
      ∀ j ∈ e.operation.directSources, ∃ src, lookup s.sources j = some src ∧
        src.status = .active ∧ lossOf s.sources j = none := by
  obtain ⟨e, he, hv⟩ := effClass_stillValid hu
  exact ⟨e, he, hv, valid_result_sources_active h (List.mem_of_find?_eq_some he) hv⟩


/-! ## The support of a result, and the headline property -/

/-- The results a result rests on through reuse: the result itself and, when it reuses an
older result, that result's support. The walk is the one `effClass` performs: it takes the
first entry with the number among the older ones. -/
def support : List ResultEntry → Nat → List Nat
  | [], _ => []
  | e :: rest, i =>
    if e.id = i then
      i :: (match e.operation with
        | .evidenceReuse p => support rest p
        | _ => [])
    else support rest i

theorem self_mem_support {rs : List ResultEntry} {i : Nat} {e : ResultEntry}
    (h : findResult rs i = some e) : i ∈ support rs i := by
  induction rs with
  | nil => simp [findResult] at h
  | cons x rest ih =>
    rw [findResult_cons] at h
    unfold support
    by_cases hx : x.id = i
    · simp [hx]
    · simp only [hx, ↓reduceIte] at h ⊢
      exact ih h

/-- With the standings current, the effective class is the stored one. -/
theorem effClass_current (ss : List SourceEntry) (rs : List ResultEntry) (i : Nat) :
    effClass ss false rs i = (findResult rs i).map (fun e => e.status.revalidation) := by
  induction rs with
  | nil => simp [effClass, findResult]
  | cons x rest ih =>
    unfold effClass
    rw [findResult_cons]
    by_cases hx : x.id = i
    · simp [hx]
    · simp [hx, ih]

/-- No results shadow one another: the ledger refuses a result number it already holds. -/
def NoShadow (rs : List ResultEntry) : Prop := (rs.map ResultEntry.id).Nodup

/-- When no reclassification is pending, a stored-valid reuse cites a stored-valid result
among the results registered before it. -/
def ReuseSound : List ResultEntry → Prop
  | [] => True
  | e :: rest =>
    (e.status = .valid → ∀ p, e.operation = .evidenceReuse p →
      ∃ pe, findResult rest p = some pe ∧ pe.status = .valid) ∧ ReuseSound rest

theorem classOf_reuse_valid {ss : List SourceEntry} {older : List ResultEntry} {q : Nat}
    (h : classOf ss older (.evidenceReuse q) = .stillValid) :
    ∃ pe, findResult older q = some pe ∧ pe.status = .valid := by
  simp only [classOf] at h
  cases hf : findResult older q with
  | none => simp [hf] at h
  | some pe =>
    simp only [hf] at h
    refine ⟨pe, rfl, ?_⟩
    cases hs : pe.status <;> simp [hs, ResultStatus.revalidation] at h ⊢

theorem reclassify_reuseSound (ss : List SourceEntry) (c : Nat) (rs : List ResultEntry) :
    ReuseSound (reclassify ss c rs) := by
  induction rs with
  | nil => simp [reclassify, ReuseSound]
  | cons e rest ih =>
    simp only [reclassify]
    by_cases ht : e.status.isTerminal = true
    · simp only [ht, ↓reduceIte]
      refine ⟨fun hv => ?_, ih⟩
      cases hs : e.status <;> simp [hs, ResultStatus.isTerminal] at ht hv
    · simp only [ht]
      refine ⟨fun hv p hp => ?_, ih⟩
      have hc := (reclassStatus_valid hv).2
      have hp' : e.operation = .evidenceReuse p := hp
      rw [hp'] at hc
      exact classOf_reuse_valid hc

theorem reclassify_noShadow (ss : List SourceEntry) (c : Nat) (rs : List ResultEntry) :
    (reclassify ss c rs).map ResultEntry.id = rs.map ResultEntry.id := by
  induction rs with
  | nil => simp [reclassify]
  | cons e rest ih =>
    simp only [reclassify]
    by_cases ht : e.status.isTerminal = true <;> simp [ht, ih]

theorem setResultStatus_ids (f : ResultStatus → ResultStatus) (t : Nat) (rs : List ResultEntry) :
    (setResultStatus f t rs).map ResultEntry.id = rs.map ResultEntry.id := by
  induction rs with
  | nil => simp [setResultStatus]
  | cons e rest ih =>
    unfold setResultStatus
    by_cases h : e.id = t <;> simp [h, ih]

/-- What every reachable ledger additionally satisfies. -/
def Shape (s : State) : Prop :=
  (s.stale = false → ReuseSound s.results) ∧ NoShadow s.results

theorem shape_empty : Shape State.empty := by
  simp [Shape, NoShadow, ReuseSound, State.empty]

theorem step_shape {s s' : State} {op : LedgerOperation} (h : step s op = .ok s')
    (hi : Shape s) : Shape s' := by
  obtain ⟨i0, i1⟩ := hi
  cases op with
  | add d =>
    simp only [step] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · cases h
        exact ⟨i0, i1⟩
  | update target d =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      exact ⟨fun _ => reclassify_reuseSound _ _ _, by
        simp only [NoShadow, applyRetire, reclassify_noShadow]; exact i1⟩
  | replace target d =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      exact ⟨fun _ => reclassify_reuseSound _ _ _, by
        simp only [NoShadow, applyRetire, reclassify_noShadow]; exact i1⟩
  | supersede target d =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      exact ⟨fun _ => reclassify_reuseSound _ _ _, by
        simp only [NoShadow, applyRetire, reclassify_noShadow]; exact i1⟩
  | withdraw target rsn =>
    simp only [step] at h
    split at h
    · simp at h
    · cases h
      exact ⟨fun _ => reclassify_reuseSound _ _ _, by
        simp only [NoShadow, applyRetire, reclassify_noShadow]; exact i1⟩
  | revalidateDownstream =>
    simp only [step] at h
    split at h
    · cases h
      exact ⟨fun _ => reclassify_reuseSound _ _ _, by
        simp only [NoShadow, reclassify_noShadow]; exact i1⟩
    · cases h; exact ⟨i0, i1⟩
  | combine req =>
    simp only [step] at h
    split at h
    · simp at h
    · rename_i hcheck
      cases h
      obtain ⟨_, hfresh, hreuse⟩ := checkCombination_none hcheck
      have hids : (match req.replaces with
          | some r => setResultStatus (fun _ => ResultStatus.replaced req.result s.log.length) r
              s.results
          | none => s.results).map ResultEntry.id = s.results.map ResultEntry.id := by
        cases req.replaces with
        | none => rfl
        | some r => exact setResultStatus_ids _ _ _
      have hnot : req.result ∉ s.results.map ResultEntry.id := by
        intro hm
        obtain ⟨x, hx, hxid⟩ := List.mem_map.1 hm
        have := List.find?_eq_none.1 hfresh x hx
        simp [hxid] at this
      refine ⟨?_, ?_⟩
      · intro hst
        simp only [Bool.or_eq_false_iff] at hst
        obtain ⟨hst, hrp⟩ := hst
        have hrn : req.replaces = none := by
          cases hr : req.replaces with
          | none => rfl
          | some r => simp [hr] at hrp
        simp only [hrn]
        refine ⟨fun _ p hp => ?_, i0 hst⟩
        simp only at hp
        obtain ⟨pe, hpe, hpv⟩ := hreuse p hp
        exact ⟨pe, hpe, hpv⟩
      · simp only [NoShadow, List.map_cons, List.nodup_cons, hids]
        exact ⟨hnot, i1⟩

theorem reachable_shape {s : State} (h : Reachable s) : Shape s :=
  Reaches.invariant (fun hs hi => step_shape hs hi) h shape_empty

theorem findResult_of_mem {rs : List ResultEntry} (hn : NoShadow rs) {e : ResultEntry}
    (he : e ∈ rs) : findResult rs e.id = some e := by
  induction rs with
  | nil => simp at he
  | cons x rest ih =>
    simp only [NoShadow, List.map_cons, List.nodup_cons] at hn
    rw [findResult_cons]
    rcases List.mem_cons.1 he with rfl | he
    · simp
    · have hne : x.id ≠ e.id := fun heq => hn.1 (List.mem_map.2 ⟨e, he, heq.symm⟩)
      simp only [hne, ↓reduceIte]
      exact ih hn.2 he

/-- With no reclassification pending, everything a stored-valid result reaches through reuse
is stored valid. -/
theorem support_valid_current : ∀ (rs : List ResultEntry), ReuseSound rs →
    ∀ i e, findResult rs i = some e → e.status = .valid →
      ∀ j ∈ support rs i, ∃ e' ∈ rs, e'.id = j ∧ e'.status = .valid := by
  intro rs
  induction rs with
  | nil => intro _ i e h; simp [findResult] at h
  | cons x rest ih =>
    intro hs i e hf hv j hj
    rw [findResult_cons] at hf
    unfold support at hj
    by_cases hx : x.id = i
    · simp only [hx, ↓reduceIte, Option.some.injEq] at hf hj
      subst hf
      rcases List.mem_cons.1 hj with rfl | hj
      · exact ⟨x, List.mem_cons_self .., hx, hv⟩
      · cases hop : x.operation with
        | evidenceReuse p =>
          simp only [hop] at hj
          obtain ⟨pe, hpe, hpv⟩ := hs.1 hv p hop
          obtain ⟨e', h1, h2, h3⟩ := ih hs.2 p pe hpe hpv j hj
          exact ⟨e', List.mem_cons_of_mem _ h1, h2, h3⟩
        | statisticalPooling _ => simp [hop] at hj
        | bayesianBorrowing _ _ => simp [hop] at hj
        | causalTransport _ _ => simp [hop] at hj
        | repeatedObservationUse _ _ => simp [hop] at hj
    · simp only [hx, ↓reduceIte] at hf hj
      obtain ⟨e', h1, h2, h3⟩ := ih hs.2 i e hf hv j hj
      exact ⟨e', List.mem_cons_of_mem _ h1, h2, h3⟩

theorem statusStep_apply_stillValid {cls cur : Revalidation}
    (h : (statusStep cls cur).apply cur = .stillValid) : cls = .stillValid ∧ cur = .stillValid := by
  cases cls <;> cases cur <;> simp_all [statusStep, StatusStep.apply]

/-- While a reclassification is pending, everything a result reaches through reuse is stored
valid when a reader sees the result as valid. -/
theorem support_valid_pending (ss : List SourceEntry) : ∀ (rs : List ResultEntry) (i : Nat),
    effClass ss true rs i = some .stillValid →
      ∀ j ∈ support rs i, ∃ e' ∈ rs, e'.id = j ∧ e'.status = .valid := by
  intro rs
  induction rs with
  | nil => intro i h; simp [effClass] at h
  | cons x rest ih =>
    intro i h j hj
    unfold effClass at h
    unfold support at hj
    by_cases hx : x.id = i
    · simp only [hx, ↓reduceIte, Bool.not_true, Bool.false_or] at h hj
      split at h
      · rename_i ht
        have hv := revalidation_stillValid (Option.some.inj h)
        simp [hv, ResultStatus.isTerminal] at ht
      · rename_i ht
        have h' := Option.some.inj h
        obtain ⟨hcls, hcur⟩ := statusStep_apply_stillValid h'
        have hv := revalidation_stillValid hcur
        rcases List.mem_cons.1 hj with rfl | hj
        · exact ⟨x, List.mem_cons_self .., hx, hv⟩
        · cases hop : x.operation with
          | evidenceReuse p =>
            simp only [hop] at hj
            have hcls' := hcls
            simp only [hop] at hcls'
            cases hf : findResult rest p with
            | none => simp [hf] at hcls'
            | some pe =>
              simp only [hf] at hcls'
              cases hps : pe.status with
              | replaced a b => simp [hps] at hcls'
              | valid =>
                simp only [hps] at hcls'
                have hq : effClass ss true rest p = some .stillValid := by
                  cases hq : effClass ss true rest p with
                  | none => simp [hq] at hcls'
                  | some c => simpa [hq] using hcls'
                obtain ⟨e', h1, h2, h3⟩ := ih p hq j hj
                exact ⟨e', List.mem_cons_of_mem _ h1, h2, h3⟩
              | needsRecompute a =>
                simp only [hps] at hcls'
                have hq : effClass ss true rest p = some .stillValid := by
                  cases hq : effClass ss true rest p with
                  | none => simp [hq] at hcls'
                  | some c => simpa [hq] using hcls'
                obtain ⟨e', h1, h2, h3⟩ := ih p hq j hj
                exact ⟨e', List.mem_cons_of_mem _ h1, h2, h3⟩
              | withdrawn a =>
                simp only [hps] at hcls'
                have hq : effClass ss true rest p = some .stillValid := by
                  cases hq : effClass ss true rest p with
                  | none => simp [hq] at hcls'
                  | some c => simpa [hq] using hcls'
                obtain ⟨e', h1, h2, h3⟩ := ih p hq j hj
                exact ⟨e', List.mem_cons_of_mem _ h1, h2, h3⟩
          | statisticalPooling _ => simp [hop] at hj
          | bayesianBorrowing _ _ => simp [hop] at hj
          | causalTransport _ _ => simp [hop] at hj
          | repeatedObservationUse _ _ => simp [hop] at hj
    · simp only [hx, ↓reduceIte] at h hj
      obtain ⟨e', h1, h2, h3⟩ := ih i h j hj
      exact ⟨e', List.mem_cons_of_mem _ h1, h2, h3⟩

/-- **A result that a reader sees as still valid rests only on sound evidence.** In every
reachable ledger, including while a reclassification is pending: if the effective class of
result `i` is still valid, then every result in its support (itself, and transitively every
result it reaches through reuse) is stored valid, and each of them rests only on sources that
are active and whose lineage has no retired ancestor. -/
theorem still_valid_support_rests_on_active_sources {s : State} (h : Reachable s) {i : Nat}
    (hu : effClass s.sources s.stale s.results i = some .stillValid) :
    i ∈ support s.results i ∧
    ∀ j ∈ support s.results i, ∃ e, findResult s.results j = some e ∧ e.status = .valid ∧
      ∀ k ∈ e.operation.directSources, ∃ src, lookup s.sources k = some src ∧
        src.status = .active ∧ lossOf s.sources k = none := by
  obtain ⟨hsound, hshadow⟩ := reachable_shape h
  obtain ⟨e0, he0, _⟩ := effClass_stillValid hu
  refine ⟨self_mem_support he0, fun j hj => ?_⟩
  have hmem : ∃ e' ∈ s.results, e'.id = j ∧ e'.status = .valid := by
    cases hst : s.stale with
    | true =>
      rw [hst] at hu
      exact support_valid_pending s.sources s.results i hu j hj
    | false =>
      rw [hst, effClass_current] at hu
      cases hf : findResult s.results i with
      | none => simp [hf] at hu
      | some e =>
        simp only [hf, Option.map_some, Option.some.injEq] at hu
        exact support_valid_current s.results (hsound hst) i e hf
          (revalidation_stillValid hu) j hj
  obtain ⟨e', he', hid, hv⟩ := hmem
  subst hid
  exact ⟨e', findResult_of_mem hshadow he', hv, valid_result_sources_active h he' hv⟩

/-! ## Reuse of a result that is not current -/

/-- `check_reuse` reads the class of the cited result after any pending reclassification,
as `require_valid` does. A reuse of a result whose effective class is not still valid is
refused, whether the class is the stored one or the one a pending reclassification would
give. -/
theorem reuse_of_not_current_refused {s : State} {req : CombinationRequest} {of : Nat}
    (hop : req.operation = .evidenceReuse of)
    (hnot : effClass s.sources s.stale s.results of ≠ some .stillValid) :
    ∃ r, step s (.combine req) = .error r := by
  cases hs : step s (.combine req) with
  | error r => exact ⟨r, rfl⟩
  | ok s' =>
    exfalso
    simp only [step] at hs
    split at hs
    · simp at hs
    · rename_i hcheck
      exact hnot (checkCombination_reuse_current hcheck of hop)

/-- A result whose stored status is not valid cannot be reused. -/
theorem reuse_of_not_valid_refused {s : State} {req : CombinationRequest} {of : Nat}
    {pe : ResultEntry} (hop : req.operation = .evidenceReuse of)
    (hpe : findResult s.results of = some pe) (hnv : pe.status ≠ .valid) :
    ∃ r, step s (.combine req) = .error r := by
  refine reuse_of_not_current_refused hop ?_
  intro hcl
  obtain ⟨e, he, hv⟩ := effClass_stillValid hcl
  rw [hpe] at he
  exact hnv (by rw [Option.some.inj he]; exact hv)

/-- The ledger in which result 2 reuses result 1, and result 1 is then replaced by result 3, so
a reclassification is pending: result 2 is stored valid and a reader sees it as needing
recomputation. -/
def pendingExample : State :=
  exec State.empty
    [ .add { id := 1, kind := .observationSet, parents := [], transported := false },
      .add { id := 2, kind := .observationSet, parents := [], transported := false },
      .combine { result := 1, operation := .statisticalPooling [1, 2], replaces := none },
      .combine { result := 2, operation := .evidenceReuse 1, replaces := none },
      .combine { result := 3, operation := .statisticalPooling [1, 2], replaces := some 1 } ]

theorem parentLoss_permanent {lossAt : Nat → Option Loss} {p : Nat} {ps : List Nat}
    (hp : p ∈ ps) (hw : lossAt p = some .permanent) : parentLoss lossAt ps = some .permanent := by
  induction ps with
  | nil => cases hp
  | cons q qs ih =>
    rw [parentLoss]
    cases List.mem_cons.mp hp with
    | inl h =>
      subst h
      simp [hw, Loss.join]
    | inr h =>
      rw [ih h]
      cases lossAt q with
      | none => rfl
      | some l => cases l <;> rfl

theorem join_permanent (a : Option Loss) : Loss.join a (some .permanent) = some .permanent := by
  cases a with
  | none => rfl
  | some l => cases l <;> rfl

theorem join_right_ne {a : Option Loss} {b : Loss} : Loss.join a (some b) ≠ none := by
  cases a with
  | none => cases b <;> simp [Loss.join]
  | some l => cases l <;> cases b <;> simp [Loss.join]

theorem join_left_ne {a : Loss} {b : Option Loss} : Loss.join (some a) b ≠ none := by
  cases a <;> cases b with
  | none => simp [Loss.join]
  | some l => cases l <;> simp [Loss.join]

theorem join_ne_of_right {a b : Option Loss} (hb : b ≠ none) : Loss.join a b ≠ none := by
  cases b with
  | none => exact False.elim (hb rfl)
  | some l => exact join_right_ne

theorem parentLoss_ne_none {lossAt : Nat → Option Loss} {p : Nat} {ps : List Nat}
    (hp : p ∈ ps) (hw : lossAt p ≠ none) : parentLoss lossAt ps ≠ none := by
  induction ps with
  | nil => cases hp
  | cons q qs ih =>
    rw [parentLoss]
    cases List.mem_cons.mp hp with
    | inl h =>
      subst h
      cases hv : lossAt p with
      | none => exact False.elim (hw hv)
      | some _ => exact join_left_ne
    | inr h =>
      exact join_ne_of_right (ih h)

theorem lossOf_ne {e : SourceEntry} {rest : List SourceEntry} {i : Nat}
    (h : e.decl.id ≠ i) : lossOf (e :: rest) i = lossOf rest i := by
  simp [lossOf, h]

theorem lossOf_eq (e : SourceEntry) (rest : List SourceEntry) :
    lossOf (e :: rest) e.decl.id =
      Loss.join e.status.loss (parentLoss (lossOf rest) e.decl.parents) := by
  simp [lossOf]

theorem lossOf_after {front rest : List SourceEntry} {i : Nat}
    (h : ∀ e ∈ front, e.decl.id ≠ i) : lossOf (front ++ rest) i = lossOf rest i := by
  induction front with
  | nil => simp
  | cons e es ih =>
    rw [List.cons_append, lossOf_ne (h e (by simp))]
    exact ih fun e' he' => h e' (List.mem_cons_of_mem _ he')

theorem lookup_cons_ne {x : SourceEntry} {ss : List SourceEntry} {i : Nat}
    (h : x.decl.id ≠ i) : lookup (x :: ss) i = lookup ss i := by
  have hx : (x.decl.id == i) = false := beq_eq_false_iff_ne.mpr h
  simp [lookup, List.find?, hx]

theorem lookup_after {front rest : List SourceEntry} {e : SourceEntry}
    (h : ∀ x ∈ front, x.decl.id ≠ e.decl.id) :
    lookup (front ++ e :: rest) e.decl.id = some e := by
  induction front with
  | nil => simp [lookup]
  | cons x xs ih =>
    rw [List.cons_append, lookup_cons_ne (h x (by simp))]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

theorem requireUsable_of_loss {ss : List SourceEntry} {i : Nat}
    (hl : (lookup ss i).isSome = true) (h : lossOf ss i ≠ none) : requireUsable ss i ≠ none := by
  unfold requireUsable
  cases hlook : lookup ss i with
  | none => simp [hlook] at hl
  | some _ =>
    cases hloss : lossOf ss i with
    | none => exact False.elim (h hloss)
    | some l => cases l <;> simp

/-- A child is lost, wherever it sits, once any parent it names is lost on the older
entries. Newer sources may sit in front of it. A combination that names the child is
refused. The loss may be a withdrawal or a supersession, replacement or update. -/
theorem lost_parent_refuses_child (newer : List SourceEntry) (child : SourceEntry)
    (older : List SourceEntry) (parent : Nat)
    (hnew : ∀ e ∈ newer, e.decl.id ≠ child.decl.id)
    (hpar : ∀ e ∈ newer, e.decl.id ≠ parent) (hself : child.decl.id ≠ parent)
    (hp : parent ∈ child.decl.parents) (hw : lossOf older parent ≠ none)
    (s : State) (req : CombinationRequest)
    (hs : s.sources = newer ++ child :: older)
    (hc : child.decl.id ∈ req.operation.directSources) :
    lossOf s.sources child.decl.id ≠ none ∧ requireUsable s.sources child.decl.id ≠ none ∧
      ∃ r, step s (.combine req) = .error r := by
  have hfront : ∀ e ∈ newer ++ [child], e.decl.id ≠ parent := by
    intro e he
    rcases List.mem_append.mp he with hn | hc
    · exact hpar e hn
    · rcases List.mem_singleton.mp hc with rfl
      exact hself
  have hparent : lossOf (newer ++ child :: older) parent = lossOf older parent := by
    have hskip := lossOf_after (front := newer ++ [child]) (rest := older) (i := parent) hfront
    simpa [List.append_assoc, List.singleton_append] using hskip
  have hloss : lossOf (newer ++ child :: older) child.decl.id ≠ none := by
    rw [lossOf_after hnew, lossOf_eq]
    exact join_ne_of_right (parentLoss_ne_none hp hw)
  have hlook : lookup (newer ++ child :: older) child.decl.id = some child :=
    lookup_after hnew
  refine ⟨?_, ?_, combine_refuses_retired_source s req hc ?_⟩
  · simpa [hs] using hloss
  · apply requireUsable_of_loss
    · simp [hs, hlook]
    · simpa [hs] using hloss
  · simpa [hs] using hloss

/-- Withdrawal of any parent is a permanent loss of the child, so the use is refused as
`sourceWithdrawn`. -/
theorem withdrawn_parent_refuses_child (newer : List SourceEntry) (child : SourceEntry)
    (older : List SourceEntry) (parent : Nat)
    (hnew : ∀ e ∈ newer, e.decl.id ≠ child.decl.id)
    (hpar : ∀ e ∈ newer, e.decl.id ≠ parent) (hself : child.decl.id ≠ parent)
    (hp : parent ∈ child.decl.parents) (hw : lossOf older parent = some .permanent)
    (s : State) (req : CombinationRequest)
    (hs : s.sources = newer ++ child :: older)
    (hc : child.decl.id ∈ req.operation.directSources) :
    lossOf s.sources child.decl.id = some .permanent ∧
      requireUsable s.sources child.decl.id = some .sourceWithdrawn ∧
      ∃ r, step s (.combine req) = .error r := by
  have hloss : lossOf (newer ++ child :: older) child.decl.id = some .permanent := by
    rw [lossOf_after hnew, lossOf_eq, parentLoss_permanent hp hw]
    exact join_permanent _
  have hlook : lookup (newer ++ child :: older) child.decl.id = some child :=
    lookup_after hnew
  have hrefusal :=
    lost_parent_refuses_child newer child older parent hnew hpar hself hp (by rw [hw]; simp) s req
      hs hc
  refine ⟨?_, ?_, hrefusal.2.2⟩
  · simpa [hs] using hloss
  · rw [hs, requireUsable, hlook, hloss]

/-- In that ledger result 2 is stored valid and a reader sees it as needing recomputation, and
a reuse of result 2 is refused as `resultNotValid`. -/
theorem pending_reuse_example :
    pendingExample.stale = true ∧
    (findResult pendingExample.results 2).map (·.status) = some .valid ∧
    effClass pendingExample.sources pendingExample.stale pendingExample.results 2
      = some .recompute ∧
    (match step pendingExample
        (.combine { result := 4, operation := .evidenceReuse 2, replaces := none }) with
      | .ok _ => none
      | .error r => some r) = some Refusal.resultNotValid := by
  decide

end Antecedent.LedgerMachine
