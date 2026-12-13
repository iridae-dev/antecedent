/-!
Artifact identity, replay, and current versus historical authority.

`exportBytes` stores the bytes. `seal` marks them sealed. `loadExpecting` is acceptance
against an identity the consumer holds: it binds only when the presented bytes are the
stored ones. `loadOpen` admits stored bytes with no expected identity, and that outcome
is not `bound`. `replay` reads the stored bytes and still succeeds after withdrawal.
`reuseCurrent` is the current use, and it is refused once the evidence is withdrawn.
`withdraw` also marks a plan node that depends on the evidence stale. Nothing later
clears the withdrawal, so current authority does not return.
-/

namespace Antecedent.ArtifactAuthority

inductive Outcome where
  | bound
  | openAdmission
  | mismatch
  | missing
  | notSealed
  | currentRefused
  | stale
  deriving DecidableEq, Repr

inductive Op where
  | exportBytes (bytes : Nat)
  | sealArtifact
  | loadExpecting (presented : Nat)
  | loadOpen (presented : Nat)
  | replay
  | reuseCurrent
  | withdraw
  deriving DecidableEq, Repr

structure State where
  stored : Option Nat
  sealed : Bool
  withdrawn : Bool
  planStale : Bool
  deriving DecidableEq, Repr

def State.empty : State :=
  { stored := none, sealed := false, withdrawn := false, planStale := false }

def step (s : State) : Op → Except Outcome State
  | .exportBytes bytes =>
    if s.withdrawn then .error .currentRefused
    else .ok { s with stored := some bytes, sealed := false }
  | .sealArtifact =>
    match s.stored with
    | none => .error .missing
    | some _ => .ok { s with sealed := true }
  | .loadExpecting presented =>
    match s.stored with
    | none => .error .missing
    | some bytes =>
      if !s.sealed then .error .notSealed
      else if presented = bytes then .ok s
      else .error .mismatch
  | .loadOpen presented =>
    match s.stored with
    | none => .error .missing
    | some bytes =>
      if !s.sealed then .error .notSealed
      else if presented = bytes then .ok s
      else .error .mismatch
  | .replay =>
    match s.stored with
    | none => .error .missing
    | some _ => .ok s
  | .reuseCurrent =>
    if s.withdrawn || s.planStale then .error .currentRefused
    else
      match s.stored with
      | none => .error .missing
      | some _ => .ok s
  | .withdraw =>
    .ok { s with withdrawn := true, planStale := true }

def exec (s : State) : List Op → State
  | [] => s
  | op :: rest =>
    match step s op with
    | .error _ => exec s rest
    | .ok s' => exec s' rest

theorem withdrawal_sets_stale (s : State) :
    step s .withdraw = .ok { s with withdrawn := true, planStale := true } := by
  simp [step]

theorem current_reuse_refused_when_withdrawn (s : State) (h : s.withdrawn = true) :
    step s .reuseCurrent = .error .currentRefused := by
  simp [step, h]

theorem replay_keeps_stored_bytes (s : State) (bytes : Nat) (h : s.stored = some bytes) :
    step s .replay = .ok s := by
  simp [step, h]

/-- Withdrawal prevents current reuse even when the stored artifact still replays. -/
theorem withdrawal_blocks_current_reuse_and_replay_holds (s : State) (bytes : Nat)
    (h : s.stored = some bytes) :
    step { s with withdrawn := true, planStale := true } .reuseCurrent = .error .currentRefused ∧
      step { s with withdrawn := true, planStale := true } .replay = .ok
        { s with withdrawn := true, planStale := true } := by
  refine ⟨?_, ?_⟩
  · exact current_reuse_refused_when_withdrawn _ rfl
  · exact replay_keeps_stored_bytes _ bytes (by simp [h])

/-- A plan node whose evidence was withdrawn is stale, and using it is refused. -/
theorem withdrawn_plan_node_is_stale (s s' : State) (h : step s .withdraw = .ok s') :
    s'.planStale = true ∧ step s' .reuseCurrent = .error .currentRefused := by
  simp [step] at h
  subst h
  exact ⟨rfl, by simp [step]⟩

theorem withdrawn_stays (s : State) (op : Op) (s' : State)
    (hw : s.withdrawn = true) (h : step s op = .ok s') : s'.withdrawn = true := by
  cases op with
  | exportBytes _ => simp [step, hw] at h
  | withdraw =>
    simp [step] at h
    rw [← h]
  | sealArtifact =>
    cases hs : s.stored with
    | none => simp [step, hs] at h
    | some _ =>
      simp [step, hs] at h
      rw [← h]
      exact hw
  | replay =>
    cases hs : s.stored with
    | none => simp [step, hs] at h
    | some _ =>
      simp [step, hs] at h
      rw [← h]
      exact hw
  | reuseCurrent => simp [step, hw] at h
  | loadExpecting presented =>
    cases hs : s.stored with
    | none => simp [step, hs] at h
    | some bytes =>
      cases hseal : s.sealed with
      | false => simp [step, hs, hseal] at h
      | true =>
        by_cases hp : presented = bytes
        · simp [step, hs, hseal, hp] at h
          rw [← h]
          exact hw
        · simp [step, hs, hseal, hp] at h
  | loadOpen presented =>
    cases hs : s.stored with
    | none => simp [step, hs] at h
    | some bytes =>
      cases hseal : s.sealed with
      | false => simp [step, hs, hseal] at h
      | true =>
        by_cases hp : presented = bytes
        · simp [step, hs, hseal, hp] at h
          rw [← h]
          exact hw
        · simp [step, hs, hseal, hp] at h

/-- No later operation returns current authority. This is every finite length. -/
theorem current_authority_never_returns (s0 : State) (ops : List Op)
    (h0 : (exec s0 ops).withdrawn = true) :
    step (exec s0 ops) .reuseCurrent = .error .currentRefused :=
  current_reuse_refused_when_withdrawn _ h0

end Antecedent.ArtifactAuthority
