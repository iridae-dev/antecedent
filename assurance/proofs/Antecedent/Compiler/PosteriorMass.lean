import Init.Data.Rat.Lemmas

/- Exact additive mass of a graph posterior.

Every original atom has a weight and a disposition. Grouping samples that share
a structure key adds those weights. A point whose denominator is a proper subset
of the total exists only for `Policy.conditionalOnIdentified`, and that
denominator is the mass used. Deferred atoms and a bounded search stay in the
account and forbid the point.

`floatMassLimit` is the separate limit of the executors' floating-point sums.
No theorem below assumes it. -/
namespace Antecedent.Compiler.PosteriorMass

inductive Disposition where
  | identified
  | unidentified
  | deferred
  | unevaluable
  | bounded
  deriving DecidableEq, Repr

inductive Policy where
  | conserve
  | conditionalOnIdentified
  deriving DecidableEq, Repr

structure Atom where
  key : Nat
  weight : Rat
  disposition : Disposition
  value : Option Rat

structure Group where
  key : Nat
  weight : Rat
  identified : Rat
  unidentified : Rat
  deferred : Rat
  unevaluable : Rat
  bounded : Rat

def Group.bucket (g : Group) : Disposition → Rat
  | .identified => g.identified
  | .unidentified => g.unidentified
  | .deferred => g.deferred
  | .unevaluable => g.unevaluable
  | .bounded => g.bounded

def piece (a : Atom) (d : Disposition) : Rat :=
  if a.disposition = d then a.weight else 0

def absorb (g : Group) (a : Atom) : Group :=
  ⟨g.key, g.weight + a.weight,
    g.identified + piece a .identified,
    g.unidentified + piece a .unidentified,
    g.deferred + piece a .deferred,
    g.unevaluable + piece a .unevaluable,
    g.bounded + piece a .bounded⟩

def single (a : Atom) : Group :=
  absorb ⟨a.key, 0, 0, 0, 0, 0, 0⟩ a

def insert (a : Atom) : List Group → List Group
  | [] => [single a]
  | g :: gs => if g.key = a.key then absorb g a :: gs else g :: insert a gs

def group : List Atom → List Group
  | [] => []
  | a :: xs => insert a (group xs)

def sumAtoms : List Atom → Rat
  | [] => 0
  | a :: xs => a.weight + sumAtoms xs

def sumGroups : List Group → Rat
  | [] => 0
  | g :: gs => g.weight + sumGroups gs

def sumBucket : List Atom → Disposition → Rat
  | [], _ => 0
  | a :: xs, d => piece a d + sumBucket xs d

def sumGroupBucket : List Group → Disposition → Rat
  | [], _ => 0
  | g :: gs, d => g.bucket d + sumGroupBucket gs d

theorem absorb_weight (g : Group) (a : Atom) : (absorb g a).weight = g.weight + a.weight := rfl

theorem absorb_bucket (g : Group) (a : Atom) (d : Disposition) :
    (absorb g a).bucket d = g.bucket d + piece a d := by
  cases d <;> rfl

theorem insert_weight (a : Atom) (gs : List Group) :
    sumGroups (insert a gs) = a.weight + sumGroups gs := by
  induction gs with
  | nil =>
    simp only [insert, sumGroups, single, absorb_weight]
    grind
  | cons g gs ih =>
    simp only [insert]
    split
    · simp only [sumGroups, absorb_weight]
      grind
    · simp only [sumGroups, ih]
      grind

theorem insert_bucket (a : Atom) (gs : List Group) (d : Disposition) :
    sumGroupBucket (insert a gs) d = piece a d + sumGroupBucket gs d := by
  induction gs with
  | nil =>
    simp only [insert, sumGroupBucket, single, absorb_bucket]
    cases d <;> simp [Group.bucket] <;> grind
  | cons g gs ih =>
    simp only [insert]
    split
    · simp only [sumGroupBucket, absorb_bucket]
      grind
    · simp only [sumGroupBucket, ih]
      grind

theorem group_preserves_mass (xs : List Atom) : sumGroups (group xs) = sumAtoms xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp only [group, sumAtoms, insert_weight, ih]

theorem group_preserves_buckets (xs : List Atom) (d : Disposition) :
    sumGroupBucket (group xs) d = sumBucket xs d := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp only [group, sumBucket, insert_bucket, ih]

theorem piece_partitions (a : Atom) :
    piece a .identified + piece a .unidentified + piece a .deferred + piece a .unevaluable +
        piece a .bounded = a.weight := by
  cases hd : a.disposition <;> simp [piece, hd] <;> grind

theorem buckets_partition (xs : List Atom) :
    sumBucket xs .identified + sumBucket xs .unidentified + sumBucket xs .deferred +
        sumBucket xs .unevaluable + sumBucket xs .bounded = sumAtoms xs := by
  induction xs with
  | nil => simp [sumBucket, sumAtoms]; grind
  | cons a xs ih =>
    simp only [sumBucket, sumAtoms]
    have hp := piece_partitions a
    grind

def contrib : List Atom → Rat
  | [] => 0
  | a :: xs =>
    (match a.value with
      | some v => a.weight * v
      | none => 0) + contrib xs

def missing : List Atom → Bool
  | [] => false
  | a :: xs => (a.disposition == .identified && a.value.isNone) || missing xs

inductive Point where
  | absent (massUsed : Rat)
  | full (value massUsed : Rat)
  | conditional (value massUsed : Rat)
  deriving DecidableEq, Repr

def isBlocked (xs : List Atom) : Bool :=
  decide (sumBucket xs .deferred ≠ 0) || decide (sumBucket xs .bounded ≠ 0)

def otherMass (xs : List Atom) : Rat :=
  sumBucket xs .unidentified + sumBucket xs .deferred + sumBucket xs .unevaluable +
    sumBucket xs .bounded

def pointOf (xs : List Atom) (policy : Policy) : Point :=
  let ident := sumBucket xs .identified
  let total := sumAtoms xs
  if isBlocked xs || decide (ident = 0) || missing xs then
    .absent total
  else if decide (otherMass xs = 0) then
    .full (contrib xs / ident) total
  else if policy == .conditionalOnIdentified then
    .conditional (contrib xs / ident) ident
  else
    .absent total

structure Published where
  total : Rat
  identified : Rat
  unidentified : Rat
  deferred : Rat
  unevaluable : Rat
  bounded : Rat
  policy : Policy
  point : Point
  covered : Nat
  deriving DecidableEq, Repr

def publish (xs : List Atom) (policy : Policy) : Published where
  total := sumAtoms xs
  identified := sumBucket xs .identified
  unidentified := sumBucket xs .unidentified
  deferred := sumBucket xs .deferred
  unevaluable := sumBucket xs .unevaluable
  bounded := sumBucket xs .bounded
  policy := policy
  point := pointOf xs policy
  covered := xs.length

def replay (original : List Atom) (published : Published) : Prop :=
  published = publish original published.policy

theorem publish_accounts (xs : List Atom) (policy : Policy) :
    (publish xs policy).covered = xs.length ∧
      (publish xs policy).identified + (publish xs policy).unidentified +
          (publish xs policy).deferred + (publish xs policy).unevaluable +
          (publish xs policy).bounded = (publish xs policy).total := by
  refine ⟨rfl, ?_⟩
  simpa [publish] using buckets_partition xs

theorem replay_accepts (xs : List Atom) (policy : Policy) : replay xs (publish xs policy) := rfl

def renormalizes (point : Point) (total : Rat) : Prop :=
  match point with
  | .conditional _ used => used ≠ total
  | _ => False

theorem other_zero_of_full {xs : List Atom} {policy : Policy} {value used : Rat}
    (h : pointOf xs policy = .full value used) : otherMass xs = 0 ∧ used = sumAtoms xs := by
  simp only [pointOf] at h
  split at h
  · cases h
  · split at h
    · rename_i hzero
      cases h
      exact ⟨of_decide_eq_true hzero, rfl⟩
    · split at h <;> cases h

theorem mass_used_of_conditional {xs : List Atom} {policy : Policy} {value used : Rat}
    (h : pointOf xs policy = .conditional value used) :
    policy = .conditionalOnIdentified ∧ used = sumBucket xs .identified ∧
      otherMass xs ≠ 0 ∧ used ≠ sumAtoms xs := by
  simp only [pointOf] at h
  split at h
  · cases h
  · split at h
    · cases h
    · rename_i hother
      split at h
      · rename_i hpol
        cases h
        refine ⟨eq_of_beq hpol, rfl, ?_, ?_⟩
        · exact fun hz => hother (decide_eq_true hz)
        · intro eq
          have partition := buckets_partition xs
          unfold otherMass at *
          grind
      · cases h

theorem renormalization_requires_policy (xs : List Atom) (policy : Policy) :
    renormalizes (pointOf xs policy) (sumAtoms xs) → policy = .conditionalOnIdentified := by
  intro h
  cases hp : pointOf xs policy with
  | absent _ => simp [renormalizes, hp] at h
  | full _ _ => simp [renormalizes, hp] at h
  | conditional _ _ =>
    exact (mass_used_of_conditional (xs := xs) (policy := policy) (by rw [hp])).1

theorem deferred_excludes_point (xs : List Atom) (policy : Policy)
    (h : sumBucket xs .deferred ≠ 0) : ∃ used, pointOf xs policy = .absent used := by
  have hb : isBlocked xs = true := by simp [isBlocked, h]
  simp [pointOf, hb]

theorem bounded_excludes_point (xs : List Atom) (policy : Policy)
    (h : sumBucket xs .bounded ≠ 0) : ∃ used, pointOf xs policy = .absent used := by
  have hb : isBlocked xs = true := by simp [isBlocked, h]
  simp [pointOf, hb]

def dropAt : List Atom → Nat → List Atom
  | [], _ => []
  | _ :: xs, 0 => xs
  | a :: xs, n + 1 => a :: dropAt xs n

def atWeight : List Atom → Nat → Rat
  | [], _ => 0
  | a :: _, 0 => a.weight
  | _ :: xs, n + 1 => atWeight xs n

def atKey : List Atom → Nat → Nat
  | [], _ => 0
  | a :: _, 0 => a.key
  | _ :: xs, n + 1 => atKey xs n

def atDisp : List Atom → Nat → Option Disposition
  | [], _ => none
  | a :: _, 0 => some a.disposition
  | _ :: xs, n + 1 => atDisp xs n

theorem dropAt_sum : ∀ (xs : List Atom) (i : Nat), i < xs.length →
    sumAtoms (dropAt xs i) + atWeight xs i = sumAtoms xs
  | [], _, h => absurd h (Nat.not_lt_zero _)
  | _ :: _, 0, _ => by
      simp [dropAt, atWeight, sumAtoms]
      grind
  | a :: xs, n + 1, h => by
      have hn : n < xs.length := Nat.lt_of_succ_lt_succ (by simpa [List.length_cons] using h)
      simp only [dropAt, atWeight, sumAtoms]
      rw [Rat.add_assoc, dropAt_sum xs n hn]

theorem drop_positive_fails (xs : List Atom) (i : Nat) (policy : Policy)
    (hi : i < xs.length) (hw : 0 < atWeight xs i) :
    ¬ replay xs (publish (dropAt xs i) policy) := by
  intro h
  simp only [replay] at h
  have hpol : (publish (dropAt xs i) policy).policy = policy := rfl
  rw [hpol] at h
  have htot : sumAtoms (dropAt xs i) = sumAtoms xs := by
    have := congrArg Published.total h
    simpa [publish] using this
  have hsum := dropAt_sum xs i hi
  rw [htot] at hsum
  have hzero : atWeight xs i = 0 :=
    Rat.add_left_cancel (sumAtoms xs) (by rw [hsum, Rat.add_zero])
  rw [hzero] at hw
  exact Rat.lt_irrefl hw

def duplicateAt (xs : List Atom) (i : Nat) : Prop :=
  ∃ j, j < xs.length ∧ j ≠ i ∧ atKey xs j = atKey xs i

theorem drop_duplicate_fails_replay (xs : List Atom) (i : Nat) (policy : Policy)
    (hi : i < xs.length) (hw : 0 < atWeight xs i) (_hdup : duplicateAt xs i) :
    ¬ replay xs (publish (dropAt xs i) policy) :=
  drop_positive_fails xs i policy hi hw

theorem drop_deferred_fails_replay (xs : List Atom) (i : Nat) (policy : Policy)
    (hi : i < xs.length) (hw : 0 < atWeight xs i) (_hdisp : atDisp xs i = some .deferred) :
    ¬ replay xs (publish (dropAt xs i) policy) :=
  drop_positive_fails xs i policy hi hw

theorem posterior_mass_preserved (xs : List Atom) (policy : Policy) :
    sumGroups (group xs) = sumAtoms xs ∧
      (∀ d, sumGroupBucket (group xs) d = sumBucket xs d) ∧
      (publish xs policy).covered = xs.length ∧
      (publish xs policy).identified + (publish xs policy).unidentified +
          (publish xs policy).deferred + (publish xs policy).unevaluable +
          (publish xs policy).bounded = (publish xs policy).total ∧
      ((sumBucket xs .deferred ≠ 0 ∨ sumBucket xs .bounded ≠ 0) →
        ∃ used, (publish xs policy).point = .absent used) ∧
      (renormalizes (publish xs policy).point (publish xs policy).total →
        policy = .conditionalOnIdentified) := by
  refine ⟨group_preserves_mass xs, group_preserves_buckets xs, (publish_accounts xs policy).1,
    (publish_accounts xs policy).2, ?_, ?_⟩
  · intro h
    cases h with
    | inl hd =>
      rcases deferred_excludes_point xs policy hd with ⟨used, hp⟩
      exact ⟨used, by simpa [publish] using hp⟩
    | inr hb =>
      rcases bounded_excludes_point xs policy hb with ⟨used, hp⟩
      exact ⟨used, by simpa [publish] using hp⟩
  · intro h
    exact renormalization_requires_policy xs policy (by simpa [publish] using h)

/-- Stated limit of executor `f64` addition. Not a hypothesis of `posterior_mass_preserved`. -/
def floatMassLimit : Rat := 1 / 1000000000000

end Antecedent.Compiler.PosteriorMass
