import Std.Tactic

set_option linter.unusedSimpArgs false

/- A model of identified-functional evaluation and of the simplifier's child walk.

   The walk rebuilds a node from simplified children, then applies the local rules:
   a singleton product is the factor, and an empty sum or integral is the body.
   A nonempty binder whose variables are all free is kept. A binder with a variable
   that is not free is a typed refusal, not a rewrite. Ratios are not entered, so the
   node that a zero denominator or an overflowing quotient is blamed on stays put.

   This is not a proof about the Rust evaluator. Arena identity, memoization, extended
   floating arithmetic, cancellation scales, quadrature, and the dense index path are
   outside the model. The assumptions that the proofs use are the fields and lemmas below. -/
namespace Antecedent.Compiler.Expression

abbrev Var := Nat
abbrev Origin := Nat
abbrev Cell := Nat
abbrev Assign := List (Var × Int)

def Assign.get (a : Assign) (v : Var) : Option Int :=
  (a.find? fun p => p.1 == v).map (·.2)

/-- Bind `vars` to `row` for one scoped call. The previous assignment is not updated. -/
def bindVars (vars : List Var) (row : List Int) (a : Assign) : Assign :=
  List.zip vars row ++ a

/-- Exact integers, plus one nonzero value that is too small to be a denominator. -/
inductive Scalar where
  | num : Int → Scalar
  | tiny : Scalar
  deriving DecidableEq, Repr

namespace Scalar

/-- Multiplication has a left unit and annihilates on exact zero. It is not used as a
    reason to regroup factors: a missing cell is not a scalar. -/
def mul : Scalar → Scalar → Scalar
  | .num a, .num b => if a == 0 || b == 0 then .num 0 else .num (a * b)
  | .num a, .tiny => if a == 0 then .num 0 else .tiny
  | .tiny, .num b => if b == 0 then .num 0 else .tiny
  | .tiny, .tiny => .tiny

def add : Scalar → Scalar → Scalar
  | .num a, .num b => .num (a + b)
  | .num _, .tiny => .tiny
  | .tiny, _ => .tiny

def neg : Scalar → Scalar
  | .num a => .num (-a)
  | .tiny => .tiny

def isZero : Scalar → Bool
  | .num n => n == 0
  | .tiny => false

theorem mul_one (s : Scalar) : mul (.num 1) s = s := by
  cases s with
  | tiny => rfl
  | num n =>
    by_cases h : n = 0
    · simp [mul, h]
    · simp [mul, h, Int.one_mul]

theorem add_zero (s : Scalar) : add s (.num 0) = s := by
  cases s with
  | num n => simp [add, Int.add_zero]
  | tiny => rfl

end Scalar

inductive FailureKind where
  | missingCell
  | zeroDenominator
  | overflow
  | missingBinding : Var → FailureKind
  | emptySupport : Var → FailureKind
  | supportShape
  deriving DecidableEq, Repr

/-- A failure names the node that raised it. -/
structure Failure where
  kind : FailureKind
  origin : Origin
  deriving DecidableEq, Repr

inductive Outcome where
  | value : Scalar → Outcome
  | fail : Failure → Outcome
  deriving DecidableEq, Repr

inductive CellResult where
  | val : Scalar → CellResult
  | missing : CellResult
  | unbound : Var → CellResult
  deriving DecidableEq, Repr

inductive BinderKind where
  | sum
  | integral
  deriving DecidableEq, Repr

structure DeadBinder where
  kind : BinderKind
  variables : List Var
  deriving DecidableEq, Repr

inductive Expr where
  | factor : Origin → Cell → List Var → Expr
  | kernel : Origin → Expr → Expr
  | product : Origin → List Expr → Expr
  | sum : Origin → List Var → Expr → Expr
  | integral : Origin → List Var → Expr → Expr
  | ratio : Origin → Expr → Expr → Expr
  | expect : Origin → Var → Expr → Expr
  | contrast : Origin → Expr → Expr → Expr
  deriving Repr

def collect : Expr → List Var
  | .factor _ _ vs => vs
  | .kernel _ b => collect b
  | .product _ cs => cs.flatMap collect
  | .sum _ vs b => (collect b).filter fun v => !vs.contains v
  | .integral _ vs b => (collect b).filter fun v => !vs.contains v
  | .ratio _ n d => collect n ++ collect d
  | .expect _ y b => (collect b).filter fun v => v != y
  | .contrast _ l r => collect l ++ collect r

/-- Bound variables that do not occur free in the body, in binder order. -/
def deadVars (bound : List Var) (body : Expr) : List Var :=
  bound.filter fun v => !(collect body).contains v

/-- Variables an expectation enumerates after it drops an outer binding of the outcome.
    Every free variable is treated as a density variable: a conditioning parameter that
    must already be bound is outside this model. -/
def scopeVars (body : Expr) (y : Var) (a : Assign) : List Var :=
  let erased := a.filter fun p => p.1 != y
  let rest := (collect body).filter fun v => v != y && (Assign.get erased v).isNone
  rest ++ [y]

inductive ProductAcc where
  | run : Scalar → Bool → Option Origin → ProductAcc
  | stop : Failure → ProductAcc

def productStart : ProductAcc := .run (.num 1) false none

/-- Missing cells wait. Exact zero in the same product drops them. Any other failure is the
    product's failure, and it is the first one in operand order. -/
def productStep (acc : ProductAcc) (next : Outcome) : ProductAcc :=
  match acc with
  | .stop f => .stop f
  | .run total sawZero missing? =>
    match next with
    | .fail f =>
      match f.kind with
      | .missingCell => .run total sawZero (missing? <|> some f.origin)
      | _ => .stop f
    | .value v => .run (Scalar.mul total v) (sawZero || Scalar.isZero v) missing?

def productFinish : ProductAcc → Outcome
  | .stop f => .fail f
  | .run total sawZero missing? =>
    match missing? with
    | some o => if sawZero then .value total else .fail ⟨.missingCell, o⟩
    | none => .value total

def evalProduct (os : List Outcome) : Outcome :=
  productFinish (os.foldl productStep productStart)

def divide (origin : Origin) (n d : Scalar) : Outcome :=
  match n, d with
  | .num 0, .tiny => .value (.num 0)
  | _, .tiny => .fail ⟨.overflow, origin⟩
  | _, .num 0 => .fail ⟨.zeroDenominator, origin⟩
  | .num a, .num b => .value (.num (a / b))
  | .tiny, .num _ => .fail ⟨.overflow, origin⟩

/-- A provider answers cells and the rows of one scope. The empty scope is one row of weight 1
    and binds nothing: that is what makes an empty binder the identity. Fold weights in this
    model are the counting measure. A quadrature weight, including zero, is not represented;
    Rust multiplies by a quadrature weight only after the body has succeeded, so a zero weight
    there does not hide a missing cell. -/
structure Provider where
  cell : Cell → Assign → CellResult
  support : List Var → Except Var (List (List Int))
  outcome : Var → Assign → Option Int
  emptySupport : support [] = .ok [[]]

def rewriteBinder (kind : BinderKind) (origin : Origin) (vars : List Var) (body : Expr) :
    Except DeadBinder Expr :=
  let dead := deadVars vars body
  if vars.isEmpty then
    .ok body
  else if dead.isEmpty then
    match kind with
    | .sum => .ok (.sum origin vars body)
    | .integral => .ok (.integral origin vars body)
  else
    .error ⟨kind, dead⟩

/-- Local rules. A product of any other length is unchanged: regrouping is not a rule. -/
def applyLocal : Expr → Except DeadBinder Expr
  | .product _ [only] => .ok only
  | .sum origin vars body => rewriteBinder .sum origin vars body
  | .integral origin vars body => rewriteBinder .integral origin vars body
  | e => .ok e

mutual

def simplify : Expr → Except DeadBinder Expr
  | .factor o c vs => .ok (.factor o c vs)
  | .kernel o b =>
    match simplify b with
    | .error e => .error e
    | .ok b' => .ok (.kernel o b')
  | .product o cs =>
    match simplifyList cs with
    | .error e => .error e
    | .ok cs' => applyLocal (.product o cs')
  | .sum o vars b =>
    match simplify b with
    | .error e => .error e
    | .ok b' => rewriteBinder .sum o vars b'
  | .integral o vars b =>
    match simplify b with
    | .error e => .error e
    | .ok b' => rewriteBinder .integral o vars b'
  | .ratio o n d => .ok (.ratio o n d)
  | .expect o y b =>
    match simplify b with
    | .error e => .error e
    | .ok b' => .ok (.expect o y b')
  | .contrast o l r =>
    match simplify l with
    | .error e => .error e
    | .ok l' =>
      match simplify r with
      | .error e => .error e
      | .ok r' => .ok (.contrast o l' r')

/-- The child walk, one operand at a time. Ratio operands are not in this walk. -/
def simplifyList : List Expr → Except DeadBinder (List Expr)
  | [] => .ok []
  | c :: cs =>
    match simplify c with
    | .error e => .error e
    | .ok c' =>
      match simplifyList cs with
      | .error e => .error e
      | .ok cs' => .ok (c' :: cs')

end

mutual

def eval (p : Provider) (a : Assign) (e : Expr) : Outcome :=
  match e with
  | .factor o c _ =>
    match p.cell c a with
    | .missing => .fail ⟨.missingCell, o⟩
    | .unbound v => .fail ⟨.missingBinding v, o⟩
    | .val s => .value s
  | .kernel _ b => eval p a b
  | .product _ cs => evalProduct (evalChildren p a cs)
  | .sum o vars b =>
    match p.support vars with
    | .error v => .fail ⟨.emptySupport v, o⟩
    | .ok rows => sumRows p a o vars b rows
  | .integral o vars b =>
    match p.support vars with
    | .error v => .fail ⟨.emptySupport v, o⟩
    | .ok rows => sumRows p a o vars b rows
  | .ratio o n d =>
    match eval p a n with
    | .fail f => .fail f
    | .value x =>
      match eval p a d with
      | .fail f => .fail f
      | .value y => divide o x y
  | .expect o y b =>
    let erased := a.filter fun p => p.1 != y
    let vars := scopeVars b y a
    match p.support vars with
    | .error v => .fail ⟨.emptySupport v, o⟩
    | .ok rows => expectRows p erased o y vars b rows
  | .contrast _ l r =>
    match eval p a l with
    | .fail f => .fail f
    | .value x =>
      match eval p a r with
      | .fail f => .fail f
      | .value y => .value (Scalar.add x (Scalar.neg y))
termination_by (sizeOf e, 0)
decreasing_by
  all_goals first
    | apply Prod.Lex.right
      simp [List.length_cons]
      omega
    | apply Prod.Lex.left
      simp [Expr.kernel.sizeOf_spec, Expr.product.sizeOf_spec, Expr.sum.sizeOf_spec,
        Expr.integral.sizeOf_spec, Expr.ratio.sizeOf_spec, Expr.expect.sizeOf_spec,
        Expr.contrast.sizeOf_spec, List.cons.sizeOf_spec]
      omega

def evalChildren (p : Provider) (a : Assign) (cs : List Expr) : List Outcome :=
  match cs with
  | [] => []
  | c :: rest => eval p a c :: evalChildren p a rest
termination_by (sizeOf cs, 0)
decreasing_by
  all_goals first
    | apply Prod.Lex.right
      simp [List.length_cons]
      omega
    | apply Prod.Lex.left
      simp [Expr.kernel.sizeOf_spec, Expr.product.sizeOf_spec, Expr.sum.sizeOf_spec,
        Expr.integral.sizeOf_spec, Expr.ratio.sizeOf_spec, Expr.expect.sizeOf_spec,
        Expr.contrast.sizeOf_spec, List.cons.sizeOf_spec]
      omega

/-- One scope. Each row is bound for the body call only; the next row sees `a` again. -/
def sumRows (p : Provider) (a : Assign) (origin : Origin) (vars : List Var) (body : Expr)
    (rows : List (List Int)) : Outcome :=
  match rows with
  | [] => .value (.num 0)
  | row :: rest =>
    if row.length != vars.length then
      .fail ⟨.supportShape, origin⟩
    else
      match eval p (bindVars vars row a) body with
      | .fail f => .fail f
      | .value z =>
        match sumRows p a origin vars body rest with
        | .fail f => .fail f
        | .value t => .value (Scalar.add z t)
termination_by (sizeOf body, rows.length)
decreasing_by
  all_goals
    rw [Prod.lex_def]
    right
    refine ⟨rfl, ?_⟩
    simp_all [List.length_cons]

def expectRows (p : Provider) (a : Assign) (origin : Origin) (y : Var) (vars : List Var)
    (body : Expr) (rows : List (List Int)) : Outcome :=
  match rows with
  | [] => .value (.num 0)
  | row :: rest =>
    if row.length != vars.length then
      .fail ⟨.supportShape, origin⟩
    else
      let bound := bindVars vars row a
      match eval p bound body with
      | .fail f => .fail f
      | .value dens =>
        match p.outcome y bound with
        | none => .fail ⟨.missingBinding y, origin⟩
        | some yv =>
          match expectRows p a origin y vars body rest with
          | .fail f => .fail f
          | .value t => .value (Scalar.add (Scalar.mul (.num yv) dens) t)
termination_by (sizeOf body, rows.length)
decreasing_by
  all_goals
    rw [Prod.lex_def]
    right
    refine ⟨rfl, ?_⟩
    simp_all [List.length_cons]

end

macro "takeOk" h:ident : tactic =>
  `(tactic| first | subst $h | (have hEq := Except.ok.inj $h; subst hEq))

theorem evalProduct_singleton (o : Outcome) : evalProduct [o] = o := by
  have fold : evalProduct [o] = productFinish (productStep productStart o) := by
    simp [evalProduct, List.foldl_cons, List.foldl_nil]
  rw [fold]
  cases o with
  | value s => simp [productStep, productStart, productFinish, Scalar.mul_one]
  | fail f =>
    cases f with
    | mk kind origin =>
      cases kind <;> simp [productStep, productStart, productFinish]

theorem evalChildren_map (p : Provider) (a : Assign) (cs : List Expr) :
    evalChildren p a cs = cs.map (eval p a) := by
  induction cs with
  | nil => simp [evalChildren]
  | cons c cs ih => simp [evalChildren, ih]

theorem eval_singleton (p : Provider) (a : Assign) (o : Origin) (c : Expr) :
    eval p a (.product o [c]) = eval p a c := by
  simp [eval, evalChildren_map, evalProduct_singleton]

theorem eval_empty_rows (p : Provider) (a : Assign) (origin : Origin) (body : Expr) :
    sumRows p a origin [] body [[]] = eval p a body := by
  simp [sumRows, bindVars, List.zip, Scalar.add_zero]
  cases eval p a body <;> simp [sumRows]

theorem eval_empty_sum (p : Provider) (a : Assign) (o : Origin) (body : Expr) :
    eval p a (.sum o [] body) = eval p a body := by
  simp [eval, p.emptySupport, eval_empty_rows]

theorem eval_empty_integral (p : Provider) (a : Assign) (o : Origin) (body : Expr) :
    eval p a (.integral o [] body) = eval p a body := by
  simp [eval, p.emptySupport, eval_empty_rows]

theorem local_preservation (p : Provider) (a : Assign) (e e' : Expr)
    (h : applyLocal e = .ok e') : eval p a e' = eval p a e := by
  cases e with
  | factor o c vs => simp [applyLocal] at h; takeOk h; rfl
  | kernel o b => simp [applyLocal] at h; takeOk h; rfl
  | ratio o n d => simp [applyLocal] at h; takeOk h; rfl
  | expect o y b => simp [applyLocal] at h; takeOk h; rfl
  | contrast o l r => simp [applyLocal] at h; takeOk h; rfl
  | product o cs =>
    cases cs with
    | nil => simp [applyLocal] at h; takeOk h; rfl
    | cons c rest =>
      cases rest with
      | nil =>
        simp [applyLocal] at h
        takeOk h
        exact (eval_singleton p a o c).symm
      | cons c2 rest => simp [applyLocal] at h; takeOk h; rfl
  | sum o vars b =>
    simp [applyLocal, rewriteBinder] at h
    split at h
    · rename_i hvars
      subst hvars
      takeOk h
      exact (eval_empty_sum p a o b).symm
    · split at h
      · takeOk h; rfl
      · contradiction
  | integral o vars b =>
    simp [applyLocal, rewriteBinder] at h
    split at h
    · rename_i hvars
      subst hvars
      takeOk h
      exact (eval_empty_integral p a o b).symm
    · split at h
      · takeOk h; rfl
      · contradiction

theorem collect_filter_not_mem_nil (xs : List Var) :
    xs.filter (fun v => !([] : List Var).contains v) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.filter, ih]

theorem collect_empty_sum (o : Origin) (b : Expr) :
    collect (.sum o [] b) = collect b := by
  simp [collect, collect_filter_not_mem_nil]

theorem collect_empty_integral (o : Origin) (b : Expr) :
    collect (.integral o [] b) = collect b := by
  simp [collect, collect_filter_not_mem_nil]

theorem collect_singleton (o : Origin) (c : Expr) :
    collect (.product o [c]) = collect c := by
  simp [collect]

theorem sizeOf_mem_list {α : Type} [SizeOf α] (x : α) (xs : List α) (h : x ∈ xs) :
    sizeOf x < sizeOf xs := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    simp only [List.mem_cons] at h
    cases h with
    | inl hxy =>
      subst hxy
      rw [List.cons.sizeOf_spec]
      omega
    | inr h =>
      have hlt := ih h
      rw [List.cons.sizeOf_spec]
      omega

theorem sizeOf_expr_mem (c : Expr) (cs : List Expr) (h : c ∈ cs) : sizeOf c < sizeOf cs :=
  sizeOf_mem_list c cs h

theorem collect_list_preserved (n : Nat)
    (ih : ∀ e, sizeOf e ≤ n → ∀ e', simplify e = .ok e' → collect e' = collect e)
    (cs cs' : List Expr) (hsize : ∀ c ∈ cs, sizeOf c ≤ n)
    (h : simplifyList cs = .ok cs') : cs'.flatMap collect = cs.flatMap collect := by
  induction cs generalizing cs' with
  | nil => simp [simplifyList] at h; takeOk h; rfl
  | cons c cs ihc =>
    simp [simplifyList] at h
    split at h
    · contradiction
    · rename_i c' hc
      split at h
      · contradiction
      · rename_i cs'' hcs
        simp at h
        takeOk h
        have hcEq := ih c (hsize c List.mem_cons_self) c' hc
        have htail : ∀ x ∈ cs, sizeOf x ≤ n := fun x hx => hsize x (List.mem_cons_of_mem c hx)
        have hrest := ihc cs'' htail hcs
        simp [hcEq, hrest]

theorem collect_preserved_le (n : Nat) (e : Expr) (hn : sizeOf e ≤ n) (e' : Expr)
    (h : simplify e = .ok e') : collect e' = collect e := by
  induction n generalizing e e' with
  | zero =>
    cases e <;> simp at hn
  | succ n ih =>
    cases e with
    | factor o c vs => simp [simplify] at h; takeOk h; rfl
    | kernel o b =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i b' hb
        simp at h
        takeOk h
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        simp [collect, ih b hbSize b' hb]
    | product o cs =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i cs' hcs
        have hchild : ∀ c ∈ cs, sizeOf c ≤ n := by
          intro c hc
          have hlt : sizeOf c < sizeOf cs := sizeOf_expr_mem c cs hc
          simp at hn
          omega
        have hflat := collect_list_preserved n
          (fun e he e' he' => ih e he e' he') cs cs' hchild hcs
        simp [applyLocal] at h
        cases cs' with
        | nil => simp at h; takeOk h; simp [collect, hflat]
        | cons c rest =>
          cases rest with
          | nil =>
            simp at h
            takeOk h
            simpa [collect] using hflat
          | cons c2 rest => simp at h; takeOk h; simp [collect, hflat]
    | sum o vars b =>
      simp [simplify, rewriteBinder] at h
      split at h
      · contradiction
      · rename_i b' hb
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        have hbC := ih b hbSize b' hb
        split at h
        · rename_i hvars
          subst hvars
          takeOk h
          simpa [collect_empty_sum] using hbC
        · split at h
          · takeOk h
            simp [collect, hbC]
          · contradiction
    | integral o vars b =>
      simp [simplify, rewriteBinder] at h
      split at h
      · contradiction
      · rename_i b' hb
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        have hbC := ih b hbSize b' hb
        split at h
        · rename_i hvars
          subst hvars
          takeOk h
          simpa [collect_empty_integral] using hbC
        · split at h
          · takeOk h
            simp [collect, hbC]
          · contradiction
    | ratio o num den => simp [simplify] at h; takeOk h; rfl
    | expect o y b =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i b' hb
        simp at h
        takeOk h
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        simp [collect, ih b hbSize b' hb]
    | contrast o l r =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i l' hl
        split at h
        · contradiction
        · rename_i r' hr
          simp at h
          takeOk h
          have hlSize : sizeOf l ≤ n := by simp at hn; omega
          have hrSize : sizeOf r ≤ n := by simp at hn; omega
          simp [collect, ih l hlSize l' hl, ih r hrSize r' hr]

theorem sumRows_congr (p : Provider) (a : Assign) (origin : Origin) (vars : List Var)
    (b b' : Expr) (rows : List (List Int))
    (h : ∀ a, eval p a b' = eval p a b) :
    sumRows p a origin vars b' rows = sumRows p a origin vars b rows := by
  induction rows with
  | nil => simp [sumRows]
  | cons row rest ih =>
    simp [sumRows, h, ih]

theorem expectRows_congr (p : Provider) (a : Assign) (origin : Origin) (y : Var)
    (vars : List Var) (b b' : Expr) (rows : List (List Int))
    (h : ∀ a, eval p a b' = eval p a b) :
    expectRows p a origin y vars b' rows = expectRows p a origin y vars b rows := by
  induction rows with
  | nil => simp [expectRows]
  | cons row rest ih =>
    simp [expectRows, h, ih]

theorem scopeVars_collect (b b' : Expr) (y : Var) (a : Assign) (h : collect b' = collect b) :
    scopeVars b' y a = scopeVars b y a := by
  simp [scopeVars, h]

theorem eval_list_preserved (p : Provider) (n : Nat)
    (ih : ∀ e, sizeOf e ≤ n → ∀ e' a, simplify e = .ok e' → eval p a e' = eval p a e)
    (cs cs' : List Expr) (hsize : ∀ c ∈ cs, sizeOf c ≤ n)
    (h : simplifyList cs = .ok cs') :
    ∀ a, evalChildren p a cs' = evalChildren p a cs := by
  induction cs generalizing cs' with
  | nil => simp [simplifyList] at h; takeOk h; intro a; rfl
  | cons c cs ihc =>
    simp [simplifyList] at h
    split at h
    · contradiction
    · rename_i c' hc
      split at h
      · contradiction
      · rename_i cs'' hcs
        simp at h
        takeOk h
        intro a
        have hcEval := ih c (hsize c List.mem_cons_self) c' a hc
        have htail : ∀ x ∈ cs, sizeOf x ≤ n := fun x hx => hsize x (List.mem_cons_of_mem c hx)
        have hrest := ihc cs'' htail hcs a
        simp [evalChildren, hcEval, hrest]

theorem preserved_le (p : Provider) (n : Nat) (e : Expr) (hn : sizeOf e ≤ n) (e' : Expr)
    (a : Assign) (h : simplify e = .ok e') : eval p a e' = eval p a e := by
  induction n generalizing e e' a with
  | zero => cases e <;> simp at hn
  | succ n ih =>
    cases e with
    | factor o c vs => simp [simplify] at h; takeOk h; rfl
    | kernel o b =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i b' hb
        simp at h
        takeOk h
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        simp [eval, ih b hbSize b' a hb]
    | product o cs =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i cs' hcs
        have hchild : ∀ c ∈ cs, sizeOf c ≤ n := by
          intro c hc
          have hlt : sizeOf c < sizeOf cs := sizeOf_expr_mem c cs hc
          simp at hn
          omega
        have hlist := eval_list_preserved p n
          (fun e he e' a he' => ih e he e' a he') cs cs' hchild hcs
        have hlocal : eval p a e' = eval p a (.product o cs') :=
          local_preservation p a (.product o cs') e' h
        have hprod : eval p a (.product o cs') = eval p a (.product o cs) := by
          simp [eval, hlist a]
        exact hlocal.trans hprod
    | sum o vars b =>
      simp [simplify, rewriteBinder] at h
      split at h
      · contradiction
      · rename_i b' hb
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        have hbEval : ∀ a, eval p a b' = eval p a b := fun a => ih b hbSize b' a hb
        split at h
        · rename_i hvars
          subst hvars
          takeOk h
          rw [hbEval a]
          exact (eval_empty_sum p a o b).symm
        · split at h
          · takeOk h
            simp [eval, sumRows_congr p a o vars b b' _ hbEval]
          · contradiction
    | integral o vars b =>
      simp [simplify, rewriteBinder] at h
      split at h
      · contradiction
      · rename_i b' hb
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        have hbEval : ∀ a, eval p a b' = eval p a b := fun a => ih b hbSize b' a hb
        split at h
        · rename_i hvars
          subst hvars
          takeOk h
          rw [hbEval a]
          exact (eval_empty_integral p a o b).symm
        · split at h
          · takeOk h
            simp [eval, sumRows_congr p a o vars b b' _ hbEval]
          · contradiction
    | ratio o num den => simp [simplify] at h; takeOk h; rfl
    | expect o y b =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i b' hb
        simp at h
        takeOk h
        have hbSize : sizeOf b ≤ n := by simp at hn; omega
        have hbEval : ∀ a, eval p a b' = eval p a b := fun a => ih b hbSize b' a hb
        have hbCollect := collect_preserved_le (sizeOf b) b (Nat.le_refl _) b' hb
        simp [eval, scopeVars_collect b b' y a hbCollect,
          expectRows_congr p _ o y _ b b' _ hbEval]
    | contrast o l r =>
      simp [simplify] at h
      split at h
      · contradiction
      · rename_i l' hl
        split at h
        · contradiction
        · rename_i r' hr
          simp at h
          takeOk h
          have hlSize : sizeOf l ≤ n := by simp at hn; omega
          have hrSize : sizeOf r ≤ n := by simp at hn; omega
          have hlEval := ih l hlSize l' a hl
          have hrEval := ih r hrSize r' a hr
          simp [eval, hlEval, hrEval]

/-- The child walk followed by the local rules preserves the value or the typed failure,
    including the node the failure names. -/
theorem recursive_preservation (p : Provider) (e e' : Expr) (a : Assign)
    (h : simplify e = .ok e') : eval p a e' = eval p a e :=
  preserved_le p (sizeOf e) e (Nat.le_refl _) e' a h

/- Regrouping a scoped product into a product of scopes pulls a missing cell away from the
   exact zero that was suppressing it. -/

def regroup : Expr → Expr
  | .sum o vars (.product p [x, y]) => .product p [.sum o vars x, .sum o vars y]
  | e => e

def weightSource : Expr :=
  .sum 10 [0] (.product 11 [.factor 1 0 [0], .factor 2 1 [0]])

def weightCell : Cell → Assign → CellResult
  | 0, a => if a.get 0 == some 1 then .missing else .val (.num 1)
  | 1, a => if a.get 0 == some 1 then .val (.num 0) else .val (.num 1)
  | _, _ => .val (.num 0)

def weightSupport : List Var → Except Var (List (List Int))
  | [] => .ok [[]]
  | [0] => .ok [[0], [1]]
  | _ => .error 0

def weightProvider : Provider where
  cell := weightCell
  support := weightSupport
  outcome := fun _ _ => some 0
  emptySupport := rfl

theorem regrouping_changes_the_failure :
    simplify weightSource = .ok weightSource ∧
      eval weightProvider [] weightSource = .value (.num 1) ∧
        eval weightProvider [] (regroup weightSource) = .fail ⟨.missingCell, 1⟩ := by
  simp [weightSource, regroup, simplify, simplifyList, applyLocal, rewriteBinder, deadVars, collect,
    eval, sumRows, evalChildren, evalProduct, productStep, productFinish, productStart,
    weightProvider, weightCell, weightSupport, Assign.get, bindVars, List.zip, Scalar.mul, Scalar.add,
    Scalar.isZero]

/- A provider that answers each binder and refuses the joint list. Merging the binders
   changes which scope is requested. -/

def nestedSource : Expr :=
  .sum 1 [0] (.sum 2 [1] (.factor 3 0 [0, 1]))

def mergedSource : Expr :=
  .sum 1 [0, 1] (.factor 3 0 [0, 1])

def nestedCell : Cell → Assign → CellResult
  | _, _ => .val (.num 4)

def nestedSupport : List Var → Except Var (List (List Int))
  | [] => .ok [[]]
  | [0] => .ok [[0]]
  | [1] => .ok [[7]]
  | _ => .error 9

def nestedProvider : Provider where
  cell := nestedCell
  support := nestedSupport
  outcome := fun _ _ => some 0
  emptySupport := rfl

theorem merging_binders_changes_the_provider_call :
    simplify nestedSource = .ok nestedSource ∧
      eval nestedProvider [] nestedSource = .value (.num 4) ∧
        eval nestedProvider [] mergedSource = .fail ⟨.emptySupport 9, 1⟩ := by
  simp [nestedSource, mergedSource, simplify, simplifyList, applyLocal, rewriteBinder, deadVars,
    collect, eval, sumRows, evalChildren, evalProduct, productStep, productFinish, productStart,
    nestedProvider, nestedCell, nestedSupport, Assign.get, bindVars, List.zip, Scalar.mul,
    Scalar.add, Scalar.isZero]

/- Dropping a binder that does not occur in the body multiplies by nothing instead of by
   the size of that scope. The walk refuses it. -/

def deadSource : Expr :=
  .sum 0 [1] (.factor 2 0 [0])

def deadCell : Cell → Assign → CellResult
  | _, _ => .val (.num 1)

def deadSupport : List Var → Except Var (List (List Int))
  | [] => .ok [[]]
  | [1] => .ok [[0], [1]]
  | _ => .error 0

def deadProvider : Provider where
  cell := deadCell
  support := deadSupport
  outcome := fun _ _ => some 0
  emptySupport := rfl

theorem dead_binder_is_refused :
    simplify deadSource = .error ⟨.sum, [1]⟩ ∧
      eval deadProvider [] deadSource = .value (.num 2) ∧
        eval deadProvider [] (.factor 2 0 [0]) = .value (.num 1) := by
  simp [deadSource, simplify, simplifyList, applyLocal, rewriteBinder, deadVars, collect, eval,
    sumRows, evalChildren, evalProduct, productStep, productFinish, productStart, deadProvider,
    deadCell, deadSupport, Assign.get, bindVars, List.zip, Scalar.mul, Scalar.add, Scalar.isZero]

end Antecedent.Compiler.Expression
