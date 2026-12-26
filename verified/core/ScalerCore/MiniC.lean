/-!
# MiniC: the small C-like language in which the sampling kernels are written

The kernels that ScaLER ships are not hand-written C. They are terms of the language below,
proved correct in Lean against the semantics `Stmt.exec`, and printed to C by `ScalerCore.Print`.

Design rules, chosen so that the printed C means exactly what `exec` says:

* Every scalar is a `uint64_t`; arithmetic wraps modulo `2^64`, as in C.
* Every array is a separate `uint32_t[]` or `uint64_t[]` buffer (printed with `restrict`).
* Everything that would be undefined behaviour in C is *stuck* (`none`): an out-of-bounds access
  and a shift by 64 or more. A theorem `exec p s = some s'` therefore also proves that `p` has no
  undefined behaviour from `s`.
* Local variables start at 0 (the printer initialises them).
* A loop evaluates its bound once, runs the body for `i = 0, …, n-1`, and assigns the loop
  variable afresh at the start of every iteration.
-/

namespace ScalerCore.MiniC

/-- Element type of an array. -/
inductive Ty
  | u32
  | u64
  deriving DecidableEq, Repr

/-- What a value becomes when it is stored in an array of this type. -/
def Ty.trunc : Ty → UInt64 → UInt64
  | .u32, v => v &&& 0xffffffff
  | .u64, v => v

/-- Binary operators. `lt` is C's `<` on `uint64_t`, which yields 0 or 1. -/
inductive Op
  | add | sub | mul | xor | and | or | shl | shr | lt
  deriving DecidableEq, Repr

/-- Value of a binary operator; `none` is undefined behaviour in C. -/
def Op.eval : Op → UInt64 → UInt64 → Option UInt64
  | .add, a, b => some (a + b)
  | .sub, a, b => some (a - b)
  | .mul, a, b => some (a * b)
  | .xor, a, b => some (a ^^^ b)
  | .and, a, b => some (a &&& b)
  | .or,  a, b => some (a ||| b)
  | .shl, a, b => if b < 64 then some (a <<< b) else none
  | .shr, a, b => if b < 64 then some (a >>> b) else none
  | .lt,  a, b => some (if a < b then 1 else 0)

/-- Pure expressions over variables `V`. -/
inductive Exp (V : Type)
  | lit (n : UInt64)
  | var (x : V)
  | bin (o : Op) (a b : Exp V)
  deriving Repr

/-- Statements over scalar variables `V` and arrays `A`. -/
inductive Stmt (V A : Type)
  | skip
  | asgn (x : V) (e : Exp V)
  | load (x : V) (a : A) (i : Exp V)
  | store (a : A) (i : Exp V) (e : Exp V)
  | seq (s t : Stmt V A)
  | loop (i : V) (n : Exp V) (body : Stmt V A)
  deriving Repr

/-- Machine state: all scalars and all arrays. -/
structure State (V A : Type) where
  var : V → UInt64
  arr : A → Array UInt64

variable {V A : Type} [DecidableEq V] [DecidableEq A]

/-- Assign a scalar. -/
def State.set (s : State V A) (x : V) (v : UInt64) : State V A :=
  { s with var := fun y => if y = x then v else s.var y }

/-- Replace an array. -/
def State.setArr (s : State V A) (a : A) (b : Array UInt64) : State V A :=
  { s with arr := fun c => if c = a then b else s.arr c }

/-- Value of an expression. -/
def Exp.eval (σ : V → UInt64) : Exp V → Option UInt64
  | .lit n => some n
  | .var x => some (σ x)
  | .bin o a b => (a.eval σ).bind fun u => (b.eval σ).bind fun v => o.eval u v

/-- Run `f` for `i = 0, …, n-1`, assigning `i` before each iteration. -/
def iterate (f : State V A → Option (State V A)) (i : V) : Nat → State V A → Option (State V A)
  | 0, s => some s
  | n + 1, s => (iterate f i n s).bind fun s' => f (s'.set i (UInt64.ofNat n))

/-- Big-step semantics. `ty` gives the element type of each array. -/
def Stmt.exec (ty : A → Ty) : Stmt V A → State V A → Option (State V A)
  | .skip, s => some s
  | .asgn x e, s => (e.eval s.var).map fun v => s.set x v
  | .load x a i, s => (i.eval s.var).bind fun k =>
      if h : k.toNat < (s.arr a).size then some (s.set x (s.arr a)[k.toNat]) else none
  | .store a i e, s => (i.eval s.var).bind fun k => (e.eval s.var).bind fun v =>
      if h : k.toNat < (s.arr a).size then
        some (s.setArr a ((s.arr a).set k.toNat ((ty a).trunc v)))
      else none
  | .seq p q, s => (p.exec ty s).bind (q.exec ty)
  | .loop i n b, s => (n.eval s.var).bind fun m => iterate (b.exec ty) i m.toNat s

/-- Sequence a list of statements. -/
def block : List (Stmt V A) → Stmt V A
  | [] => .skip
  | [s] => s
  | s :: ss => .seq s (block ss)

/-!
## Running a program

`Stmt.exec` is made for proofs. Its states are functions, and every assignment puts another function around them, so that a program
that runs in Lean becomes slower with every step. Lean runs `Stmt.run` instead (`csimp`), which makes tables of the variables and
arrays of a loop before each iteration. The theorem says that the results are the same.
-/

def Exp.vars : Exp V → List V
  | .lit _ => []
  | .var x => [x]
  | .bin _ a b => a.vars ++ b.vars

def Stmt.vars : Stmt V A → List V
  | .skip => []
  | .asgn x e => x :: e.vars
  | .load x _ i => x :: i.vars
  | .store _ i e => i.vars ++ e.vars
  | .seq p q => p.vars ++ q.vars
  | .loop i n b => i :: (n.vars ++ b.vars)

def Stmt.arrs : Stmt V A → List A
  | .skip | .asgn _ _ => []
  | .load _ a _ | .store a _ _ => [a]
  | .seq p q => p.arrs ++ q.arrs
  | .loop _ _ b => b.arrs

/-- The function `f`, if `table` has some of its values. -/
def look {α β : Type} [DecidableEq α] (f : α → β) (table : List (α × β)) (x : α) : β :=
  match table.lookup x with
  | some y => y
  | none => f x

theorem look_eq {α β : Type} [DecidableEq α] (f : α → β) (xs : List α) : look f (xs.map fun x => (x, f x)) = f := by
  funext x
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    by_cases h : x = a
    · simp [look, h]
    · simpa [look, List.lookup, beq_eq_false_iff_ne.mpr h] using ih

/-- `Stmt.exec`, only faster. -/
def Stmt.run (ty : A → Ty) : Stmt V A → State V A → Option (State V A)
  | .seq p q, s => (p.run ty s).bind (q.run ty)
  | .loop i n b, s => (n.eval s.var).bind fun m =>
      let vars := b.vars.eraseDups
      let arrs := b.arrs.eraseDups
      iterate (fun s => b.run ty ⟨look s.var (vars.map fun x => (x, s.var x)), look s.arr (arrs.map fun a => (a, s.arr a))⟩)
        i m.toNat s
  | p, s => p.exec ty s

@[csimp] theorem Stmt.exec_eq_run : @Stmt.exec = @Stmt.run := by
  funext V A _ _ ty p
  induction p with
  | seq p q hp hq => funext s; simp [exec, run, hp, hq]
  | loop i n b h => funext s; simp [exec, run, look_eq, h]
  | _ => rfl

end ScalerCore.MiniC
