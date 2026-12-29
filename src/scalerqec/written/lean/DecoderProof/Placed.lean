import DecoderProof.Named
/-!
# Names in registers and in the memory

A `Plan` says where a program with names has its data: a place for each variable, which is a register or a cell of the memory, and what
the cells at the start of the memory are for.  `Cmd.code` is the program in DecoderIR.  A program outside of Lean chooses the plan, and
two functions check it: `Cmd.ranged` that every place in an array exists, and `Cmd.need` that no variable is lost because another one has
the same place.

`simulate`: if both say yes, then `wlp` with names gives `wlp` in DecoderIR.
-/
namespace DecoderProof.IR.Named

/-! ## Plans -/

/-- What a cell at the start of the memory is for. -/
inductive Key where
  /-- How many turns the loops may take together. -/
  | turns
  /-- The high word of this number.  The low one is in the cell `turns`. -/
  | high
  /-- How many words the memory has. -/
  | total
  /-- Where the syndrome begins. -/
  | syndrome
  | size (e : Size)
  /-- A variable that has no register. -/
  | variable (x : Nat)
  /-- Where an array begins. -/
  | array (a : Nat)
  | weight | flips
  | list (near : Bool)
deriving DecidableEq, Repr

/-- The key of an array.  Number 0 is the syndrome. -/
def Key.of : Nat → Key
  | 0 => .syndrome
  | a + 1 => .array a

structure Plan where
  keys : List Key
  /-- For each array whether these are bits, and how many.  The syndrome is the first one. -/
  arrays : List (Bool × Size)
  /-- For each variable where it is. -/
  places : List Exp

namespace Plan
variable (M : Plan)

/-- The address of a cell. -/
def cell (k : Key) : Nat := M.keys.idxOf k
def place (x : Nat) : Exp := M.places.getD x (.var 0)

/-- A register, or a cell for a variable. -/
def target : Exp → Bool
  | .var _ => true
  | .at (.num c) => match M.keys[c]? with
    | some (.variable _) => true
    | _ => false
  | _ => false

/-- A place that is none of those in `F`, and none of these variables is there. -/
def free (F : List Exp) (V : List Nat) (e : Exp) : Bool := M.target e && !F.contains e && V.all fun y => M.place y != e

def good : Bool := M.places.all M.target

end Plan

/-! ## The program in DecoderIR -/

/-- The word where the entry `i` of a table begins at the address in this cell. -/
def entry (c : Nat) (i : Exp) : Exp := .op .add (.at (.num c)) i

def Val.code (M : Plan) : Val → Exp
  | .num n => .num n
  | .var x => M.place x
  | .size e => .at (.num (M.cell (.size e)))
  | .weight i => .at (entry (M.cell .weight) (i.code M))
  | .flips i => .at (entry (M.cell .flips) (i.code M))
  | .word a i => .at (entry (M.cell (.of a)) (i.code M))
  | .bit a i => .op .and (.op .srl (.at (entry (M.cell (.of a)) (.op .srl (i.code M) (.num 5)))) (i.code M)) (.num 1)
  | .op o a b => .op o (a.code M) (b.code M)

/-- Give a place a value.  There is nothing to do if the value is there already. -/
def give (e v : Exp) : List Stmt := if v = e then [] else match e with
  | .var x => [.set x v]
  | .at a => [.store a v]
  | _ => []

/-- Statements one after the other. -/
def block : List Stmt → Stmt
  | [] => .skip
  | [p] => p
  | p :: q :: l => .seq p (block (q :: l))

def Cmd.code (M : Plan) : Cmd → List Stmt
  | .skip | .known _ | .ghost _ => []
  | .set x v => give (M.place x) (v.code M)
  | .word a i v => [.store (entry (M.cell (.of a)) (i.code M)) (v.code M)]
  | .bit y z a i v =>
    give (M.place y) (entry (M.cell (.of a)) (.op .srl (i.code M) (.num 5))) ++ give (M.place z) (.at (M.place y)) ++
      [.store (M.place y) (.op .xor (M.place z)
        (.op .sll (.op .and (.op .xor (.op .srl (M.place z) (i.code M)) (v.code M)) (.num 1)) (i.code M)))]
  | .seq p q => p.code M ++ q.code M
  | .ite c p q => [.ite (c.code M) (block (p.code M)) (block (q.code M))]
  | .loop c p => [.loop (c.code M) (block (p.code M))]
  | .each y z x near i p =>
    give (M.place y) (.at (entry (M.cell (.list near)) (i.code M))) ++
      give (M.place z) (.at (.op .add (entry (M.cell (.list near)) (i.code M)) (.num 1))) ++
      [.loop (.op .ltu (M.place y) (M.place z)) (block (give (M.place x) (.at (M.place y)) ++ p.code M ++
        give (M.place y) (.op .add (M.place y) (.num 1))))]
  | .check c => [.check (c.code M)]

/-- The program without its ghosts, and without the checks that are known to hold. -/
def Cmd.bare : Cmd → Cmd
  | .known _ | .ghost _ => .skip
  | .seq p q => .seq p.bare q.bare
  | .ite c p q => .ite c p.bare q.bare
  | .loop c p => .loop c p.bare
  | .each y z x near i p => .each y z x near i p.bare
  | p => p

/-- **Ghosts change nothing**: without them it is the same program in DecoderIR.  So it gives the same answers, in the same steps. -/
theorem Cmd.code_bare (M : Plan) (P : Cmd) : P.bare.code M = P.code M := by
  induction P with
  | seq p q hp hq => simp only [Cmd.bare, Cmd.code, hp, hq]
  | ite c p q hp hq => simp only [Cmd.bare, Cmd.code, hp, hq]
  | loop c p hp => simp only [Cmd.bare, Cmd.code, hp]
  | each y z x near i p hp => simp only [Cmd.bare, Cmd.code, hp]
  | _ => rfl

/-! ## Every place in an array exists -/

/-- The number of an entry is a variable or a constant. -/
inductive Index where
  | var (x : Nat)
  | num (n : Nat)
deriving DecidableEq, Repr

/-- Indexes that are known to be below a number of the graph. -/
abbrev Known := List (Index × Size)

def Val.index : Val → Option Index
  | .var x => some (.var x)
  | .num n => some (.num n)
  | _ => none

/-- What a condition says about indexes. -/
def Val.facts : Val → Known
  | .op .ltu a (.size e) => (a.index.map fun i => (i, e)).toList
  | .op .ltu a (.num n) => (a.index.map fun i => (i, .num n)).toList
  | .op .and a b => a.facts ++ b.facts
  | _ => []

/-- The value is known to be below this number. -/
def Val.under (K : Known) (e : Size) (v : Val) : Bool := match v.index with
  | some i => K.contains (i, e) || match i, e with
    | .num n, .num m => n < m
    | _, _ => false
  | none => false

/-- Is there an array of bits, or of words, with this number, and does the entry exist? -/
def Plan.has (M : Plan) (K : Known) (bits : Bool) (a : Nat) (i : Val) : Bool :=
  M.keys.contains (.of a) && match M.arrays[a]? with
    | some (b, e) => b == bits && i.under K e
    | none => false

def Val.inside (M : Plan) (K : Known) : Val → Bool
  | .num _ | .var _ => true
  | .size e => M.keys.contains (.size e)
  | .weight i => M.keys.contains .weight && i.inside M K && i.under K .edges
  | .flips i => M.keys.contains .flips && i.inside M K && i.under K .edges
  | .word a i => i.inside M K && M.has K false a i
  | .bit a i => i.inside M K && M.has K true a i
  | .op _ a b => a.inside M K && b.inside M K

/-- What is still known after a program that changes these names. -/
def without (K : Known) (l : List Name) : Known := K.filter fun f => match f.1 with
  | .var x => !l.contains (.var x)
  | .num _ => true

/-- Checks all places in arrays, and says what is known afterwards. -/
def Cmd.ranged (M : Plan) (K : Known) : Cmd → Option Known
  | .skip => some K
  | .set x v => if v.inside M K then some (without K [.var x]) else none
  | .word a i v => if i.inside M K && v.inside M K && M.has K false a i then some K else none
  | .bit _ _ a i v => if i.inside M K && v.inside M K && M.has K true a i then some K else none
  | .seq p q => (p.ranged M K).bind fun K => q.ranged M K
  | .ite c p q => if c.inside M K then (p.ranged M (c.facts ++ K)).bind fun K₁ => (q.ranged M K).bind fun K₂ =>
      some (K₁.filter fun f => K₂.contains f) else none
  | .loop c p =>
    let K₀ := without K p.writes
    if c.inside M K₀ then (p.ranged M (c.facts ++ K₀)).bind fun K₁ => if K₀.all fun f => K₁.contains f then some K₀ else none else none
  | .each _ _ x near i p =>
    let K₀ := without K (.var x :: p.writes)
    if M.keys.contains (.list near) && i.inside M K && i.under K (.rows near) then
      (p.ranged M ((.var x, .bound near) :: K₀)).bind fun K₁ => if K₀.all fun f => K₁.contains f then some K₀ else none else none
  | .check c => if c.inside M K then some (c.facts ++ K) else none
  | .known c => match c with
    | .op .ltu a (.size e) => if a.under K e then some K else none
    | .op .ltu a (.num n) => if a.under K (.num n) then some K else none
    | _ => none
  | .ghost p => match p with
    | .set x _ => some (without K [.var x])
    | .word a _ _ | .bit _ _ a _ _ => if M.arrays.length ≤ a then some K else none
    | _ => none

/-! ## No variable is lost -/

/-- What is in one of the lists. -/
def join (l l' : List Nat) : List Nat := l ++ l'.filter fun x => !l.contains x

instance : Union (List Nat) := ⟨join⟩

theorem mem_join {l l' : List Nat} {x : Nat} : x ∈ l ∪ l' ↔ x ∈ l ∨ x ∈ l' := by
  show x ∈ l ++ _ ↔ _
  rw [List.mem_append, List.mem_filter]
  by_cases h : x ∈ l <;> simp [h]

/-- The variables of a value. -/
def Val.vars : Val → List Nat
  | .num _ | .size _ => []
  | .var x => [x]
  | .weight i | .flips i | .word _ i | .bit _ i => i.vars
  | .op _ a b => a.vars ∪ b.vars

/-- The variables that are needed before a program, if those in `V` are needed after it.  Nothing is proved about it: for the loops `Cmd.need` checks what it says. -/
def Cmd.live : Cmd → List Nat → List Nat
  | .skip, V | .known _, V | .ghost _, V => V
  | .set x v, V => v.vars ∪ V.filter (· != x)
  | .word _ i v, V | .bit _ _ _ i v, V => i.vars ∪ v.vars ∪ V
  | .seq p q, V => p.live (q.live V)
  | .ite c p q, V => c.vars ∪ p.live V ∪ q.live V
  | .loop c p, V => c.vars ∪ V ∪ p.live (c.vars ∪ V)
  | .each _ _ x _ i p, V => i.vars ∪ V ∪ (p.live V).filter (· != x)
  | .check c, V => c.vars ∪ V

/-- The variables that are needed before a program, if those in `V` are needed after it.  The places in `F` must not change. -/
def Cmd.need (M : Plan) (F : List Exp) (V : List Nat) : Cmd → Option (List Nat)
  | .skip | .known _ => some V
  | .set x v => let V := V.filter (· != x)
    if M.free F V (M.place x) then some (v.vars ∪ V) else none
  | .word _ i v => some (i.vars ∪ v.vars ∪ V)
  | .bit y z _ i v => let U := i.vars ∪ v.vars ∪ V
    if M.free F U (M.place y) && M.free (M.place y :: F) U (M.place z) then some U else none
  | .seq p q => (q.need M F V).bind fun V => p.need M F V
  | .ite c p q => (p.need M F V).bind fun P => (q.need M F V).bind fun Q => some (c.vars ∪ P ∪ Q)
  | .loop c p => let U := c.vars ∪ V ∪ p.live (c.vars ∪ V)
    (p.need M F U).bind fun P => if P.all fun x => U.contains x then some U else none
  | .each y z x _ i p => let F' := M.place y :: M.place z :: F
    let U := V ∪ (p.live V).filter (· != x)
    (p.need M F' U).bind fun P =>
      if (P.all fun v => v == x || U.contains v) && !U.contains x && M.free F' U (M.place x) &&
        M.free F (i.vars ∪ U) (M.place y) && M.free (M.place y :: F) U (M.place z) then some (i.vars ∪ U) else none
  | .check c => some (c.vars ∪ V)
  | .ghost p => match p with
    | .set x _ => if V.contains x then none else some V
    | _ => some V

end DecoderProof.IR.Named
