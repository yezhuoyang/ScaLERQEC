import LogicalQ.Counter
import LogicalQ.SameCircuit
import LogicalQ.DecisionPaths
/-!
# A program with decisions, and the same beside its noise

A program with a counter is a tree: operations, a decision about the results so far, and two ways on.  `Counted.way` makes this tree, and `Counted.Is` compares it with a program of
`Decisions.lean`, whose operations have their time steps and their noise: the same operations on every qubit in the same order, the same measurements in the same order, the same
decisions, and the same counter.  This page has to be read.

A decision about a result that is known, as the first one of `again ← 1; while again: …`, is made here.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Factor)
open Noise (Deciding Straight allOps)
variable {n : ℕ}

/-- A sum of results as a function of what is measured, where the measurement `i` has the place `z + i`.  `none`: a result in it is not known, and no measurement of the program. -/
def aboutSum (z m : ℕ) : List Result → Option ((ℕ → Bool) → Bool)
  | [] => some fun _ => false
  | r :: s => if m.testBit s.length then (aboutSum z m s).bind fun f => match r with
      | .value b => some fun x => b ^^ f x
      | .number i => some fun x => x (z + i) ^^ f x
      | .hidden => none
    else aboutSum z m s

/-- The same for a condition. -/
def Cond.about (z : ℕ) (s : List Result) : Cond → Option ((ℕ → Bool) → Bool)
  | .sum m => aboutSum z m s
  | .back k => match s[k]? with
    | some (.value b) => some fun _ => b
    | some (.number i) => some fun x => x (z + i)
    | _ => none
  | .not e => (e.about z s).map fun f x => !f x
  | .and e f => (e.about z s).bind fun a => (f.about z s).map fun b x => a x && b x
  | .or e f => (e.about z s).bind fun a => (f.about z s).map fun b x => a x || b x
  | .xor e f => (e.about z s).bind fun a => (f.about z s).map fun b x => a x ^^ b x

/-- A program as a tree: operations and what the counter gets, then the end, or a decision and two ways on. -/
inductive Way
  | ends (ops : List Op) (adds : ℕ)
  | decide (ops : List Op) (adds : ℕ) (e : (ℕ → Bool) → Bool) (yes no : Way)

/-- First these operations. -/
def Way.after (ops : List Op) (adds : ℕ) : Way → Way
  | .ends l k => .ends (ops ++ l) (adds + k)
  | .decide l k e yes no => .decide (ops ++ l) (adds + k) e yes no

/-- The tree of a program that begins with the results `s` after `k` measurements.  `next` is the rest of the program.  As in `Circuit.ops`, the way of a decision that has fewer results
gets zeros. -/
def Counted.way (z : ℕ) : Counted n → List Result → ℕ → (List Result → ℕ → Option Way) → Option Way
  | .run c, s, k, next => (c.ops s k).bind fun x => (next x.2.1 x.2.2).map (·.after x.1 0)
  | .add j, s, k, next => (next s k).map (·.after [] j)
  | .seq a b, s, k, next => a.way z s k fun s k => b.way z s k next
  | .ite e a b, s, k, next =>
    let zeros := fun size s => List.replicate (max a.plain.size b.plain.size - size) (Result.value false) ++ s
    let yes := a.way z s k fun s k => next (zeros a.plain.size s) k
    let no := b.way z s k fun s k => next (zeros b.plain.size s) k
    match e.known s with
    | some b => if b then yes else no
    | none => (e.about z s).bind fun e => yes.bind fun yes => no.map fun no => .decide [] 0 e yes no

/-- The same operations, the same counter and the same decisions -/
def Way.Same (n : ℕ) : Way → Deciding → Prop
  | .ends ops k, .ends a => sameOps n ops (allOps a.does) = true ∧ k = a.adds
  | .decide ops k e yes no, .decide a e' yes' no' => (sameOps n ops (allOps a.does) = true ∧ k = a.adds) ∧ (∀ r, e r = e' r) ∧ yes.Same n yes' ∧ no.Same n no'
  | _, _ => False

/-- **`r` is the program `c`**, with time steps and noise.  At the beginning `z` values are known. -/
def Counted.Is (c : Counted n) (z : ℕ) (r : Deciding) : Prop := ∃ w, c.way z [] 0 (fun _ _ => some (.ends [] 0)) = some w ∧ w.Same n r

/-- `while again max most { turn }`, where the turn number `j` is `turn j`, and `again j` is the condition after it.  Before the first turn `again` is 1. -/
def Counted.turns (turn : ℕ → Counted n) (again : ℕ → Cond) : (j left : ℕ) → Counted n
  | j, 0 => turn j
  | j, left + 1 => .seq (turn j) (.ite (again j) (turns turn again (j + 1) left) (.run .skip))

end LogicalQ
