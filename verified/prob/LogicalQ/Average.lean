import LogicalQ.DecisionLines
import LogicalQ.Experiment
/-!
# The text of an assertion about a mean

    theorem PairRounds (p : ℝ)
    0 ≤ p ≤ 1, let u ≔ 2·p·(1 − p)
    { any state }
    { 𝔼[ rounds ] = 1 + u + u² }
    rounds ← Pair(q)
      q : 𝒬^2
      rounds counts the turns, at most 3: then the loop ends, also with again = 1
    FlipPrepared(p)

`Average` is this text as a tree.  `Average.Holds` is what it means, and `Average.text` prints it.  Lean compares the printed text with the one that people get.
`Average.fact` and `Average.line` do the same for a line of the derivation.  This page has to be read.
-/
namespace LogicalQ
open Noise (Sign Rate Values While LoopFact Setting)
variable {n : ℕ}

/-- `q` with `e` in the place of the name `x` -/
def Noise.Rate.replace (q : Rate) (x : String) (e : Rate) : Rate := match q with
  | .num a d => .num a d
  | .name y => if y = x then e else .name y
  | .entry t qs => .entry t qs
  | .neg a => .neg (a.replace x e)
  | .add a b => .add (a.replace x e) (b.replace x e)
  | .sub a b => .sub (a.replace x e) (b.replace x e)
  | .mul a b => .mul (a.replace x e) (b.replace x e)
  | .div a b => .div (a.replace x e) (b.replace x e)
  | .pow a b => .pow (a.replace x e) (b.replace x e)
  | .sqrt a => .sqrt (a.replace x e)
  | .exp a => .exp (a.replace x e)
  | .max a b => .max (a.replace x e) (b.replace x e)
  | .min a b => .min (a.replace x e) (b.replace x e)
  | .same a => .same (a.replace x e)

/-- An assertion about the mean of a counter, for a program that is one loop beside noise. -/
structure Average (n : ℕ) where
  name : String
  numbers : List String := []
  range : List (List Rate) := []
  /-- `let u ≔ 2·p·(1 − p)`: a later one can use the names before it. -/
  lets : List (String × Rate) := []
  /-- `𝔼[ rounds ] = q`, `≤ q`, `≥ q` -/
  ends : List (Sign × Rate)
  /-- the names of the counter, of the condition, of the program and of its block of qubits -/
  counter : String := "rounds"
  again : String := "again"
  calls : String
  block : String := "q"
  program : Counted n
  /-- the same program with its time steps, and what stands beside it -/
  loop : While
  beside : Setting

namespace Average
variable (e : Average n)

/-- With what the names of `let` stand for. -/
def whole (q : Rate) : Rate := e.lets.foldr (fun x q => q.replace x.1 x.2) q
/-- The parameters have values in their range. -/
def InRange (V : Values) : Prop := ∀ r ∈ e.range, (r.map (·.at V)).Pairwise (· ≤ ·)

/-- **What the assertion means.**  The mean of the counter is as the text says, for all values of the parameters in the range and for every state at the beginning.  `While.Mean` also says
that the loop beside its noise is the program, and that each qubit that rests has its noise. -/
def Holds : Prop := e.ends ≠ [] ∧ ∀ b ∈ e.ends, e.loop.Mean e.program e.beside e.InRange b.1 (e.whole b.2).at

/-- **What a line of the derivation means.** -/
def fact : LoopFact → LoopFact
  | .still k s q => .still k s (e.whole q)
  | .split => .split
  | .mean s q => .mean s (e.whole q)

/-- From the last lines to the assertion. -/
theorem holds (some : e.ends ≠ []) (qubits : e.beside.qubits = n) (resting : e.beside.resting = List.range n) (program : e.program.Is e.beside.start.length e.loop.program)
    (last : ∀ V, e.beside.noise.InRange V → e.InRange V → ∀ b ∈ e.ends, (e.fact (.mean b.1 b.2)).Holds e.beside e.loop V) : e.Holds :=
  ⟨some, fun b hb => .of qubits resting program fun V h h' => last V h h' b hb⟩

/-! ## The text -/

/-- `ℙ[ again = 1 after turn 1 ]`, or `ℙ[ ∀ t ∈ {1..2}, again = 1 after turn t ]` -/
def still : ℕ → String
  | 0 => s!"ℙ[ {e.again} = 1 after turn 1 ]"
  | k + 1 => s!"ℙ[ ∀ t ∈ \{1..{k + 2}}, {e.again} = 1 after turn t ]"
/-- `𝔼[ rounds ]` -/
def asks : String := s!"𝔼[ {e.counter} ]"

/-- **A line of the derivation.** -/
def line : LoopFact → String
  | .still k s q => Experiment.endsOf (e.still k) [(s, q)]
  | .split => match e.loop.most - 1 with
    | 0 => s!"{e.asks} = 1"
    | 1 => s!"{e.asks} = 1 + {e.still 0}"
    | 2 => s!"{e.asks} = 1 + {e.still 0} + {e.still 1}"
    | m => s!"{e.asks} = 1 + ∑ k ∈ \{1..{m}}, ℙ[ ∀ t ∈ \{1..k}, {e.again} = 1 after turn t ]"
  | .mean s q => Experiment.endsOf e.asks [(s, q)]

/-- The names of `let` are new ones, and each one is there once. -/
def fresh : Bool := (e.numbers ++ e.beside.noise.parameters.flatMap (·.1) ++ e.lets.map (·.1)).eraseDups.length = (e.numbers ++ e.lets.map (·.1)).length

/-- **The assertion that people read.** -/
def text : List String := [
  " ".intercalate (s!"theorem {e.name}" :: e.numbers.map (s!"({·} : ℝ)")),
  comma ((e.range.map fun r => " ≤ ".intercalate (r.map (·.text))) ++ e.lets.map fun x => if e.fresh then s!"let {x.1} ≔ {x.2.text}" else "?"),
  if e.beside.start.all (·.1 = []) then "{ any state }" else "?",
  "{ " ++ Experiment.endsOf e.asks e.ends ++ " }",
  s!"{e.counter} ← {e.calls}({e.block})",
  s!"  {e.block} : 𝒬^{n}",
  if e.loop.turn.adds = 1 then s!"  {e.counter} counts the turns, at most {e.loop.most}: then the loop ends, also with {e.again} = 1" else "  ?",
  s!"{e.beside.noise.name}{Noise.given (e.beside.noise.parameters.flatMap (·.1))}"]
end Average
end LogicalQ
