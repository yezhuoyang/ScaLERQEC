import LogicalQ.AverageCalls
/-!
# The text of an assertion about a mean, for a program that repeats a call

    theorem Strong5Rounds (p : ℝ)
    p = 1/100
    { q : Color(5), any state of the code }
    { 4.9657 ≤ 𝔼[ rounds ] ≤ 4.9661 }
    rounds ← AdaptiveStrong(q)
      repeat q, s[r] ← ShorRound(q) for r = 0, 1, …
      until δ ∈ {00, 011, 100, 110}, at most 5 times
      δ ≔ (s[0] ≠ s[1], s[1] ≠ s[2], …)
      rounds counts the calls of ShorRound
      ShorRound(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..17}
    CatGates(p, data)

`RepeatCalls` is this text as a tree.  `RepeatCalls.Holds` is what it means, and `RepeatCalls.text` prints it.  The parts that it has in common with `AverageCalls` come from there.
This page has to be read.
-/
namespace LogicalQ
open Noise (Sign Rate Values Straight Deciding Start While)
variable {m : ℕ}

/-- **When the loop ends**, apart from its limit -/
inductive Until
  /-- the last `t + 1` results are the same: `s[r − t] = … = s[r]` -/
  | equal (t : ℕ)
  /-- `δ` is one of these words.  It says which results are not the same: `δ = (s[0] ≠ s[1], s[1] ≠ s[2], …)`, and with `zero` the comparison `s[0] ≠ 0` comes first. -/
  | words (zero : Bool) (l : List (List Bool))

/-- Does the loop end here?  `z` says which results are the same: first `s[0] = 0`, then `s[0] = s[1]`, and so on. -/
def Until.ends : Until → List Bool → Bool
  | .equal t, z => Nat.ble (t + 1) z.length && (z.drop (z.length - t)).all id
  | .words zero l, z => l.contains ((if zero then z else z.tail).map not)

/-- Are the results of the call `r` those of the call before it?  For `r = 0`: are they 0?  Before the first call there are `z` values, and `reads` says how many measurements a call has, and which of them each bit
is the XOR of. -/
def Until.same (z : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ) (x : ℕ → Bool) : Bool := !AverageCalls.differ z reads r (if r = 0 then none else some (r - 1)) x
/-- The condition after the call `r`: go on. -/
def Until.again (u : Until) (z : ℕ) (reads : ℕ × List (List ℕ)) (r : ℕ) (x : ℕ → Bool) : Bool := !u.ends ((List.range (r + 1)).map fun i => same z reads i x)

/-- An assertion about the mean number of calls, for a program that calls another one again and again, beside noise. -/
structure RepeatCalls (m : ℕ) where
  /-- one call, with all names.  Its `tree` and its `program` are not used. -/
  call : AverageCalls m m
  /-- `a₁ ≔ (1 − p)⁸⁴·(1 + …)`: names for long parts of the ends -/
  lets : List (String × Rate) := []
  rule : Until
  most : ℕ

namespace RepeatCalls
variable (e : RepeatCalls m)

/-- With what the names stand for -/
def whole (q : Rate) : Rate := e.lets.foldr (fun x q => q.replace x.1 x.2) q
/-- The loop beside its noise, if this is one turn.  A turn uses the same qubits as the one before: each call prepares them again. -/
def loop (turn : Straight) (z : ℕ) (reads : ℕ × List (List ℕ)) : While := ⟨turn, e.rule.again z reads, e.most⟩

/-- **What the assertion means.**  Each turn is a call, and what is called keeps its promises.  The noise model allows all values of the parameters in the range.  For all of them, and for every state in which the checks of the block
are 1, the mean of the counter is as the text says. -/
def Holds : Prop := e.call.right = true ∧ e.call.body.Meets e.call.spec ∧ (∀ V, e.call.InRange V → e.call.noise.InRange V) ∧ e.call.ends ≠ [] ∧
  ∃ turn start reads, e.call.turns = [turn] ∧ e.call.one.start [] = some start ∧ e.call.reads = some reads ∧
    ∀ V, e.call.InRange V → ∀ ψ, start.Of m ψ → ∀ b ∈ e.call.ends, b.1.Holds ((e.loop turn start.length reads).rounds ⟨e.call.noise, List.range m, m, start⟩ V ψ) ((e.whole b.2).at V)

/-! ## The text -/

/-- `011` -/
def word (l : List Bool) : String := String.join (l.map fun b => if b then "1" else "0")
/-- When the loop ends -/
def ruleText : List String :=
  let s := e.call.results
  let r (k : ℕ) : String := if k = 0 then s!"{s}[r]" else s!"{s}[r − {k}]"
  match e.rule with
  | .equal t => [s!"until {" = ".intercalate ((List.range (t + 1)).reverse.map r)}, at most {e.most} times"]
  | .words zero l => [s!"until δ ∈ \{{comma (l.map word)}}, at most {e.most} times", s!"δ ≔ ({if zero then s!"{s}[0] ≠ 0, {s}[0] ≠ {s}[1]" else s!"{s}[0] ≠ {s}[1], {s}[1] ≠ {s}[2]"}, …)"]
/-- **The assertion that people read.** -/
def text : List String := e.call.one.text.take 2 ++ [s!"\{ {comma (e.call.one.inputs.map Experiment.kind)}, any state of the code }", "{ " ++ Experiment.endsOf e.call.asks e.call.ends ++ " }"] ++ e.lets.map (fun x => s!"  {x.1} ≔ {x.2.text}") ++
  [s!"{e.call.counter} ← {e.call.calls}({e.call.block})", s!"  repeat {e.call.block}, {e.call.results}[r] ← {e.call.round}({e.call.block}) for r = 0, 1, …"] ++ e.ruleText.map ("  " ++ ·) ++
  [s!"  {e.call.counter} counts the calls of {e.call.round}", s!"  {e.call.round}({e.call.block}) : ({e.call.block}, {e.call.results}) ⊨ {comma (AverageCalls.ranged (e.call.body.says e.call.spec))}", e.call.one.noiseText] ++ e.call.one.sets
end RepeatCalls
end LogicalQ
