import DecoderProof.Graph
/-!
# What is claimed

This file is the whole vocabulary of a certified logical error rate.  A certificate proves a theorem of the form

    theorem certified (D : Nat → Nat) (h : MinWeight graph D) : ler dem D ≤ hi

so a reader has to trust only the definitions below, the literals `dem`, `graph` and `hi`, and the Lean kernel.  Theorems
about noisy circuits use `Circuit.ler` instead, see `Circuit`; for small ones there is also a lower bound.
Syndromes and predictions are bit masks: detector `i` is bit `i`.
-/
namespace LerProof
open DecoderProof

/-- One independent error mechanism of a detector error model: `⟨p, [3, 7], [0]⟩` is Stim's `error(p / den) D3 D7 L0`,
where `den` belongs to the model. -/
structure Mech where
  p : Nat
  D : List Nat
  L : List Nat
deriving Repr, DecidableEq

/-- Detectors that the mechanism flips. -/
def Mech.dets (m : Mech) : Nat := DecoderProof.flips m.D

/-- Logical observables that the mechanism flips. -/
def Mech.obs (m : Mech) : Nat := DecoderProof.flips m.L

/-- A detector error model: independent mechanisms with a common denominator. -/
structure Dem where
  den : Nat
  mechs : List Mech
deriving Repr, DecidableEq

/-- Expected value of `f syndrome observables` when each mechanism occurs independently. -/
def expect (den : Nat) : List Mech → (Nat → Nat → Rat) → Rat
  | [], f => f 0 0
  | m :: ms, f =>
      (1 - (m.p : Rat) / den) * expect den ms f
        + (m.p : Rat) / den * expect den ms fun s l => f (s ^^^ m.dets) (l ^^^ m.obs)

/-- The logical error rate of the decoder `D`: the probability that the observables it predicts from the syndrome are
not the observables that were flipped. -/
def ler (M : Dem) (D : Nat → Nat) : Rat :=
  expect M.den M.mechs fun s l => if D s = l then 0 else 1

/-- `M'` has the same mechanisms as `M`, and none of them is more likely. -/
def Below (den' den : Nat) : List Mech → List Mech → Prop
  | [], [] => True
  | m' :: ms', m :: ms => (m'.dets = m.dets ∧ m'.obs = m.obs ∧ m'.p * den ≤ m.p * den') ∧ Below den' den ms' ms
  | _, _ => False

/-- The noise of `M'` is that of `M` or weaker: a claim for all such `M'` covers a whole range of error rates.  The decoder is
the same for all of them, with the weights for `M`. -/
def Dem.Below (M' M : Dem) : Prop := 0 < M'.den ∧ LerProof.Below M'.den M.den M'.mechs M.mechs

end LerProof
