import LogicalQ.Experiment
import DecoderProof.ByColor
/-!
# Assertions for every decoder for color codes that keeps the same promise

A matching decoder for a color code does not say which one of several lightest sets it takes.  So an assertion here is about the decoder that it names **and about
every other one with this promise** (`Colored.About`):

    c ← D(d), for ColorMatching and every other decoder D with
      c = L(V[a]) for a color a with the least weight(V[a]) of the three colors
      V[a] ≔ a lightest set of errors with ∂V[a] = d and V[a] without a = E[a]
      E[a] ≔ a lightest set of parts e without a of errors e, with ∂E[a] = d without a
      V without a ≔ ⊕ {e without a | e ∈ V}: equal parts cancel in pairs, and empty ones do not count
      d without a, e without a ≔ the bits of d, or those that the error e flips, but not those of the color a; d[i] has the color i mod 3
      an error e with the probability P under Flip(p) weighs round(64·ln((1 − P)/P)); so does a part, if an odd number of errors with it has the probability P

`DecoderProof.ByColor` says the same in Lean.  This file says where the errors and the weights come from: they are those of the program with its noise.
`Experiment.HoldsForColors` is the meaning of the whole assertion, and `Experiment.textForColors` prints it.
-/
namespace LogicalQ
open DecoderProof (Graph)
open Noise
variable {n : ℕ}

/-- **What stands below a decoder for color codes.**  `errors` has each error once, with its weight, and `split` says which one happens: at the place number `i`, the
outcome number `j` is the one with the bit of `split[i][j]`, or none.  `pairs a` is the same for what is left of the errors without the color `a`. -/
structure Colored where
  scale : ℕ
  errors : Graph × List (List ℕ)
  pairs : ℕ → Graph × List (List ℕ)

namespace Colored
variable (w : Colored)
/-- The same with the weights of `Weighs`: they are `round(scale·ln((1 − P)/P))`. -/
def weighs (g : Graph × List (List ℕ)) : Weighs := ⟨g.1, g.2, .lightest w.scale⟩
/-- The errors and what is left of them, for a decoder that gets `D` bits -/
def rule (D : ℕ) : DecoderProof.ByColor := ⟨D, w.errors.1, fun a => (w.pairs a).1⟩
/-- The errors of the circuit without their bits of the color `a` -/
def cut (D a : ℕ) (T : List Fault) : List Fault := T.map fun f => { f with sets := f.sets.map fun x => ((w.rule D).without a x.1, x.2) }
/-- Each outcome is one of `g` or flips nothing, each one of `g` is an outcome, and no two of them flip the same. -/
def Single (g : Graph × List (List ℕ)) : Prop := (∀ r ∈ g.2, ∀ m ∈ r, m = 0 ∨ ∃ i < g.1.length, m = 2 ^ i) ∧ (∀ i < g.1.length, ∃ r ∈ g.2, 2 ^ i ∈ r) ∧
  (g.1.map fun e => (e.dets, e.obs)).Nodup
/-- **The decoder keeps the promise**, for all `d` of `D` bits. -/
def About (D : ℕ) (decoder : ℕ → Option ℕ) : Prop := ∀ d < 2 ^ D, ∃ c, decoder d = some c ∧ (w.rule D).Answer d c
/-- What the text says about the decoder `own` and about the weights, for the errors `T` of the circuit -/
def Right (V : Values) (T : List Fault) (D : ℕ) (own : ℕ → Option ℕ) : Prop :=
  (Single w.errors ∧ (w.weighs w.errors).Whole T D ∧ (w.weighs w.errors).Rounded V T w.scale) ∧
  (∀ a < 3, Single (w.pairs a) ∧ (w.weighs (w.pairs a)).Whole (w.cut D a T) D ∧ (w.weighs (w.pairs a)).Rounded V (w.cut D a T) w.scale) ∧
  w.About D own
end Colored

namespace Experiment
variable (e : Experiment n) (w : Colored)

/-- **What the assertion means**: as `Experiment.Holds`, but the ends hold for every decoder with this promise, and the one that the text names is one of them. -/
def HoldsForColors : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧
      w.Right (e.noise.values V) T asked.bits.length e.decoder.decoder ∧
      ∀ decoder, w.About asked.bits.length decoder → ∀ b ∈ e.ends,
        e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) b.1 (b.2.at V)

/-- **The assertion that people read.** -/
def textForColors : List String := match e.whose with
  | .own => e.text.dropLast ++ [s!"{e.answer.1} ← D({e.gets}), for {e.decoded} and every other decoder D with",
      s!"  {e.answer.1} = L(V[a]) for a color a with the least weight(V[a]) of the three colors",
      s!"  V[a] ≔ a lightest set of errors with ∂V[a] = {e.gets} and V[a] without a = E[a]",
      s!"  E[a] ≔ a lightest set of parts e without a of errors e, with ∂E[a] = {e.gets} without a",
      s!"  V without a ≔ ⊕ \{e without a | e ∈ V}: equal parts cancel in pairs, and empty ones do not count",
      s!"  {e.gets} without a, e without a ≔ the bits of {e.gets}, or those that the error e flips, but not those of the color a; {e.gets}[i] has the color i mod 3",
      s!"  an error e with the probability P under {e.noiseText} weighs round({w.scale}·ln((1 − P)/P)); so does a part, if an odd number of errors with it has the probability P"]
  | _ => ["?"]
end Experiment
end LogicalQ
