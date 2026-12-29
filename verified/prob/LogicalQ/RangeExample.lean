import LogicalQ.KeptShots
/-!
# A range that the noise model does not allow

`noise Flip (p : ℝ) ⊨ p ≤ 1/2`, and an assertion with `0 ≤ p ≤ 1`: then nothing holds, whatever the probabilities are.  `Experiment.allowed` compares the two ranges.
-/
set_option linter.dupNamespace false
namespace LogicalQ.RangeExample
open Noise

/-- Each qubit is flipped with the probability `p`, and the model is for these `p`. -/
def flip (promises : List Noise.Promise) : Model := { SameNoise.flip false with promises }
/-- `{ q : Rep3, Z̄(q) = 1 } q, d ← Wait(q) ∥ Flip(p) { ℙ[ Z̄(q) ≠ 1 ] ≤ 1 }` for `0 ≤ p ≤ most` -/
def asks (promises : List Noise.Promise) (most : Rate) : Experiment 3 :=
  { KeptShots.assertion with name := "Beyond", range := [[.num 0 0, .name "p", most]], ends := [(.le, .num 1 0)], noise := flip promises, whose := .own }

def half : List Noise.Promise := [.range (.name "p") (.div (.num 1 0) (.num 2 0))]
example : (asks half (.div (.num 1 0) (.num 2 0))).allowed = true := by decide +kernel
example : (asks half (.div (.num 1 0) (.num 4 0))).allowed = true := by decide +kernel

/-- `0 ≤ p ≤ 1`, and the model is for `p ≤ 1/2` -/
def beyond : Experiment 3 := asks half (.num 1 0)
#guard beyond.text.take 2 = ["theorem Beyond (p : ℝ)", "0 ≤ p ≤ 1"]
theorem not_beyond : ¬beyond.Holds := fun ⟨_, _, _, _, same, _⟩ => by
  have : beyond.allowed = false := by decide +kernel
  simp [Experiment.same, this] at same

-- The text has to say `0 ≤ p`, too, and a model can have a lower end.
example : ({ beyond with range := [[.name "p", .div (.num 1 0) (.num 2 0)]] } : Experiment 3).allowed = false := by decide +kernel
example : (asks [.range (.div (.num 1 0) (.num 10 0)) (.name "p")] (.div (.num 1 0) (.num 2 0))).allowed = false := by decide +kernel
-- One value, `p = 1/10`
example : ({ beyond with range := [[.div (.num 1 0) (.num 10 0), .name "p", .div (.num 1 0) (.num 10 0)]] } : Experiment 3).allowed = true := by decide +kernel

/-! ## What `allowed` does not see

A model without a range has no proof that its numbers are probabilities.  It is not refused here.  For p = 2 it means no error at all, so an assertion with `p ≤ 2` says something about a
circuit without noise.  The proofs of `Steps.lean` ask for p up to `Found.most`, where all numbers are probabilities, and Python writes no proof for such a range. -/

example : (asks [] (.num 2 0)).allowed = true := by decide +kernel
/-- No error happens with the "probability" 2. -/
theorem nothing : (⟨[([.error .there .X 0], 2)], 1⟩ : Choice).law = PMF.pure [] := by
  unfold Choice.law
  rw [dif_neg]
  simp only [Choice.Valid, Choice.sum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  norm_num
end LogicalQ.RangeExample
