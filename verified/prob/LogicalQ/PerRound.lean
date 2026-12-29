import Mathlib.Analysis.SpecialFunctions.Pow.Real
/-!
# The unit of a paper: a rate for each round, and for any of some copies

A simulation tells the probability `P` that a memory of `r` rounds fails.  Papers print the rate for one round, and sometimes the one that any of `c` such memories fails:

    1 − ((1 + (1 − 2·P)^(1/r))/2)^c

This assumes that rounds and copies are independent, which is the choice of the paper and not a theorem.  The formula is increasing, so both ends of `P` give both ends of this number.
For `r = c = 1` it is `P`.
-/
namespace LogicalQ

/-- The rate for one round and `c` copies, from the probability `P` of a failure in `r` rounds -/
noncomputable def perRound (r c : ℕ) (P : ℝ) : ℝ := 1 - ((1 + (1 - 2 * P) ^ (1 / r : ℝ)) / 2) ^ c

/-- If `P` is between `low` and `high`, then the number of the paper is between `a` and `b`. -/
def PerRound (r c : ℕ) (low high a b : ℚ) : Prop := ∀ P : ℝ, low ≤ P → P ≤ high → a ≤ perRound r c P ∧ perRound r c P ≤ b

/-- **Both ends in the unit of the paper.**  `less` and `more` are ends of the rate for one round and one copy; the kernel compares only fractions. -/
theorem perRound_between {r c : ℕ} {low high less more a b : ℚ}
    (ok : (0 < r ∧ high ≤ 1 / 2 ∧ less ≤ 1 / 2 ∧ more ≤ 1 / 2) ∧ (1 - 2 * low ≤ (1 - 2 * less) ^ r ∧ (1 - 2 * more) ^ r ≤ 1 - 2 * high) ∧ a ≤ 1 - (1 - less) ^ c ∧ 1 - (1 - more) ^ c ≤ b) : PerRound r c low high a b := by
  intro P least most
  obtain ⟨⟨some, half, less_half, more_half⟩, ⟨down, up⟩, first, last⟩ := ok
  have cast {x y : ℚ} (h : x ≤ y) : (x : ℝ) ≤ y := Rat.cast_le.2 h
  replace half := cast half; replace less_half := cast less_half; replace more_half := cast more_half
  replace down := cast down; replace up := cast up; replace first := cast first; replace last := cast last
  push_cast at half less_half more_half down up first last
  have pos : (0 : ℝ) ≤ 1 - 2 * P := by linarith
  have ne : r ≠ 0 := some.ne'
  obtain ⟨t, t₀, root, is⟩ : ∃ t : ℝ, 0 ≤ t ∧ t ^ r = 1 - 2 * P ∧ (1 - 2 * P) ^ (1 / r : ℝ) = t :=
    ⟨_, Real.rpow_nonneg pos _, by rw [← Real.rpow_natCast, ← Real.rpow_mul pos, one_div, inv_mul_cancel₀ (by exact_mod_cast ne), Real.rpow_one], rfl⟩
  rw [perRound, is]
  have small : t ≤ 1 - 2 * less := le_of_pow_le_pow_left₀ ne (by linarith) (by rw [root]; linarith)
  have large : 1 - 2 * more ≤ t := le_of_pow_le_pow_left₀ ne t₀ (by rw [root]; linarith)
  have := pow_le_pow_left₀ (by linarith) (by linarith : (1 + t) / 2 ≤ 1 - less) c
  have := pow_le_pow_left₀ (by linarith) (by linarith : 1 - (more : ℝ) ≤ (1 + t) / 2) c
  exact ⟨by linarith, by linarith⟩

/-- For one round and one copy the unit is `P`. -/
theorem perRound_one (P : ℝ) : perRound 1 1 P = P := by simp only [perRound, Nat.cast_one, div_one, Real.rpow_one, pow_one]; ring
end LogicalQ
