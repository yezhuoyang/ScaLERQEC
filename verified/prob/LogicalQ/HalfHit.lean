import LogicalQ.RoundCases
import Mathlib.Data.Nat.Choose.Central
import Mathlib.Analysis.SpecialFunctions.Pow.Real
/-!
# How likely is it that half of a set happens?

For a set with `2h - 1` or `2h` errors, each with the probability `p`, `half p` is `(2h - 1 choose h)·p^h`.  It does not grow with the size if `4p ≤ 1`, so the sums of
`RoundSets.lean` may be used for it.
-/
namespace LogicalQ.Layers
open Finset

/-- `(2h - 1 choose h)·p^h`, for `N = 2h - 1` and for `N = 2h` errors. -/
noncomputable def half (p : ℝ) (N : ℕ) : ℝ := (2 * ((N + 1) / 2) - 1).choose ((N + 1) / 2) * p ^ ((N + 1) / 2)

theorem half_pos {p : ℝ} (h : 0 ≤ p) (N : ℕ) : 0 ≤ half p N := by rw [half]; positivity

theorem choose_step (h : ℕ) : (2 * (h + 1) - 1).choose (h + 1) ≤ 4 * (2 * h - 1).choose h := by
  cases h with
  | zero => decide
  | succ h =>
    have e1 : (2 * (h + 1 + 1) - 1).choose (h + 1 + 1) = (2 * h + 2).choose (h + 1) + (2 * h + 2).choose (h + 2) := by
      rw [show 2 * (h + 1 + 1) - 1 = 2 * h + 2 + 1 by omega]; exact Nat.choose_succ_succ _ _
    have e2 : (2 * h + 2).choose (h + 1) = (2 * h + 1).choose h + (2 * h + 1).choose (h + 1) := Nat.choose_succ_succ _ _
    have e3 : (2 * h + 1).choose h = (2 * h + 1).choose (h + 1) := (Nat.choose_symm_half h).symm
    have le : (2 * h + 2).choose (h + 2) ≤ (2 * h + 2).choose (h + 1) := by
      have := Nat.choose_le_middle (h + 2) (2 * h + 2)
      rwa [show (2 * h + 2) / 2 = h + 1 by omega] at this
    rw [show 2 * (h + 1) - 1 = 2 * h + 1 by omega]
    omega

/-- It does not grow. -/
theorem half_down {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) : Antitone (half p) := by
  refine antitone_nat_of_succ_le fun N => ?_
  rcases Nat.even_or_odd N with ⟨k, rfl⟩ | ⟨k, rfl⟩
  · rw [half, half, show (k + k + 1 + 1) / 2 = k + 1 by omega, show (k + k + 1) / 2 = k by omega]
    have step : ((2 * (k + 1) - 1).choose (k + 1) : ℝ) ≤ 4 * (2 * k - 1).choose k := by exact_mod_cast choose_step k
    have c : (0 : ℝ) ≤ (2 * k - 1).choose k := by positivity
    have q : 0 ≤ p ^ k := by positivity
    calc ((2 * (k + 1) - 1).choose (k + 1) : ℝ) * p ^ (k + 1) ≤ 4 * (2 * k - 1).choose k * p ^ (k + 1) := mul_le_mul_of_nonneg_right step (by positivity)
      _ = (4 * p) * ((2 * k - 1).choose k * p ^ k) := by ring
      _ ≤ 1 * ((2 * k - 1).choose k * p ^ k) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
      _ = _ := one_mul _
  · rw [half, half, show (2 * k + 1 + 1 + 1) / 2 = k + 1 by omega, show (2 * k + 1 + 1) / 2 = k + 1 by omega]
end LogicalQ.Layers
