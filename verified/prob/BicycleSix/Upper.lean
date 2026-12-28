import BicycleSix.Rounds
import LogicalQ.RoundPlaces
import LogicalQ.RoundCases
import LogicalQ.HalfHit
import Mathlib.Tactic.Linarith
/-!
# Six rounds of the bicycle code: the numbers of the upper end

`sum_half`: the sum of `(2h - 1 choose h)·p^h` over all smallest unseen sets with at most 16 of the 648 places.  The 504 smallest ones have 6 errors, so it begins with
504·10 = 5040·p³.  The 576 groups with three sets take 576·p³ away, for 17928·p⁴ (`SharpSum.lean`).  `upper_right` puts it together with two unseen sets at once and with more than
8 errors, as one short polynomial:

    U = 4464·p³ + 225828·p⁴ + 3·10⁸·p⁵ + 7·10¹⁹·p⁹

4464·p³ is the first term of the lower end, too.  `Fewest.lean` uses them.
-/
namespace LogicalQ.Layers.Bicycle
open Finset

/-- What the 252 changes of the checks say for errors at the 648 places, and which logical operators change. -/
abbrev checks6 := allChecks (6 * (72 + 36)) 36 6 (flipped 72 36 12 6 col)
abbrev logical6 := allLogical (6 * (72 + 36)) 36 12 6 (flipped 72 36 12 6 col)

/-- The sum over the smallest unseen sets. -/
noncomputable def one (p : ℝ) : ℝ := 5040 * p ^ 3 + 207900 * p ^ 4 + 205570008 * p ^ 5 + 73625195952 * p ^ 6 + 14688029543616 * p ^ 7 + 6214721423213160 * p ^ 8

open Classical in
theorem sum_half {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) :
    ∑ z ∈ univ.filter (fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 16), half p (wt z) ≤ one p := by
  refine (sum_places (sparse_right graph).2 (half_pos h0)).trans ((six_rounds (half_pos h0) (half_down h0 h1)).trans (le_of_eq ?_))
  rw [sum_congr rfl fun N h => by rw [sizes_right N (mem_range.1 h)]]
  have c3 : Nat.choose 5 3 = 10 := by decide
  have c4 : Nat.choose 7 4 = 35 := by decide
  have c5 : Nat.choose 9 5 = 126 := by decide
  have c6 : Nat.choose 11 6 = 462 := by decide
  have c7 : Nat.choose 13 7 = 1716 := by decide
  have c8 : Nat.choose 15 8 = 6435 := by decide
  simp only [sum_range_succ, sum_range_zero, sizes, List.getD_cons_zero, List.getD_cons_succ, half, one]
  norm_num [c3, c4, c5, c6, c7, c8]
  ring

/-- The upper end. -/
noncomputable def upper (p : ℝ) : ℝ := 4464 * p ^ 3 + 225828 * p ^ 4 + 300000000 * p ^ 5 + 70000000000000000000 * p ^ 9

theorem choose9 : Nat.choose 648 9 = 52502303496747853440 := by decide +kernel

/-- What the first case is: `one p` without `p³` for each of the 576 groups, with 15·504 + 18·576 = 17928 sets of four errors more. -/
noncomputable def first (p : ℝ) : ℝ := one p + (17928 * p ^ 4 - 576 * p ^ 3)

/-- One set, or two, or more than 8 errors. -/
theorem upper_right {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) : 1 ≤ upper p ∨ first p + (2 * one p) ^ 2 + Nat.choose 648 9 * p ^ 9 ≤ upper p := by
  rcases le_total (1 / 150) p with h | h
  · left
    calc (1 : ℝ) ≤ 70000000000000000000 * (1 / 150) ^ 9 := by norm_num
      _ ≤ 70000000000000000000 * p ^ 9 := by gcongr
      _ ≤ upper p := by rw [upper]; have : 0 ≤ 4464 * p ^ 3 + 225828 * p ^ 4 + 300000000 * p ^ 5 := by positivity
                        linarith
  · right
    -- two sets
    have t1 : one p ≤ p ^ 3 * (5040 + 207900 * p + 206000000 * p ^ 2 + 450000000000 * p ^ 3) := by
      have k : 73625195952 + 14688029543616 * p + 6214721423213160 * p ^ 2 ≤ 450000000000 := by
        calc _ ≤ 73625195952 + 14688029543616 * (1 / 150) + 6214721423213160 * (1 / 150 : ℝ) ^ 2 := by gcongr
          _ ≤ _ := by norm_num
      have k' := mul_le_mul_of_nonneg_left k (by positivity : 0 ≤ p ^ 6)
      have p5 : 0 ≤ p ^ 5 := by positivity
      rw [one]; nlinarith
    have t2 : (2 * one p) ^ 2 ≤ 102000000 * p ^ 6 + 8400000000 * p ^ 7 + 8500000000000 * p ^ 8 + 300000000000000000 * p ^ 9 := by
      have pos : 0 ≤ one p := by rw [one]; positivity
      have k : (2 * 5040 * 450000000000 + 2 * 207900 * 206000000) + (206000000 ^ 2 + 2 * 207900 * 450000000000) * p + 2 * 206000000 * 450000000000 * p ^ 2 +
          450000000000 ^ 2 * p ^ 3 ≤ 75000000000000000 := by
        calc _ ≤ (2 * 5040 * 450000000000 + 2 * 207900 * 206000000) + (206000000 ^ 2 + 2 * 207900 * 450000000000) * (1 / 150) +
              2 * 206000000 * 450000000000 * (1 / 150) ^ 2 + 450000000000 ^ 2 * (1 / 150 : ℝ) ^ 3 := by gcongr
          _ ≤ _ := by norm_num
      have k' := mul_le_mul_of_nonneg_left k (by positivity : 0 ≤ 4 * p ^ 9)
      have p6 : 0 ≤ p ^ 6 := by positivity
      have p7 : 0 ≤ p ^ 7 := by positivity
      have p8 : 0 ≤ p ^ 8 := by positivity
      calc (2 * one p) ^ 2 ≤ (2 * (p ^ 3 * (5040 + 207900 * p + 206000000 * p ^ 2 + 450000000000 * p ^ 3))) ^ 2 := by gcongr
        _ = 4 * p ^ 6 * (5040 ^ 2) + 4 * p ^ 7 * (2 * 5040 * 207900) + 4 * p ^ 8 * (207900 ^ 2 + 2 * 5040 * 206000000) + 4 * p ^ 9 *
              ((2 * 5040 * 450000000000 + 2 * 207900 * 206000000) + (206000000 ^ 2 + 2 * 207900 * 450000000000) * p + 2 * 206000000 * 450000000000 * p ^ 2 +
                450000000000 ^ 2 * p ^ 3) := by ring
        _ ≤ _ := by nlinarith
    -- what is left is a polynomial without a zero
    have q : 0 ≤ 94429992 - 73727195952 * p - 14696429543616 * p ^ 2 - 6223221423213160 * p ^ 3 + 17197696503252146560 * p ^ 4 := by
      nlinarith [sq_nonneg (1000000 * p ^ 2 - 181 * p - 1.3), sq_nonneg (1000 * p - 1.39)]
    have q' := mul_nonneg (by positivity : 0 ≤ p ^ 5) q
    rw [choose9, upper, first]
    rw [one] at t2 ⊢
    push_cast
    nlinarith
end LogicalQ.Layers.Bicycle
