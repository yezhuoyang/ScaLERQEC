import BicycleSix.Rounds
import BicycleSix.Groups
import LogicalQ.HalfHit
import LogicalQ.FewestSum
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith
/-!
# Six rounds of the bicycle code [[72,12,6]]: the numbers

Here are only sums and polynomials.  The derivation is in `BicycleSix.lean`.

    L = 4464·p³ − 110160·p⁴ − 1300000·p⁵,   U = 4464·p³ + 225828·p⁴ + 3·10⁸·p⁵ + 7·10¹⁹·p⁹

* `one_right`: the sum of `(2h − 1 choose h)·p^h` over the smallest sets `z` with at most 16 errors and flipped results.  504 of them have 6, so it begins with 504·10 = 5040·p³.
* `first_right`: the 576 groups with three sets take 576·p³ away, for 15·504 + 18·576 = 17928 times p⁴.
* `upper_right`: one `z`, or two, or more than 8 errors.
* `shares`: 4464 = 6·744, where 744 is the number of sets in the 648 groups of a round, without one for each group.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Layers.Bicycle
open Finset Far

/-! ## The upper end -/

/-- The sum over the smallest sets that change nothing that the decoder gets, but a logical operator. -/
noncomputable def one (p : ℝ) : ℝ := 5040 * p ^ 3 + 207900 * p ^ 4 + 205570008 * p ^ 5 + 73625195952 * p ^ 6 + 14688029543616 * p ^ 7 + 6214721423213160 * p ^ 8

theorem one_right (p : ℝ) : ∑ N ∈ range (2 * 8 + 1), (sizes.getD N 0 : ℝ) * half p N = one p := by
  have c3 : Nat.choose 5 3 = 10 := by decide
  have c4 : Nat.choose 7 4 = 35 := by decide
  have c5 : Nat.choose 9 5 = 126 := by decide
  have c6 : Nat.choose 11 6 = 462 := by decide
  have c7 : Nat.choose 13 7 = 1716 := by decide
  have c8 : Nat.choose 15 8 = 6435 := by decide
  simp only [Nat.reduceMul, Nat.reduceAdd, sum_range_succ, sum_range_zero, sizes, List.getD_cons_zero, List.getD_cons_succ, half, one]
  norm_num [c3, c4, c5, c6, c7, c8]
  ring

/-- The upper end. -/
noncomputable def upper (p : ℝ) : ℝ := 4464 * p ^ 3 + 225828 * p ^ 4 + 300000000 * p ^ 5 + 70000000000000000000 * p ^ 9

theorem choose9 : Nat.choose 648 9 = 52502303496747853440 := by decide +kernel

/-- What the first case is: `one p` without `p³` for each of the 576 groups, with 15·504 + 18·576 = 17928 sets of four errors more. -/
noncomputable def first (p : ℝ) : ℝ := one p + (17928 * p ^ 4 - 576 * p ^ 3)

theorem first_right (p : ℝ) :
    ∑ N ∈ range (2 * 8 + 1), (sizes.getD N 0 : ℝ) * half p N + sizes.getD 6 0 * (15 * p ^ 4) + (576 : ℕ) * (18 * p ^ 4 - p ^ 3) = first p := by
  rw [one_right, first, show sizes.getD 6 0 = 504 from rfl]; push_cast; ring

theorem threes : 6 * (groups.countP fun g => Nat.beq g.length 3) = 576 := by decide +kernel
theorem lost : 6 * (groups.map fun g => g.length - 1).sum = 4464 := by decide +kernel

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

/-! ## The lower end -/

/-- The lower end. -/
noncomputable def lower (p : ℝ) : ℝ := 4464 * p ^ 3 - 110160 * p ^ 4 - 1300000 * p ^ 5

/-- The sum over all groups, with three kinds. -/
theorem sum_kinds (f : ℕ → ℝ) : ∀ {ks : List ℕ}, (∀ k ∈ ks, k < 3) → (ks.map f).sum = ks.count 0 * f 0 + ks.count 1 * f 1 + ks.count 2 * f 2 := fun {ks} => by
  induction ks with
  | nil => intro _; simp
  | cons k ks ih =>
    intro h
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.map_cons, List.sum_cons, ih h.2]
    obtain ⟨h, -⟩ := h
    interval_cases k <;> simp only [List.count_cons, beq_iff_eq] <;> norm_num <;> ring

theorem shares {p : ℝ} (h0 : 0 ≤ p) : lower p ≤ 0 ∨ lower p ≤ (6 : ℕ) * (kinds.map fun k => share 6 groups.flatten.length p (kind k)).sum := by
  rcases le_total p (3 / 100) with h | h
  · right
    obtain ⟨h1, h2, h3, h4, h5⟩ := how_many
    rw [sum_kinds _ h5, h2, h3, h4, flat_right, h1]
    simp only [share, kind, lower]
    have key : 0 ≤ 953968 - 34129584 * p + 133005888 * p ^ 2 - 216976320 * p ^ 3 := by nlinarith [sq_nonneg (p - 3 / 100), mul_nonneg h0 (sub_nonneg.2 h), mul_nonneg h0 h0]
    have k1 : 0 ≤ p ^ 4 * (210864960 - 138661632 * p) := mul_nonneg (by positivity) (by linarith)
    have k2 : 0 ≤ p ^ 6 * (55645056 - 9296640 * p) := mul_nonneg (by positivity) (by linarith)
    have := mul_nonneg (by positivity : 0 ≤ p ^ 5) (add_nonneg (add_nonneg key k1) k2)
    norm_num
    nlinarith
  · left
    have : 0 ≤ p ^ 3 * (110160 * p + 1300000 * p ^ 2 - 4464) := mul_nonneg (by positivity) (by nlinarith)
    rw [lower]; nlinarith
end LogicalQ.Layers.Bicycle
