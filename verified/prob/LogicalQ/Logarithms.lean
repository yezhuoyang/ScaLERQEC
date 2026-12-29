import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Complex.ExponentialBounds
/-!
# Rounded logarithms

Decoders have whole numbers for the weights `ln((1 − P)/P)`.  `rounded k w a b` is a check for the kernel that `w` is `k·ln((1 − P)/P)`, rounded, for `P = a/b`.  It uses
`ln x = j·ln 2 + ln((1 + z)/(1 − z))` with `z = (x − 2^j)/(x + 2^j)`, and `ln((1 + z)/(1 − z)) = 2·(z + z³/3 + z⁵/5 + …)`.
-/
namespace LogicalQ

/-- `z + z³/3 + z⁵/5 + …`, with `n` terms -/
def lnTerms (z : ℚ) : ℕ → ℚ
  | 0 => 0
  | n + 1 => lnTerms z n + z ^ (2 * n + 1) / (2 * n + 1)

/-- Two numbers with `ln((b − a)/a)` between them.  `ln 2 = 0.693147180559945…` -/
def lnEnds (a b : ℕ) : ℚ × ℚ :=
  let j := ((b - a) / a).log2
  let z : ℚ := (((b - a : ℕ) : ℚ) / a - 2 ^ j) / (((b - a : ℕ) : ℚ) / a + 2 ^ j)
  let s := lnTerms z 12
  (j * (693147180559 / 1000000000000) + 2 * s, j * (693147180560 / 1000000000000) + 2 * (s + z ^ 25 / (1 - z ^ 2)))

/-- `|w − k·ln((b − a)/a)| ≤ 1/2` -/
def rounded (k w a b : ℕ) : Bool :=
  Nat.blt 0 a && Nat.blt a b && Nat.ble a (b - a) && match lnEnds a b with
    | (low, high) => decide (w ≤ k * low + 1 / 2) && decide (k * high ≤ w + 1 / 2)

theorem lnTerms_cast (z : ℚ) (n : ℕ) : ((lnTerms z n : ℚ) : ℝ) = ∑ i ∈ Finset.range n, (z : ℝ) ^ (2 * i + 1) / (2 * i + 1) := by
  induction n with
  | zero => simp [lnTerms]
  | succ n ih => rw [lnTerms, Finset.sum_range_succ, ← ih]; push_cast; rfl

/-- `ln 2` with twelve digits, from the same series for `z = 1/3` -/
theorem ln_two : (693147180559 / 1000000000000 : ℝ) ≤ Real.log 2 ∧ Real.log 2 ≤ 693147180560 / 1000000000000 := by
  have l1 := Real.sum_range_le_log_div (x := 1 / 3) (by norm_num) (by norm_num) 15
  have l2 := Real.log_div_le_sum_range_add (x := 1 / 3) (by norm_num) (by norm_num) 15
  norm_num [Finset.sum_range_succ] at l1 l2
  constructor <;> linarith

theorem lnEnds_right {a b : ℕ} (ha : 0 < a) (large : a ≤ b - a) :
    ((lnEnds a b).1 : ℝ) ≤ Real.log (((b - a : ℕ) : ℝ) / a) ∧ Real.log (((b - a : ℕ) : ℝ) / a) ≤ (lnEnds a b).2 := by
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  set d := b - a
  set j := (d / a).log2 with hj
  have pow : (2 : ℝ) ^ j ≤ d / a := by
    have : 2 ^ j ≤ d / a := Nat.log2_self_le (Nat.div_pos large ha).ne'
    rw [le_div_iff₀ ha']
    exact_mod_cast (Nat.mul_le_mul_right a this).trans (Nat.div_mul_le_self d a)
  have two : (0 : ℝ) < 2 ^ j := by positivity
  set x : ℝ := d / a
  set z : ℝ := (x - 2 ^ j) / (x + 2 ^ j) with hz
  have z0 : 0 ≤ z := div_nonneg (by linarith) (by linarith)
  have z1 : z < 1 := by rw [hz, div_lt_one (by linarith)]; linarith
  have hx : x = 2 ^ j * ((1 + z) / (1 - z)) := by
    have s : x + 2 ^ j ≠ 0 := by linarith
    have : 1 - z = 2 * 2 ^ j / (x + 2 ^ j) := by rw [hz]; field_simp; ring
    have : 1 + z = 2 * x / (x + 2 ^ j) := by rw [hz]; field_simp; ring
    rw [‹1 - z = _›, ‹1 + z = _›]; field_simp
  have cast : ((((d : ℕ) : ℚ) / a - 2 ^ j) / (((d : ℕ) : ℚ) / a + 2 ^ j) : ℚ) = z := by push_cast; rfl
  have log : Real.log x = j * Real.log 2 + Real.log ((1 + z) / (1 - z)) := by
    conv_lhs => rw [hx]
    rw [Real.log_mul two.ne' (div_pos (by linarith) (by linarith)).ne', Real.log_pow]
  have l1 := Real.sum_range_le_log_div z0 z1 12
  have l2 := Real.log_div_le_sum_range_add z0 z1 12
  have t1 := mul_le_mul_of_nonneg_left ln_two.1 (Nat.cast_nonneg (α := ℝ) j)
  have t2 := mul_le_mul_of_nonneg_left ln_two.2 (Nat.cast_nonneg (α := ℝ) j)
  constructor
  · have : ((lnEnds a b).1 : ℝ) = j * (693147180559 / 1000000000000) + 2 * ∑ i ∈ Finset.range 12, z ^ (2 * i + 1) / (2 * i + 1) := by
      rw [← cast, ← lnTerms_cast]; simp only [lnEnds]; push_cast; rfl
    rw [this, log]; norm_num at t1 ⊢; linarith
  · have : ((lnEnds a b).2 : ℝ) = j * (693147180560 / 1000000000000) + 2 * (∑ i ∈ Finset.range 12, z ^ (2 * i + 1) / (2 * i + 1) + z ^ 25 / (1 - z ^ 2)) := by
      rw [← cast, ← lnTerms_cast]; simp only [lnEnds]; push_cast; rfl
    rw [this, log]; norm_num at t2 l2 ⊢; linarith

theorem rounded_right {k w a b : ℕ} (h : rounded k w a b = true) : |(w : ℝ) - k * Real.log ((1 - (a / b : ℝ)) / (a / b))| ≤ 1 / 2 := by
  simp only [rounded, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨ha, hab⟩, large⟩, low, high⟩ := h
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have hb' : (0 : ℝ) < b := by exact_mod_cast ha.trans hab
  have same : (1 - (a / b : ℝ)) / (a / b) = ((b - a : ℕ) : ℝ) / a := by rw [Nat.cast_sub hab.le]; field_simp
  obtain ⟨h1, h2⟩ := lnEnds_right ha large
  have low := (Rat.cast_le (K := ℝ)).2 low
  have high := (Rat.cast_le (K := ℝ)).2 high
  push_cast at low high
  have k0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have h1 := mul_le_mul_of_nonneg_left h1 k0
  have h2 := mul_le_mul_of_nonneg_left h2 k0
  rw [same, abs_le]; constructor <;> linarith

/-- `64·ln 999 = 442.03…` -/
example : (rounded 64 442 1 1000, rounded 64 441 1 1000, rounded 64 443 1 1000) = (true, false, false) := by decide +kernel
example : rounded 1048576 7242257 1 1000 = true := by decide +kernel
/-- Here the logarithm times `2^20` is `8799585.498919`, so nine digits of `ln 2` are too few. -/
example : rounded 1048576 8799585 212471251 937500000000 = true := by decide +kernel
end LogicalQ
