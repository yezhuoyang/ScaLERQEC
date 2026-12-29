import LerProof.DerivesQuantum
/-!
# The rate for one round, or for one of several copies

Lean proves the probability `P` that a run of a circuit fails.  Papers often print another number, such as the rate for one of `d` rounds, or the rate at
which one of `n` copies fails.  They compute it from `P` with a formula:

  `1 - ((1 + (1 - 2 P) ^ (1 / d)) / 2) ^ n`.

The formula is right if the rounds are independent and equally good, each of them flips the logical value with the same probability, and the copies are
independent.  Nothing here says that this is so: the theorems are about the formula.

Its root is no fraction in general.  So "the formula is at least `a`" says that it is at least `a` with each fraction `q` in place of the rate of one round,
if `q` is at least as large, that is, `(1 - 2 q) ^ d ≤ 1 - 2 P`.
-/
namespace LerProof

/-- `1 - ((1 + (1 - 2 P) ^ (1 / d)) / 2) ^ n ≥ a` -/
def perRoundAtLeast (d n : Nat) (P a : Rat) : Prop := ∀ q : Rat, q ≤ 1 / 2 → (1 - 2 * q) ^ d ≤ 1 - 2 * P → a ≤ 1 - (1 - q) ^ n

/-- `1 - ((1 + (1 - 2 P) ^ (1 / d)) / 2) ^ n ≤ b` -/
def perRoundAtMost (d n : Nat) (P b : Rat) : Prop := ∀ q : Rat, q ≤ 1 / 2 → 1 - 2 * P ≤ (1 - 2 * q) ^ d → 1 - (1 - q) ^ n ≤ b

private theorem le_lt {a b c : Rat} (h : a ≤ b) (h' : b < c) : a < c := by grind

private theorem pow_nonneg' {x : Rat} (x₀ : 0 ≤ x) : ∀ n : Nat, 0 ≤ x ^ n
  | 0 => by rw [Rat.pow_zero]; decide
  | n + 1 => by rw [Rat.pow_succ]; exact Rat.mul_nonneg (pow_nonneg' x₀ n) x₀

private theorem pow_mono {x y : Rat} (x₀ : 0 ≤ x) (h : x ≤ y) : ∀ n : Nat, x ^ n ≤ y ^ n
  | 0 => by rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
  | n + 1 => by
    rw [Rat.pow_succ, Rat.pow_succ]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (pow_mono x₀ h n) x₀)
      (Rat.mul_le_mul_of_nonneg_left h (pow_nonneg' (Rat.le_trans x₀ h) n))

private theorem pow_strict {x y : Rat} (x₀ : 0 ≤ x) (h : x < y) {n : Nat} (n₀ : 0 < n) : x ^ n < y ^ n := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  have y₀ : 0 < y := le_lt x₀ h
  have le := Rat.mul_le_mul_of_nonneg_right (pow_mono x₀ (Rat.le_of_lt h) m) x₀
  have lt := Rat.mul_lt_mul_of_pos_left h (Rat.pow_pos (n := m) y₀)
  rw [Rat.pow_succ, Rat.pow_succ]
  exact le_lt le lt

/-- **A lower end in the unit of the formula.**  `q` is a fraction close to the rate of one round. -/
theorem per_round_at_least {d n : Nat} {P low a : Rat} (h : low ≤ P) (q : Rat) (d₀ : 0 < d) (half : q ≤ 1 / 2) (near : 1 - 2 * low ≤ (1 - 2 * q) ^ d)
    (le : a ≤ 1 - (1 - q) ^ n) : perRoundAtLeast d n P a := fun r hr root => by
  have : q ≤ r := Rat.not_lt.1 fun lt => by
    have := pow_strict (show 0 ≤ 1 - 2 * q by grind) (show 1 - 2 * q < 1 - 2 * r by grind) d₀
    grind
  have := pow_mono (show 0 ≤ 1 - r by grind) (show 1 - r ≤ 1 - q by grind) n
  grind

/-- **An upper end in the unit of the formula.** -/
theorem per_round_at_most {d n : Nat} {P high b : Rat} (h : P ≤ high) (q : Rat) (d₀ : 0 < d) (half : q ≤ 1 / 2) (near : (1 - 2 * q) ^ d ≤ 1 - 2 * high)
    (le : 1 - (1 - q) ^ n ≤ b) : perRoundAtMost d n P b := fun r hr root => by
  have : r ≤ q := Rat.not_lt.1 fun lt => by
    have := pow_strict (show 0 ≤ 1 - 2 * r by grind) (show 1 - 2 * r < 1 - 2 * q by grind) d₀
    grind
  have := pow_mono (show 0 ≤ 1 - q by grind) (show 1 - q ≤ 1 - r by grind) n
  grind

/-- The formula for `d` rounds and `n` copies, on this side of `a`. -/
def Sign.HoldsPerRound (d n : Nat) : Sign → Rat → Rat → Prop
  | .le, P, a => perRoundAtMost d n P a
  | .ge, P, a => perRoundAtLeast d n P a
  | .eq, P, a => perRoundAtMost d n P a ∧ perRoundAtLeast d n P a

open Classical in
/-- `1 - ((1 + (1 - 2 ℙ[B r c]) ^ (1 / d)) / 2) ^ k ⋈ a`, for the probability of `Source.Rate`: the formula for `d` rounds and `k` copies. -/
def Source.RatePerRound (S : Source) (n : Nat) (D : Nat → Option Nat) (B : (Nat → Bool) → Option Nat → Prop) (s : Sign) (d k : Nat) (a : Rat) : Prop :=
  s.HoldsPerRound d k (S.probability n fun r => decide (B r (D (parities r S.detectors)))) a

/-- **H-unit**, for a lower end. -/
theorem Source.Rate.per_round_ge {S : Source} {n : Nat} {D : Nat → Option Nat} {B : (Nat → Bool) → Option Nat → Prop} {low a : Rat} {d k : Nat}
    (q : Rat) (d₀ : 0 < d) (half : q ≤ 1 / 2) (near : 1 - 2 * low ≤ (1 - 2 * q) ^ d) (le : a ≤ 1 - (1 - q) ^ k) (h : S.Rate n D B .ge low) :
    S.RatePerRound n D B .ge d k a := per_round_at_least h q d₀ half near le

/-- **H-unit**, for an upper end. -/
theorem Source.Rate.per_round_le {S : Source} {n : Nat} {D : Nat → Option Nat} {B : (Nat → Bool) → Option Nat → Prop} {high b : Rat} {d k : Nat}
    (q : Rat) (d₀ : 0 < d) (half : q ≤ 1 / 2) (near : (1 - 2 * q) ^ d ≤ 1 - 2 * high) (le : 1 - (1 - q) ^ k ≤ b) (h : S.Rate n D B .le high) :
    S.RatePerRound n D B .le d k b := per_round_at_most h q d₀ half near le

/-- With one round and one copy the formula is `P` itself. -/
theorem per_round_one {P a : Rat} (h : perRoundAtLeast 1 1 P a) (half : P ≤ 1 / 2) : a ≤ P := by
  have := h P half (by rw [Rat.pow_one]; exact Rat.le_refl)
  rw [Rat.pow_one] at this; grind

end LerProof
