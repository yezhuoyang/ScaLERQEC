import LerProof.EveryGap
/-!
# Powers with an exponent that may be negative

`raise σ τ m` is `σ ^ m` for every whole number `m`, with `τ = 1 / σ`.
-/
namespace LerProof
open DecoderProof

theorem pow_ge {σ : Rat} (h : 1 ≤ σ) {m n : Nat} (le : m ≤ n) : σ ^ m ≤ σ ^ n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le le
  rw [pow_add]
  have a : 0 ≤ σ ^ m := Rat.pow_nonneg (by grind)
  have b : 1 ≤ σ ^ k := by
    clear a le
    induction k with
    | zero => rw [Rat.pow_zero]; exact Rat.le_refl
    | succ k ih => rw [Rat.pow_succ]; have := Rat.mul_nonneg (show 0 ≤ σ ^ k - 1 by grind) (show 0 ≤ σ - 1 by grind); grind
  have := Rat.mul_le_mul_of_nonneg_left b a
  grind

namespace Memory

/-! ## Powers with a sign -/

/-- `σ ^ m`, with `τ = 1 / σ`. -/
def raise (σ τ : Rat) (m : Int) : Rat := if 0 ≤ m then σ ^ m.toNat else τ ^ (-m).toNat

theorem raise_zero {σ τ : Rat} : raise σ τ 0 = 1 := by unfold raise; rw [if_pos (Int.le_refl _)]; exact Rat.pow_zero _

section
variable {σ τ : Rat} (inv : σ * τ = 1)
include inv

theorem raise_succ (m : Int) : raise σ τ (m + 1) = raise σ τ m * σ := by
  unfold raise
  by_cases h : 0 ≤ m
  · rw [if_pos (by omega), if_pos h, show (m + 1).toNat = m.toNat + 1 by omega, Rat.pow_succ]
  · rw [if_neg h, show (-m).toNat = (-(m + 1)).toNat + 1 by omega, Rat.pow_succ, Rat.mul_assoc, Rat.mul_comm τ, inv, Rat.mul_one]
    by_cases h' : 0 ≤ m + 1
    · rw [if_pos h', show (m + 1).toNat = 0 by omega, show (-(m + 1)).toNat = 0 by omega, Rat.pow_zero, Rat.pow_zero]
    · rw [if_neg h']

theorem raise_add (m : Int) (n : Nat) : raise σ τ (m + n) = raise σ τ m * σ ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero, Rat.mul_one]; congr 1; omega
  | succ n ih => rw [show m + ((n + 1 : Nat) : Int) = m + n + 1 by omega, raise_succ inv, ih, Rat.pow_succ, Rat.mul_assoc]

theorem raise_sub (m : Int) (n : Nat) : raise σ τ (m - n) = raise σ τ m * τ ^ n := by
  have := raise_add inv (m - n) n
  rw [show m - n + (n : Int) = m by omega] at this
  have one : σ ^ n * τ ^ n = 1 := by rw [← mul_pow, inv, one_pow']
  rw [this, Rat.mul_assoc, one, Rat.mul_one]

theorem raise_sum (m n : Int) : raise σ τ (m + n) = raise σ τ m * raise σ τ n := by
  have zero : raise σ τ 0 = 1 := raise_zero
  by_cases h : 0 ≤ n
  · obtain ⟨k, rfl⟩ := Int.eq_ofNat_of_zero_le h
    have := raise_add inv 0 k
    rw [Int.zero_add, zero, Rat.one_mul] at this
    rw [raise_add inv, this]
  · obtain ⟨k, hk⟩ := Int.eq_ofNat_of_zero_le (show 0 ≤ -n by omega)
    obtain rfl : n = -(k : Int) := by omega
    have := raise_sub inv 0 k
    rw [Int.zero_sub, zero, Rat.one_mul] at this
    rw [← Int.sub_eq_add_neg, raise_sub inv, this]

/-- After a gap and an error. -/
theorem raise_step (m : Int) (g w : Nat) : raise σ τ (m - g + w) = raise σ τ m * τ ^ g * σ ^ w := by rw [raise_add inv, raise_sub inv]
end

theorem raise_nonneg {σ τ : Rat} (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (m : Int) : 0 ≤ raise σ τ m := by
  unfold raise; split; exact Rat.pow_nonneg σ₀; exact Rat.pow_nonneg τ₀

theorem pow_down {τ : Rat} (τ₀ : 0 ≤ τ) (τ₁ : τ ≤ 1) {m n : Nat} (h : m ≤ n) : τ ^ n ≤ τ ^ m := by
  obtain ⟨k, rfl⟩ : ∃ k, n = m + k := ⟨n - m, by omega⟩
  clear h
  induction k with
  | zero => exact Rat.le_refl
  | succ k ih =>
    have := Rat.mul_le_mul_of_nonneg_left τ₁ (Rat.pow_nonneg (n := m + k) τ₀)
    rw [← Nat.add_assoc, Rat.pow_succ]; grind

/-- A geometric sum. -/
theorem geometric {t u ω : Rat} (t₀ : 0 ≤ t) (h : u ≤ ω * (1 - t)) (ω₀ : 0 ≤ ω) (n : Nat) : rsum (List.range n) (fun j => u * t ^ j) ≤ ω := by
  have : rsum (List.range n) (fun j => u * t ^ j) + ω * t ^ n ≤ ω := by
    induction n with
    | zero => rw [List.range_zero, rsum_nil, Rat.pow_zero]; grind
    | succ n ih =>
      rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero, Rat.pow_succ]
      have := Rat.mul_le_mul_of_nonneg_right h (Rat.pow_nonneg (n := n) t₀)
      grind
  have := Rat.mul_nonneg ω₀ (Rat.pow_nonneg (n := n) t₀)
  grind

end Memory
end LerProof
