import LerProof.EveryRows
/-!
# Rows of digits, and masks

The positions `0, …, n - 1` with `n = len · m` are `m` rows of `len` digits.  `at` is the position of a digit in the row of a number that counts only modulo `m`.
A mask keeps the same digits in each row.
-/
namespace LerProof

/-! ## Positions -/

/-- The digit `i` of row `k`, where rows count modulo `m`. -/
def pos (len m : Nat) (k : Int) (i : Nat) : Nat := len * (k % m).toNat + i

section
variable {len m : Nat}

theorem mod_lt_nat (hm : 0 < m) (k : Int) : (k % m).toNat < m := by
  have := Int.emod_nonneg k (show (m : Int) ≠ 0 by omega)
  have := Int.emod_lt_of_pos k (show (0 : Int) < m by omega)
  omega

theorem pos_lt (hm : 0 < m) (k : Int) {i : Nat} (hi : i < len) : pos len m k i < len * m := by
  have := Nat.mul_le_mul_left len (Nat.succ_le_of_lt (mod_lt_nat hm k))
  rw [Nat.mul_succ] at this
  unfold pos; omega

/-- Positions are added row by row, if no digit leaves its row. -/
theorem pos_add (hm : 0 < m) (k k' : Int) {i i' : Nat} (h : i + i' < len) : (pos len m k i + pos len m k' i') % (len * m) = pos len m (k + k') (i + i') := by
  have a := mod_lt_nat hm k
  have b := mod_lt_nat hm k'
  have a' : ((k % m).toNat : Int) = k % m := Int.toNat_of_nonneg (Int.emod_nonneg _ (by omega))
  have b' : ((k' % m).toNat : Int) = k' % m := Int.toNat_of_nonneg (Int.emod_nonneg _ (by omega))
  have sum : ((k + k') % m).toNat = ((k % m).toNat + (k' % m).toNat) % m := by
    have : (((k % m).toNat + (k' % m).toNat : Nat) : Int) % m = (k + k') % m := by rw [Int.natCast_add, a', b', ← Int.add_emod]
    rw [← this, ← Int.natCast_emod, Int.toNat_natCast]
  unfold pos
  rw [sum]
  generalize (k % m).toNat = x at *
  generalize (k' % m).toNat = y at *
  rw [show len * x + i + (len * y + i') = len * (x + y) + (i + i') by rw [Nat.mul_add]; omega]
  have low : len * ((x + y) % m) + (i + i') < len * m := by
    have := Nat.mul_le_mul_left len (Nat.succ_le_of_lt (Nat.mod_lt (x + y) hm))
    rw [Nat.mul_succ] at this; omega
  have split : len * (x + y) + (i + i') = len * m * ((x + y) / m) + (len * ((x + y) % m) + (i + i')) := by
    have := congrArg (len * ·) (Nat.div_add_mod (x + y) m)
    simp only [Nat.mul_add] at this ⊢
    rw [← Nat.mul_assoc] at this; omega
  rw [split, Nat.mul_add_mod, Nat.mod_eq_of_lt low]

theorem pos_natCast (k i : Nat) : pos len m (k : Int) i = len * (k % m) + i := by
  unfold pos; rw [← Int.natCast_emod, Int.toNat_natCast]

theorem pos_wrap {k i : Nat} (hi : i < len) : (len * k + i) % (len * m) = pos len m (k : Int) i := by
  rw [pos_natCast, Nat.mod_mul, Nat.mul_add_mod, Nat.mod_eq_of_lt hi, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hi, Nat.add_zero, Nat.add_comm]

theorem pos_congr {k k' : Int} (h : k % m = k' % m) (i : Nat) : pos len m k i = pos len m k' i := by unfold pos; rw [h]
end

/-! ## Digits of digits -/

section
variable {E len m : Nat}

/-- A digit of a row. -/
theorem dig_dig (X c : Nat) {i : Nat} (hi : i < len) : dig E (dig (E ^ len) X c) i = dig E X (len * c + i) := by
  unfold dig
  obtain ⟨j, rfl⟩ : ∃ j, len = i + (j + 1) := ⟨len - i - 1, by omega⟩
  rw [Nat.pow_add E i, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ ⟨E ^ j, by rw [Nat.pow_succ, Nat.mul_comm]⟩, Nat.div_div_eq_div_mul]
  congr 2
  rw [← Nat.pow_add, ← Nat.pow_mul, ← Nat.pow_add]

theorem dig_shift (X s i : Nat) : dig E (X / E ^ s) i = dig E X (i + s) := by
  unfold dig; rw [Nat.div_div_eq_div_mul, ← Nat.pow_add, Nat.add_comm]

/-- The digits `lo`, …, `hi - 1` are all full. -/
theorem dig_segment (large : 1 < E) {lo hi : Nat} (h : lo ≤ hi) (i : Nat) : dig E (E ^ hi - E ^ lo) i = if lo ≤ i ∧ i < hi then E - 1 else 0 := by
  have hE : 0 < E := by omega
  have small : E ^ hi - E ^ lo < E ^ hi := Nat.sub_lt (Nat.pow_pos hE) (Nat.pow_pos hE)
  by_cases a : i < hi
  · by_cases b : lo ≤ i
    · rw [if_pos ⟨b, a⟩]
      have one : ∀ k, 1 ≤ E ^ k := fun k => Nat.pow_pos hE
      obtain ⟨x, rfl⟩ : ∃ x, i = lo + x := ⟨i - lo, by omega⟩
      obtain ⟨y, rfl⟩ : ∃ y, hi = lo + x + (y + 1) := ⟨hi - (lo + x) - 1, by omega⟩
      have e : E ^ (lo + x + (y + 1)) - E ^ lo = E ^ (lo + x) * (E ^ (y + 1) - 1) + (E ^ (lo + x) - E ^ lo) := by
        have h₁ : E ^ lo ≤ E ^ (lo + x) := Nat.pow_le_pow_right hE (by omega)
        have h₂ : E ^ (lo + x) ≤ E ^ (lo + x + (y + 1)) := Nat.pow_le_pow_right hE (by omega)
        rw [Nat.mul_sub, ← Nat.pow_add, Nat.mul_one]; omega
      have lt : E ^ (lo + x) - E ^ lo < E ^ (lo + x) := Nat.sub_lt (Nat.pow_pos hE) (Nat.pow_pos hE)
      rw [dig, e, Nat.mul_add_div (Nat.pow_pos hE), Nat.div_eq_of_lt lt, Nat.add_zero, Nat.pow_succ]
      have h₃ : E ^ y * E - 1 = E * (E ^ y - 1) + (E - 1) := by
        rw [Nat.mul_sub, Nat.mul_one, Nat.mul_comm (E ^ y)]
        have := Nat.mul_le_mul_left E (one y); omega
      rw [h₃, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    · rw [if_neg fun h => b h.1]
      obtain ⟨x, rfl⟩ : ∃ x, lo = i + (x + 1) := ⟨lo - i - 1, by omega⟩
      obtain ⟨y, rfl⟩ : ∃ y, hi = i + (y + 1) := ⟨hi - i - 1, by omega⟩
      rw [dig, Nat.pow_add E i (y + 1), Nat.pow_add E i (x + 1), ← Nat.mul_sub, Nat.mul_div_cancel_left _ (Nat.pow_pos hE), Nat.pow_succ, Nat.pow_succ, ← Nat.sub_mul, Nat.mul_mod_left]
  · rw [if_neg fun h => a h.2]; exact dig_none small (by omega)

/-- **A mask**: the same digits in each row. -/
def comb (E len m lo hi : Nat) : Nat := repeated (E ^ len) m (E ^ hi - E ^ lo)

theorem comb_dig (large : 1 < E) {lo hi : Nat} (h : lo ≤ hi) (le : hi ≤ len) (pos : 0 < len) {p : Nat} (hp : p < len * m) :
    dig E (comb E len m lo hi) p = if lo ≤ p % len ∧ p % len < hi then E - 1 else 0 := by
  have hE : 0 < E := by omega
  have hc : p / len < m := Nat.div_lt_of_lt_mul hp
  conv => lhs; rw [← Nat.div_add_mod p len]
  rw [← dig_dig _ _ (Nat.mod_lt _ pos), comb, repeated_dig _ hc, dig_segment large h]
  refine Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.pow_pos hE) (Nat.pow_pos hE)) (Nat.pow_le_pow_right hE le)

/-- A row that is the same everywhere. -/
theorem repeated_row {B : Nat} (hB : B < E ^ len) (pos : 0 < len) {p : Nat} (hp : p < len * m) : dig E (repeated (E ^ len) m B) p = dig E B (p % len) := by
  conv => lhs; rw [← Nat.div_add_mod p len]
  rw [← dig_dig _ _ (Nat.mod_lt _ pos), repeated_dig hB (Nat.div_lt_of_lt_mul hp)]
end

section
variable {b len m : Nat}

/-- **What a mask leaves.** -/
theorem mask_dig (hb : 0 < b) (X : Nat) {lo hi : Nat} (h : lo ≤ hi) (le : hi ≤ len) (pos : 0 < len) {p : Nat} (hp : p < len * m) :
    dig (2 ^ b) (Nat.land X (comb (2 ^ b) len m lo hi)) p = if lo ≤ p % len ∧ p % len < hi then dig (2 ^ b) X p else 0 := by
  have large : 1 < 2 ^ b := Nat.one_lt_two_pow (by omega)
  have d := comb_dig (m := m) large h le pos hp
  split
  · next c => rw [if_pos c] at d; exact dig_full d
  · next c =>
    rw [if_neg c] at d; rw [dig_and, d]
    exact Nat.and_zero _

theorem mask_le (X Y : Nat) : Nat.land X Y ≤ X := Nat.and_le_left
end
end LerProof
