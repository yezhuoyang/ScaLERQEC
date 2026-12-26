import ScalerProb.Runs
import ScalerProb.Words

/-!
# The laws of the sampler's alias tables

`Alias.lean` counts words. Here the counts become probabilities: a uniformly random word makes `Model.pick`
return an outcome with exactly the integer weight that `alias.hpp` has checked, and `Model.event` a uniformly
random row that is independent of it.
-/

namespace ScalerProb

open Finset ScalerCore
open scoped ENNReal NNReal

variable {α β : Type*}

/-- `smask = chunk_ - 1`, for a chunk of `2^m` shots. -/
def rowMask (m : ℕ) : UInt64 := UInt64.ofNat (2 ^ m - 1)

theorem rowMask_toNat {m : ℕ} (h : m ≤ 24) : (rowMask m).toNat = 2 ^ m - 1 :=
  UInt64.toNat_ofNat_of_lt' (by have := Nat.pow_le_pow_right two_pos h; simp only [UInt64.size]; omega)

/-- A uniformly random one of `2^m` rows, and an independent column with law `p`. -/
noncomputable def withRow (m : ℕ) (p : PMF ℕ) : PMF (ℕ × ℕ) :=
  (PMF.uniformOfFintype (Fin (2 ^ m))).bind fun ρ => p.map fun c => ((ρ : ℕ), c)

theorem tv_withRow_le (m : ℕ) (p q : PMF ℕ) : tv (withRow m p) (withRow m q) ≤ tv p q := by
  refine (tv_bind_le ..).trans ?_
  rw [tv_self, zero_add]
  calc _ ≤ ∑' ρ, PMF.uniformOfFintype (Fin (2 ^ m)) ρ * tv p q :=
        ENNReal.tsum_le_tsum fun ρ => mul_le_mul_right (tv_map_le ..) _
    _ = _ := by rw [ENNReal.tsum_mul_right, PMF.tsum_coe, one_mul]

theorem chi2_withRow_le (m : ℕ) (p q : PMF ℕ) : chi2 (withRow m p) (withRow m q) ≤ chi2 p q := by
  have h : second (withRow m p) (withRow m q) ≤ 1 * second p q :=
    second_bind_le' (second_self _).le fun ρ => second_map_le ..
  rw [one_mul, second_eq, second_eq] at h
  exact (ENNReal.add_le_add_iff_right ENNReal.one_ne_top).1 h

/-- An alias table of the sampler, `Alias` in `alias.hpp`. `alias_table` builds `2^k` slots, `poisson_table` sets
`lo`, the smallest outcome; tables of columns have `lo = 0`. -/
structure Alias where
  k : ℕ
  /-- `threshold << 24 | alias` -/
  slots : Array UInt64
  shift : UInt64
  lo : UInt64
  one_le : 1 ≤ k
  le_max : k ≤ 23
  size : slots.size = 2 ^ k
  shift_eq : shift.toNat = 64 - k
  no_wrap : lo.toNat + 2 ^ 24 ≤ 2 ^ 64

/-- What `pack` in `sampler.cpp` makes: `size` columns, which touch only words of one row. -/
structure Packed (cols : Model.Columns) (size words : ℕ) : Prop where
  has : ∀ c < size, cols.Has c
  /-- Padding is in word 0. -/
  fits : cols.Fits words
  word_size : cols.word.size < 2 ^ 64
  mask_size : cols.mask.size < 2 ^ 64
  /-- `uint32_t words` in `Layout` -/
  words_lt : words < 2 ^ 32

namespace Alias

/-- The outcome for the random word `r`. -/
def pick (t : Alias) (r : UInt64) : ℕ := (t.lo + Model.pick t.slots t.shift r).toNat

/-- The law of the outcome, for a uniformly random word. -/
noncomputable def law (t : Alias) : PMF ℕ := (PMF.uniformOfFintype UInt64).map t.pick

theorem uniform_map_apply [Fintype α] [Nonempty α] [DecidableEq β] (f : α → β) (b : β) :
    (PMF.uniformOfFintype α).map f b = #{a | f a = b} / (Fintype.card α : ℝ≥0∞) := by
  classical
  rw [PMF.map_apply, tsum_fintype]
  simp only [PMF.uniformOfFintype_apply, eq_comm (a := b), ← sum_filter, sum_const, nsmul_eq_mul,
    div_eq_mul_inv]

theorem pow_mul_div_pow {a b n : ℕ} (h : a + b = n) (w : ℕ) :
    ((2 ^ a * w : ℕ) : ℝ≥0∞) / ((2 ^ n : ℕ) : ℝ≥0∞) = w / 2 ^ b := by
  rw [← h, pow_add, Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  exact ENNReal.mul_div_mul_left _ _ (pow_ne_zero _ two_ne_zero) (ENNReal.pow_ne_top ENNReal.ofNat_ne_top)

theorem pick_lt (t : Alias) (r : UInt64) : (Model.pick t.slots t.shift r).toNat < 2 ^ 24 := by
  have h := event_eq (tab := t.slots) (m := 0) (smask := 0) t.one_le t.shift_eq rfl r
  have h2 : (Model.pick t.slots t.shift r).toNat = (Model.event t.slots t.shift 0 r).2 := rfl
  rw [h2, h]
  dsimp only
  have h3 : r.toNat / 2 ^ (64 - t.k) < 2 ^ 24 := by
    rw [Nat.div_lt_iff_lt_mul (by positivity), ← pow_add]
    exact r.toNat_lt.trans_le (Nat.pow_le_pow_right two_pos (by have := t.le_max; omega))
  split_ifs
  · exact h3
  · rw [aliasOf, UInt64.toNat_and]
    exact Nat.and_lt_two_pow _ (by decide)

theorem pick_eq (t : Alias) (r : UInt64) : t.pick r = t.lo.toNat + (Model.pick t.slots t.shift r).toNat := by
  rw [pick, UInt64.toNat_add]
  exact Nat.mod_eq_of_lt (by have := t.pick_lt r; have := t.no_wrap; omega)

/-- **T4 as a law.** Outcome `lo + c` has probability `weight slots c / 2^(k+40)`. -/
theorem law_apply (t : Alias) (n : ℕ) :
    t.law n = if t.lo.toNat ≤ n then (weight t.slots (n - t.lo.toNat) : ℝ≥0∞) / 2 ^ (t.k + 40) else 0 := by
  rw [law, uniform_map_apply, card_uint64]
  simp only [pick_eq]
  split_ifs with h
  · have hc := card_event (m := 0) (smask := 0) (ρ := 0) t.one_le (by have := t.le_max; omega) t.size t.shift_eq rfl
      (by simp) (n - t.lo.toNat)
    have h' : #{r : UInt64 | t.lo.toNat + (Model.pick t.slots t.shift r).toNat = n} =
        2 ^ (24 - t.k) * weight t.slots (n - t.lo.toNat) := by
      rw [Nat.sub_zero] at hc
      rw [← hc]
      refine congrArg card (filter_congr fun r _ => ?_)
      simp only [Model.event, UInt64.and_zero, UInt64.toNat_zero, Prod.mk.injEq, true_and]
      omega
    rw [h', pow_mul_div_pow (b := t.k + 40) (by have := t.le_max; omega)]
  · rw [filter_false_of_mem fun r _ => by omega]
    simp

/-- **T4 with the row.** The row of an event is uniform, and independent of its column. -/
theorem map_event (t : Alias) (hlo : t.lo = 0) {m : ℕ} (hm : t.k + m ≤ 24) :
    (PMF.uniformOfFintype UInt64).map (Model.event t.slots t.shift (rowMask m)) = withRow m t.law := by
  classical
  have hmask := rowMask_toNat (m := m) (by omega)
  ext ⟨ρ, c⟩
  have h : ∀ ρ' : Fin (2 ^ m), (t.law.map fun c => ((ρ' : ℕ), c)) (ρ, c) = if (ρ' : ℕ) = ρ then t.law c else 0 :=
    fun ρ' => by
      rw [PMF.map_apply]
      split_ifs with hρ
      · rw [tsum_eq_single c fun c' hc => by simp [hc.symm]]; simp [hρ]
      · exact ENNReal.tsum_eq_zero.2 fun c' => if_neg fun h => hρ (Prod.mk.inj h).1.symm
  rw [uniform_map_apply, card_uint64, withRow, PMF.bind_apply, tsum_fintype]
  simp only [h, PMF.uniformOfFintype_apply, Fintype.card_fin]
  by_cases hρ : ρ < 2 ^ m
  · rw [card_event t.one_le hm t.size t.shift_eq hmask hρ, sum_eq_single (⟨ρ, hρ⟩ : Fin (2 ^ m))
      (fun ρ' _ hne => by rw [if_neg fun h => hne (Fin.ext h), mul_zero]) (by simp), if_pos rfl, law_apply, hlo,
      UInt64.toNat_zero, if_pos (Nat.zero_le _), Nat.sub_zero, pow_mul_div_pow (b := m + (t.k + 40)) (by omega), pow_add,
      ENNReal.div_eq_inv_mul,
      ENNReal.mul_inv (by simp) (by simp), mul_assoc, ENNReal.div_eq_inv_mul]
    push_cast
    rfl
  · rw [sum_eq_zero fun ρ' _ => by rw [if_neg (show (ρ' : ℕ) ≠ ρ from fun h => hρ (h ▸ ρ'.2)), mul_zero],
      filter_false_of_mem]
    · simp
    · intro r _ h
      rw [event_eq t.one_le t.shift_eq hmask, Prod.mk.injEq] at h
      exact hρ (h.1 ▸ Nat.mod_lt _ (by positivity))

end Alias

/-! ### Tables of columns -/

theorem map_val_ne_zero {n : ℕ} {rate : Fin n → ℝ≥0} (some_rate : ∑ c, rate c ≠ 0) {c : ℕ} (hc : c < n)
    (h : rate ⟨c, hc⟩ ≠ 0) : (eventLaw rate some_rate).map Fin.val c ≠ 0 := by
  classical
  rw [PMF.map_apply]
  refine ne_of_gt (lt_of_lt_of_le ?_ (ENNReal.le_tsum (⟨c, hc⟩ : Fin n)))
  rw [if_pos rfl, pos_iff_ne_zero, eventLaw_apply]
  exact ENNReal.div_ne_zero.2 ⟨by simpa using h, ENNReal.coe_ne_top⟩

/-- A table that draws only columns with positive rates has a finite chi-squared distance from the exact law. -/
theorem chi2_table_ne_top (t : Alias) (lo : t.lo = 0) {n : ℕ} {rate : Fin n → ℝ≥0} (some_rate : ∑ c, rate c ≠ 0)
    (drawn : ∀ c, weight t.slots c ≠ 0 → ∃ h : c < n, rate ⟨c, h⟩ ≠ 0) :
    chi2 t.law ((eventLaw rate some_rate).map Fin.val) ≠ ∞ :=
  chi2_ne_top (range n) fun c hc => by
    rw [Alias.law_apply, lo, UInt64.toNat_zero, if_pos (Nat.zero_le c), Nat.sub_zero] at hc
    obtain ⟨h, hr⟩ := drawn c fun h0 => hc (by rw [h0, Nat.cast_zero, ENNReal.zero_div])
    exact ⟨mem_range.2 h, map_val_ne_zero some_rate h hr⟩

end ScalerProb
