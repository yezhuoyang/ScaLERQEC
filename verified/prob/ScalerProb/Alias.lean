import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import ScalerCore.Model

/-!
# T4: what an alias table draws

The kernels turn one random word into an outcome with `Model.pick` (printed as C in `scaler_kernel.h`),
and into a row and an outcome with `Model.event`. Here we count the words that give each result.
-/

namespace ScalerProb

open Finset ScalerCore

/-- There are `2^64` words. -/
instance : Fintype UInt64 :=
  Fintype.ofEquiv (Fin (2 ^ 64)) ⟨UInt64.ofFin, UInt64.toFin, fun _ => rfl, fun _ => rfl⟩

theorem card_uint64 : Fintype.card UInt64 = 2 ^ 64 :=
  (Fintype.ofEquiv_card _).trans (Fintype.card_fin _)

/-- The threshold of a slot: `slots[s] >> 24` in `alias.hpp`. -/
def threshold (z : UInt64) : ℕ := (z >>> 24).toNat

/-- The alias of a slot: `slots[s] & kAliasMask` in `alias.hpp`. -/
def aliasOf (z : UInt64) : ℕ := (z &&& 0xffffff).toNat

/-- The integer weight of outcome `c`: what `alias_table` in `alias.hpp` adds up in `got[c]` when it
checks a finished table. -/
def weight (tab : Array UInt64) (c : ℕ) : ℕ :=
  ∑ s ∈ range tab.size,
    ((if s = c then threshold (tab.getD s 0) else 0) +
      if aliasOf (tab.getD s 0) = c then 2 ^ 40 - threshold (tab.getD s 0) else 0)

theorem threshold_lt (z : UInt64) : threshold z < 2 ^ 40 := by
  have := z.toNat_lt
  rw [threshold, UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow,
    show (UInt64.toNat 24 % 64) = 24 from rfl]
  omega

/-! ### Cutting a word into its four fields -/

/-- The word whose top `k` bits are `s`, whose bits `40 … 40+m-1` are `ρ` and whose low 40 bits are
`l`; the `g` bits between them are `y`. -/
def glue (g m : ℕ) (s y ρ l : ℕ) : ℕ := ((s * 2 ^ g + y) * 2 ^ m + ρ) * 2 ^ 40 + l

theorem mul_add_div_of_lt {a b r : ℕ} (h : r < b) : (a * b + r) / b = a := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt h, Nat.add_zero]

variable {k g m s y ρ l : ℕ}

theorem glue_lt (h : k + g + m = 24) (hs : s < 2 ^ k) (hy : y < 2 ^ g) (hρ : ρ < 2 ^ m)
    (hl : l < 2 ^ 40) : glue g m s y ρ l < 2 ^ 64 := by
  have h1 : s * 2 ^ g + y < 2 ^ (k + g) := by
    rw [pow_add]; nlinarith [Nat.succ_le_of_lt hs]
  have h2 : (s * 2 ^ g + y) * 2 ^ m + ρ < 2 ^ 24 := by
    rw [← h, pow_add _ (k + g)]; nlinarith [Nat.succ_le_of_lt h1]
  unfold glue
  omega

theorem glue_low (hl : l < 2 ^ 40) : glue g m s y ρ l % 2 ^ 40 = l :=
  Nat.mul_add_mod_of_lt hl

theorem glue_row (hρ : ρ < 2 ^ m) (hl : l < 2 ^ 40) : glue g m s y ρ l / 2 ^ 40 % 2 ^ m = ρ := by
  rw [glue, mul_add_div_of_lt hl, Nat.mul_add_mod_of_lt hρ]

theorem glue_gap (hy : y < 2 ^ g) (hρ : ρ < 2 ^ m) (hl : l < 2 ^ 40) :
    glue g m s y ρ l / 2 ^ 40 / 2 ^ m % 2 ^ g = y := by
  rw [glue, mul_add_div_of_lt hl, mul_add_div_of_lt hρ, Nat.mul_add_mod_of_lt hy]

theorem glue_slot (h : k + g + m = 24) (hy : y < 2 ^ g) (hρ : ρ < 2 ^ m) (hl : l < 2 ^ 40) :
    glue g m s y ρ l / 2 ^ (64 - k) = s := by
  rw [show 64 - k = 40 + m + g by omega, pow_add, pow_add, ← Nat.div_div_eq_div_mul,
    ← Nat.div_div_eq_div_mul, glue, mul_add_div_of_lt hl, mul_add_div_of_lt hρ, mul_add_div_of_lt hy]

/-- `Model.event` in terms of the fields of the word. -/
theorem event_eq {tab : Array UInt64} {shift smask : UInt64} (hk : 1 ≤ k)
    (hshift : shift.toNat = 64 - k) (hmask : smask.toNat = 2 ^ m - 1) (r : UInt64) :
    Model.event tab shift smask r = (r.toNat / 2 ^ 40 % 2 ^ m,
      if r.toNat % 2 ^ 40 < threshold (tab.getD (r.toNat / 2 ^ (64 - k)) 0) then r.toNat / 2 ^ (64 - k)
      else aliasOf (tab.getD (r.toNat / 2 ^ (64 - k)) 0)) := by
  have hslot : (r >>> shift).toNat = r.toNat / 2 ^ (64 - k) := by
    rw [UInt64.toNat_shiftRight, hshift, Nat.mod_eq_of_lt (by omega), Nat.shiftRight_eq_div_pow]
  have hlow : (r &&& (0xffffffffff : UInt64)).toNat = r.toNat % 2 ^ 40 := by
    rw [UInt64.toNat_and, show UInt64.toNat 0xffffffffff = 2 ^ 40 - 1 from rfl,
      Nat.and_two_pow_sub_one_eq_mod]
  have hrow : ((r >>> 40) &&& smask).toNat = r.toNat / 2 ^ 40 % 2 ^ m := by
    rw [UInt64.toNat_and, hmask, Nat.and_two_pow_sub_one_eq_mod, UInt64.toNat_shiftRight,
      show (UInt64.toNat 40 % 64) = 40 from rfl, Nat.shiftRight_eq_div_pow]
  simp only [Model.event, Model.pick, hrow, UInt64.lt_iff_toNat_lt, hlow, hslot, threshold, aliasOf,
    apply_ite UInt64.toNat]

/-! ### Counting -/

/-- Of the `N` values of the low bits, `t` select the slot itself and the others its alias. -/
theorem sum_low (s a c t N : ℕ) (h : t ≤ N) :
    (∑ l ∈ range N, if (if l < t then s else a) = c then 1 else 0) =
      (if s = c then t else 0) + if a = c then N - t else 0 := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [sum_range_add]
  congr 1
  · rw [sum_congr rfl (g := fun _ => if s = c then 1 else 0) fun l hl => by
      rw [if_pos (mem_range.1 hl)]]
    split_ifs <;> simp
  · rw [sum_congr rfl (g := fun _ => if a = c then 1 else 0) fun l _ => by
      rw [if_neg (Nat.not_lt.2 (Nat.le_add_right t l))]]
    split_ifs <;> simp

/-- **T4.** Take a table of `2^k` slots (`Alias::slots`), the shift `64 - k` (`Alias::shift`) and the
row mask `2^m - 1` (`smask = chunk_ - 1`), with `k + m ≤ 24`, so that the slot bits and the row bits of
a word do not overlap. Then among all `2^64` words, exactly `2^(24-k-m) · weight tab c` give row `ρ` and
outcome `c`, for every row `ρ < 2^m`. So the row is uniform, the outcome has probability
`weight tab c / 2^(k+40)`, and the two are independent. -/
theorem card_event {tab : Array UInt64} {shift smask : UInt64} (hk : 1 ≤ k) (hkm : k + m ≤ 24)
    (hsize : tab.size = 2 ^ k) (hshift : shift.toNat = 64 - k) (hmask : smask.toNat = 2 ^ m - 1)
    (hρ : ρ < 2 ^ m) (c : ℕ) :
    #{r : UInt64 | Model.event tab shift smask r = (ρ, c)} = 2 ^ (24 - k - m) * weight tab c := by
  obtain ⟨g, hg⟩ : ∃ g, k + g + m = 24 := ⟨24 - k - m, by omega⟩
  rw [show 24 - k - m = g by omega, card_filter]
  let e : (Fin (2 ^ k) × Fin (2 ^ g)) × (Fin (2 ^ m) × Fin (2 ^ 40)) → UInt64 := fun x =>
    UInt64.ofNat (glue g m x.1.1 x.1.2 x.2.1 x.2.2)
  have hR : ∀ x, (e x).toNat = glue g m x.1.1 x.1.2 x.2.1 x.2.2 := fun x =>
    UInt64.toNat_ofNat_of_lt' (glue_lt hg x.1.1.2 x.1.2.2 x.2.1.2 x.2.2.2)
  have he : Function.Bijective e := by
    refine (Fintype.bijective_iff_injective_and_card e).2 ⟨fun x x' h => ?_, ?_⟩
    · have h := congrArg UInt64.toNat h
      rw [hR, hR] at h
      have h1 := congrArg (· / 2 ^ (64 - k)) h
      have h2 := congrArg (· / 2 ^ 40 / 2 ^ m % 2 ^ g) h
      have h3 := congrArg (· / 2 ^ 40 % 2 ^ m) h
      have h4 := congrArg (· % 2 ^ 40) h
      simp only [glue_slot hg x.1.2.2 x.2.1.2 x.2.2.2, glue_slot hg x'.1.2.2 x'.2.1.2 x'.2.2.2] at h1
      simp only [glue_gap x.1.2.2 x.2.1.2 x.2.2.2, glue_gap x'.1.2.2 x'.2.1.2 x'.2.2.2] at h2
      simp only [glue_row x.2.1.2 x.2.2.2, glue_row x'.2.1.2 x'.2.2.2] at h3
      simp only [glue_low x.2.2.2, glue_low x'.2.2.2] at h4
      exact Prod.ext (Prod.ext (Fin.ext h1) (Fin.ext h2)) (Prod.ext (Fin.ext h3) (Fin.ext h4))
    · rw [card_uint64]
      simp only [Fintype.card_prod, Fintype.card_fin, ← pow_add]
      congr 1
      omega
  have key : ∀ x : (Fin (2 ^ k) × Fin (2 ^ g)) × (Fin (2 ^ m) × Fin (2 ^ 40)),
      (if Model.event tab shift smask (e x) = (ρ, c) then 1 else 0) =
        if (x.2.1 : ℕ) = ρ then
          (if (if (x.2.2 : ℕ) < threshold (tab.getD x.1.1 0) then (x.1.1 : ℕ)
            else aliasOf (tab.getD x.1.1 0)) = c then 1 else 0) else 0 := by
    intro x
    rw [event_eq hk hshift hmask, hR, glue_slot hg x.1.2.2 x.2.1.2 x.2.2.2,
      glue_row x.2.1.2 x.2.2.2, glue_low x.2.2.2]
    simp only [Prod.mk.injEq, ite_and]
  rw [← he.sum_comp fun r => if Model.event tab shift smask r = (ρ, c) then 1 else 0]
  simp only [key, Fintype.sum_prod_type]
  have inner : ∀ s : Fin (2 ^ k), (∑ ρ' : Fin (2 ^ m), ∑ l : Fin (2 ^ 40), if (ρ' : ℕ) = ρ then
      (if (if (l : ℕ) < threshold (tab.getD s 0) then (s : ℕ) else aliasOf (tab.getD s 0)) = c then 1
        else 0) else 0) = (if (s : ℕ) = c then threshold (tab.getD s 0) else 0) +
          if aliasOf (tab.getD s 0) = c then 2 ^ 40 - threshold (tab.getD s 0) else 0 := by
    intro s
    rw [sum_eq_single (⟨ρ, hρ⟩ : Fin (2 ^ m))]
    · simp only [if_true]
      rw [Fin.sum_univ_eq_sum_range (fun l => if (if l < threshold (tab.getD s 0) then (s : ℕ)
        else aliasOf (tab.getD s 0)) = c then 1 else 0) (2 ^ 40)]
      exact sum_low _ _ _ _ _ (threshold_lt _).le
    · intro ρ' _ hne
      have : (ρ' : ℕ) ≠ ρ := fun h => hne (Fin.ext h)
      simp only [this, if_false, sum_const_zero]
    · exact fun h => absurd (mem_univ _) h
  simp only [inner, sum_const, card_univ, Fintype.card_fin, smul_eq_mul, ← mul_sum]
  rw [weight, hsize, ← Fin.sum_univ_eq_sum_range (fun s =>
    (if s = c then threshold (tab.getD s 0) else 0) +
      if aliasOf (tab.getD s 0) = c then 2 ^ 40 - threshold (tab.getD s 0) else 0)]

/-- The case without a row: how many words make `Model.pick` return `c`. -/
theorem card_pick {tab : Array UInt64} {shift : UInt64} (hk : 1 ≤ k) (hk' : k ≤ 24)
    (hsize : tab.size = 2 ^ k) (hshift : shift.toNat = 64 - k) (c : UInt64) :
    #{r : UInt64 | Model.pick tab shift r = c} = 2 ^ (24 - k) * weight tab c.toNat := by
  have h := card_event (m := 0) (smask := 0) (ρ := 0) hk (by omega) hsize hshift rfl (by simp) c.toNat
  rw [Nat.sub_zero] at h
  rw [← h]
  refine congrArg card (filter_congr fun r _ => ?_)
  simp only [Model.event, UInt64.and_zero, UInt64.toNat_zero, Prod.mk.injEq, true_and, UInt64.toNat_inj]

end ScalerProb
