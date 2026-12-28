import LogicalQ.FarErrors
import LogicalQ.HalfHit
import Mathlib.Data.Finset.SymmDiff
/-!
# How likely it is that half of a set happens

All places have an error with the probability `p`, and `chance p univ T` is the probability of exactly the errors `T`.

* `hit`: at least `k` of the places `z` have an error; `hit_two`: the same for two sets without a common place.
* `tie`: at least half of `z`, and `Q`.  If just half of `z` happens, the other half is as likely, and `Q` holds for one of the two at most.  So this is
  at most `half p |z|`, and not twice as much.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℝ} {z z' : Finset ι} {k k' : ℕ}

theorem hit_two (h0 : 0 ≤ p) (h1 : p ≤ 1) (apart : Disjoint z z') :
    ∑ T ∈ univ.filter (fun T : Finset ι => k ≤ #(T ∩ z) ∧ k' ≤ #(T ∩ z')), chance p univ T ≤ (#z).choose k * p ^ k * ((#z').choose k' * p ^ k') := by
  have cover : univ.filter (fun T : Finset ι => k ≤ #(T ∩ z) ∧ k' ≤ #(T ∩ z')) ⊆ (z.powersetCard k ×ˢ z'.powersetCard k').biUnion fun A => univ.powerset.filter (A.1 ∪ A.2 ⊆ ·) := fun T hT => by
    obtain ⟨-, a, b⟩ := mem_filter.1 hT
    obtain ⟨A, hA, cA⟩ := exists_subset_card_eq a
    obtain ⟨B, hB, cB⟩ := exists_subset_card_eq b
    exact mem_biUnion.2 ⟨(A, B), mem_product.2 ⟨mem_powersetCard.2 ⟨hA.trans inter_subset_right, cA⟩, mem_powersetCard.2 ⟨hB.trans inter_subset_right, cB⟩⟩,
      mem_filter.2 ⟨by simp, union_subset (hA.trans inter_subset_left) (hB.trans inter_subset_left)⟩⟩
  have pos : ∀ T, 0 ≤ chance p (univ : Finset ι) T := chance_nonneg h0 h1 _
  refine (sum_le_sum_of_subset_of_nonneg cover fun T _ _ => pos T).trans ((sum_all_le pos _ _).trans (le_of_eq ?_))
  rw [sum_congr rfl (g := fun _ => p ^ k * p ^ k') fun A hA => ?_, sum_const, card_product, card_powersetCard, card_powersetCard, nsmul_eq_mul]
  · push_cast; ring
  · obtain ⟨a, b⟩ := mem_product.1 hA
    rw [mem_powersetCard] at a b
    rw [chance_above p (subset_univ _), card_union_of_disjoint (disjoint_of_subset_left a.1 (disjoint_of_subset_right b.1 apart)), a.2, b.2, pow_add]

theorem hit (h0 : 0 ≤ p) (h1 : p ≤ 1) : ∑ T ∈ univ.filter (fun T : Finset ι => k ≤ #(T ∩ z)), chance p univ T ≤ (#z).choose k * p ^ k := by
  have := hit_two (z := z) (z' := ∅) (k := k) (k' := 0) h0 h1 (disjoint_empty_right _)
  simpa using this

/-- Two sets, both at least half hit. -/
theorem half_two (h0 : 0 ≤ p) (h1 : p ≤ 1) (apart : Disjoint z z') :
    ∑ T ∈ univ.filter (fun T : Finset ι => #z ≤ 2 * #(T ∩ z) ∧ #z' ≤ 2 * #(T ∩ z')), chance p univ T ≤ 2 * half p #z * (2 * half p #z') := by
  have pos : ∀ T, 0 ≤ chance p (univ : Finset ι) T := chance_nonneg h0 h1 _
  have few : ∀ N, ((N.choose ((N + 1) / 2) : ℕ) : ℝ) * p ^ ((N + 1) / 2) ≤ 2 * half p N := fun N => by
    have : N.choose ((N + 1) / 2) ≤ 2 * (2 * ((N + 1) / 2) - 1).choose ((N + 1) / 2) := by
      rcases Nat.even_or_odd' N with ⟨h, rfl | rfl⟩
      · rw [show (2 * h + 1) / 2 = h by omega]
        cases h with
        | zero => simp
        | succ h =>
          rw [show 2 * (h + 1) - 1 = 2 * h + 1 by omega, show 2 * (h + 1) = (2 * h + 1) + 1 by ring, Nat.choose_succ_succ, ← Nat.choose_symm_half h, Nat.succ_eq_add_one]
          omega
      · rw [show (2 * h + 1 + 1) / 2 = h + 1 by omega, show 2 * (h + 1) - 1 = 2 * h + 1 by omega]; omega
    rw [half, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast this) (by positivity)
  refine (sum_le_sum_of_subset_of_nonneg (t := univ.filter fun T : Finset ι => (#z + 1) / 2 ≤ #(T ∩ z) ∧ (#z' + 1) / 2 ≤ #(T ∩ z')) (fun T hT => ?_) fun T _ _ => pos T).trans
    ((hit_two h0 h1 apart).trans (mul_le_mul (few _) (few _) (by positivity) (mul_nonneg (by norm_num) (half_pos h0 _))))
  obtain ⟨-, a, b⟩ := mem_filter.1 hT
  exact mem_filter.2 ⟨mem_univ _, by omega, by omega⟩

open Classical in
/-- **At least half of `z`, and only one of two halves.** -/
theorem tie (h0 : 0 ≤ p) (h1 : p ≤ 1) {Q : Finset ι → Prop} (one : ∀ T, Q T → ¬ Q (symmDiff T z)) :
    ∑ T ∈ univ.filter (fun T : Finset ι => #z ≤ 2 * #(T ∩ z) ∧ Q T), chance p univ T ≤ half p #z := by
  have pos : ∀ T, 0 ≤ chance p (univ : Finset ι) T := chance_nonneg h0 h1 _
  rcases Nat.even_or_odd' #z with ⟨h, e | e⟩
  · rcases z.eq_empty_or_nonempty with rfl | ⟨a, ha⟩
    · rw [card_empty, show half p 0 = 1 by simp [half], ← chance_all p (univ : Finset ι), powerset_univ]
      exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun T _ _ => pos T
    -- without the place `a`
    have less : #(z.erase a) = 2 * h - 1 := by rw [card_erase_of_mem ha, e]
    have h2 : 0 < h := by have := card_pos.2 ⟨a, ha⟩; omega
    have goal := hit (ι := ι) (z := z.erase a) (k := h) h0 h1
    rw [less] at goal
    have value : half p #z = (2 * h - 1).choose h * p ^ h := by rw [half, e, show (2 * h + 1) / 2 = h by omega]
    rw [value]
    refine le_trans ?_ goal
    have wo : ∀ T : Finset ι, #(T ∩ z.erase a) + (if a ∈ T then 1 else 0) = #(T ∩ z) := fun T => by
      rw [inter_erase]
      split
      · rename_i t; exact card_erase_add_one (mem_inter.2 ⟨t, ha⟩)
      · rename_i t; rw [erase_eq_of_notMem fun x => t (mem_inter.1 x).1, add_zero]
    have meet : ∀ T : Finset ι, #(symmDiff T z ∩ z) + #(T ∩ z) = 2 * h := fun T => by
      have : symmDiff T z ∩ z = z \ T := by ext i; simp only [mem_inter, mem_symmDiff, mem_sdiff]; tauto
      rw [this, inter_comm, ← e]; exact card_sdiff_add_card_inter z T
    have all : ∀ T : Finset ι, 2 * #(T ∩ z) = 2 * h → #(symmDiff T z) = #T := fun T c => by
      have a1 : #(symmDiff T z) = #(T \ z) + #(z \ T) := card_union_of_disjoint disjoint_sdiff_sdiff
      have a2 := card_sdiff_add_card_inter T z
      have a3 := card_sdiff_add_card_inter z T
      rw [inter_comm] at a3
      omega
    -- if just half of `z` happens, and `a`, then take the other half
    set φ : Finset ι → Finset ι := fun T => if a ∈ T ∧ #(T ∩ z) = h then symmDiff T z else T with hφ
    have moved : ∀ T, a ∈ T ∧ #(T ∩ z) = h → φ T = symmDiff T z := fun T c => if_pos c
    have stays : ∀ T, ¬ (a ∈ T ∧ #(T ∩ z) = h) → φ T = T := fun T c => if_neg c
    have inj : Set.InjOn φ (univ.filter fun T : Finset ι => #z ≤ 2 * #(T ∩ z) ∧ Q T : Finset (Finset ι)) := fun S hS T hT eq => by
      obtain ⟨-, -, qS⟩ := mem_filter.1 hS
      obtain ⟨-, -, qT⟩ := mem_filter.1 hT
      by_cases cS : a ∈ S ∧ #(S ∩ z) = h <;> by_cases cT : a ∈ T ∧ #(T ∩ z) = h
      · rw [moved S cS, moved T cT] at eq; exact symmDiff_left_injective z eq
      · rw [moved S cS, stays T cT] at eq; exact absurd (eq ▸ qT) (one S qS)
      · rw [stays S cS, moved T cT] at eq; exact absurd (eq ▸ qS) (one T qT)
      · rwa [stays S cS, stays T cT] at eq
    calc _ = ∑ T ∈ univ.filter (fun T : Finset ι => #z ≤ 2 * #(T ∩ z) ∧ Q T), chance p univ (φ T) := sum_congr rfl fun T _ => by
          by_cases c : a ∈ T ∧ #(T ∩ z) = h
          · rw [moved T c, chance, chance, all T (by rw [c.2])]
          · rw [stays T c]
      _ = ∑ T ∈ (univ.filter fun T : Finset ι => #z ≤ 2 * #(T ∩ z) ∧ Q T).image φ, chance p univ T := (sum_image inj).symm
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun S hS => ?_) fun T _ _ => pos T
    obtain ⟨T, hT, rfl⟩ := mem_image.1 hS
    obtain ⟨-, t1, -⟩ := mem_filter.1 hT
    refine mem_filter.2 ⟨mem_univ _, ?_⟩
    by_cases c : a ∈ T ∧ #(T ∩ z) = h
    · rw [moved T c]
      have := wo (symmDiff T z)
      rw [if_neg fun x => by rcases mem_symmDiff.1 x with x | x <;> tauto] at this
      have := meet T
      omega
    · rw [stays T c]
      have := wo T
      by_cases t : a ∈ T
      · rw [if_pos t] at this
        have : #(T ∩ z) ≠ h := fun x => c ⟨t, x⟩
        omega
      · rw [if_neg t] at this; omega
  · have goal := hit (ι := ι) (z := z) (k := h + 1) h0 h1
    rw [half, e, show (2 * h + 1 + 1) / 2 = h + 1 by omega, show 2 * (h + 1) - 1 = 2 * h + 1 by omega]
    rw [e] at goal
    refine le_trans (sum_le_sum_of_subset_of_nonneg (fun T hT => ?_) fun T _ _ => pos T) goal
    obtain ⟨-, t1, -⟩ := mem_filter.1 hT
    exact mem_filter.2 ⟨mem_univ _, by omega⟩
end LogicalQ.Layers.Far
