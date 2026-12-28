import LogicalQ.FarErrors
import LogicalQ.HalfHit
import Mathlib.Data.Finset.SymmDiff
/-!
# How likely it is that half of a set happens

All places have an error with the probability `p`, and `chance p univ T` is the probability of exactly the errors `T`.

* `hit`: at least `k` of the places `z` have an error; `hit_two`: the same for two sets without a common place.
* `half_two`: at least half of each of the two.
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
end LogicalQ.Layers.Far
