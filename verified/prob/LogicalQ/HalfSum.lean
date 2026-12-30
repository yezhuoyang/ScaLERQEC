import LogicalQ.FarErrors
import LogicalQ.HalfHit
import Mathlib.Data.Finset.SymmDiff
/-!
# How likely it is that half of a set happens

The place `i` has an error with the probability `r i`, and `chance r univ T` is the probability of exactly the errors `T`.

* `hit`: at least `k` of the places `z` have an error; `hit_two`: the same for two sets without a common place.
* `half_two`: at least half of each of the two.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {r : ι → ℝ} {p : ℝ} {z z' : Finset ι} {k k' : ℕ}

/-- The sum over all `k` places of `z`, of the probability that they all have an error. -/
noncomputable def hits (r : ι → ℝ) (z : Finset ι) (k : ℕ) : ℝ := ∑ x ∈ z.powersetCard k, ∏ i ∈ x, r i

theorem hits_nonneg (h0 : ∀ i, 0 ≤ r i) : 0 ≤ hits r z k := sum_nonneg fun _ _ => prod_nonneg fun i _ => h0 i

theorem hits_same (rate : ∀ i ∈ z, r i = p) : hits r z k = (#z).choose k * p ^ k := by
  rw [hits, sum_congr rfl fun x hx => by rw [prod_congr rfl fun i hi => rate i ((mem_powersetCard.1 hx).1 hi), prod_const, (mem_powersetCard.1 hx).2], sum_const, card_powersetCard,
    nsmul_eq_mul]

theorem hit_two (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) (apart : Disjoint z z') :
    ∑ T ∈ univ.filter (fun T : Finset ι => k ≤ #(T ∩ z) ∧ k' ≤ #(T ∩ z')), chance r univ T ≤ hits r z k * hits r z' k' := by
  have cover : univ.filter (fun T : Finset ι => k ≤ #(T ∩ z) ∧ k' ≤ #(T ∩ z')) ⊆ (z.powersetCard k ×ˢ z'.powersetCard k').biUnion fun A => univ.powerset.filter (A.1 ∪ A.2 ⊆ ·) := fun T hT => by
    obtain ⟨-, a, b⟩ := mem_filter.1 hT
    obtain ⟨A, hA, cA⟩ := exists_subset_card_eq a
    obtain ⟨B, hB, cB⟩ := exists_subset_card_eq b
    exact mem_biUnion.2 ⟨(A, B), mem_product.2 ⟨mem_powersetCard.2 ⟨hA.trans inter_subset_right, cA⟩, mem_powersetCard.2 ⟨hB.trans inter_subset_right, cB⟩⟩,
      mem_filter.2 ⟨by simp, union_subset (hA.trans inter_subset_left) (hB.trans inter_subset_left)⟩⟩
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  refine (sum_le_sum_of_subset_of_nonneg cover fun T _ _ => pos T).trans ((sum_all_le pos _ _).trans (le_of_eq ?_))
  rw [hits, hits, sum_mul_sum, ← sum_product']
  refine sum_congr rfl fun A hA => ?_
  obtain ⟨a, b⟩ := mem_product.1 hA
  rw [mem_powersetCard] at a b
  rw [chance_above r (subset_univ _), prod_union (disjoint_of_subset_left a.1 (disjoint_of_subset_right b.1 apart))]

theorem hit (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) : ∑ T ∈ univ.filter (fun T : Finset ι => k ≤ #(T ∩ z)), chance r univ T ≤ hits r z k := by
  have := hit_two (z := z) (z' := ∅) (k := k) (k' := 0) h0 h1 (disjoint_empty_right _)
  simpa [hits] using this

/-- Two sets, both at least half hit. -/
theorem half_two (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) (apart : Disjoint z z') :
    ∑ T ∈ univ.filter (fun T : Finset ι => #z ≤ 2 * #(T ∩ z) ∧ #z' ≤ 2 * #(T ∩ z')), chance r univ T ≤ hits r z ((#z + 1) / 2) * hits r z' ((#z' + 1) / 2) := by
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  refine (sum_le_sum_of_subset_of_nonneg (t := univ.filter fun T : Finset ι => (#z + 1) / 2 ≤ #(T ∩ z) ∧ (#z' + 1) / 2 ≤ #(T ∩ z')) (fun T hT => ?_) fun T _ _ => pos T).trans
    (hit_two h0 h1 apart)
  obtain ⟨-, a, b⟩ := mem_filter.1 hT
  exact mem_filter.2 ⟨mem_univ _, by omega, by omega⟩

/-- All halves of a set, and one of each pair of them. -/
theorem halves_le (h0 : 0 ≤ p) (N : ℕ) : ((N.choose ((N + 1) / 2) : ℕ) : ℝ) * p ^ ((N + 1) / 2) ≤ 2 * half p N := by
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
end LogicalQ.Layers.Far
