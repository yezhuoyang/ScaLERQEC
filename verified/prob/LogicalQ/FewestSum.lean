import LogicalQ.FarGroups
import LogicalQ.HalfSum
import LogicalQ.RoundCases
/-!
# The sum of the upper end, for answers with the fewest errors

`fewest_sum`: if an answer belongs to a set with the fewest errors, for all sets `T` of at most `t` errors, then the sets for which the answer is not what `T` changes have together
at most the probability `S + (2·S)² + (N choose t + 1)·p^(t + 1)`.  `S` is the sum of `half p |z|` over all smallest unseen sets `z` with at most `2·t` errors.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {N m K : ℕ}

/-- The places of a row of bits. -/
def support (z : Bits N) : Finset (Fin N) := univ.filter fun q => z q ≠ 0

theorem ofSet_support (z : Bits N) : ofSet (support z) = z := by
  have bit : ∀ a : ZMod 2, (if a ≠ 0 then 1 else 0) = a := by decide
  funext q; simp only [ofSet, support, mem_filter, mem_univ, true_and]; exact bit _

theorem wt_ofSet (T : Finset (Fin N)) : wt (ofSet T) = #T := by
  rw [wt]; congr 1; ext q; by_cases h : q ∈ T <;> simp [ofSet, h]

theorem common_ofSet (z : Bits N) (T : Finset (Fin N)) : common z (ofSet T) = #(T ∩ support z) := by
  rw [common]; congr 1; ext q; by_cases h : q ∈ T <;> simp [ofSet, support, h]

theorem ofSet_symmDiff (T : Finset (Fin N)) (z : Bits N) : ofSet (symmDiff T (support z)) = ofSet T + z := by
  have bit : ∀ a : ZMod 2, a ≠ 0 → a = 1 := by decide
  have two : (1 : ZMod 2) + 1 = 0 := by decide
  funext q
  by_cases h : q ∈ T <;> by_cases g : z q = 0
  · simp [ofSet, support, mem_symmDiff, h, g]
  · simp [ofSet, support, mem_symmDiff, h, g, bit _ g, two]
  · simp [ofSet, support, mem_symmDiff, h, g]
  · simp [ofSet, support, mem_symmDiff, h, g, bit _ g]

open Classical in
/-- The cases, where `U` bounds the first one: at least half of a smallest unseen set `z` happens, and the answer is that of the other half. -/
theorem fewest_sum_of {d : Bits N →+ Bits m} {l : Bits N →+ Bits K} {t : ℕ} {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits m → Option (Bits K))
    (promise : ∀ T : Finset (Fin N), #T ≤ t → ∃ C : Finset (Fin N), answer (d (ofSet T)) = some (l (ofSet C)) ∧ d (ofSet C) = d (ofSet T) ∧
      ∀ T' : Finset (Fin N), d (ofSet T') = d (ofSet T) → #C ≤ #T') {U : ℝ}
    (first : ∑ T ∈ univ.filter (fun T : Finset (Fin N) => ∃ z, (Smallest₁ d l z ∧ wt z ≤ 2 * t) ∧ #(support z) ≤ 2 * #(T ∩ support z) ∧ answer (d (ofSet T)) = some (l (ofSet T) + l z)),
      chance p univ T ≤ U) :
    ∑ T ∈ univ.filter (fun T => answer (d (ofSet T)) ≠ some (l (ofSet T))), chance p univ T ≤
      U + (2 * ∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), half p (wt z)) ^ 2 + N.choose (t + 1) * p ^ (t + 1) := by
  set S := univ.filter fun z : Bits N => Smallest₁ d l z ∧ wt z ≤ 2 * t with hS
  have pos : ∀ T, 0 ≤ chance p (univ : Finset (Fin N)) T := chance_nonneg h0 h1 _
  -- the three cases
  have cover : univ.filter (fun T => answer (d (ofSet T)) ≠ some (l (ofSet T))) ⊆
      (univ.filter fun T : Finset (Fin N) => ∃ z, (Smallest₁ d l z ∧ wt z ≤ 2 * t) ∧ #(support z) ≤ 2 * #(T ∩ support z) ∧ answer (d (ofSet T)) = some (l (ofSet T) + l z)) ∪
        ((S ×ˢ S).filter fun x => Disjoint (support x.1) (support x.2)).biUnion
          (fun x => univ.filter fun T => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2)) ∪
        univ.filter fun T => t + 1 ≤ #(T ∩ univ) := fun T hT => by
    have ne := (mem_filter.1 hT).2
    by_cases few : #T ≤ t
    · obtain ⟨C, c1, c2, c3⟩ := promise T few
      obtain ⟨z, z1, z2, z3, z4⟩ := fewest_cases (d := d) (l := l) (T := ofSet T) (C := ofSet C) c2
        (fun T' h => by
          rw [← ofSet_support T'] at h ⊢
          rw [wt_ofSet, wt_ofSet]; exact c3 _ h)
        (fun h => ne (by rw [c1, h]))
      rw [wt_ofSet] at z2
      rw [common_ofSet] at z3
      refine mem_union_left _ (mem_union.2 ?_)
      rcases z4 with z4 | ⟨z', y1, y2, y3, y4⟩
      · exact .inl (mem_filter.2 ⟨mem_univ _, z, ⟨z1, by omega⟩, z3, by rw [c1, z4]⟩)
      · rw [wt_ofSet] at y3
        rw [common_ofSet] at y4
        refine .inr (mem_biUnion.2 ⟨(z, z'), mem_filter.2 ⟨mem_product.2 ⟨mem_filter.2 ⟨mem_univ _, z1, by show wt z ≤ _; omega⟩, mem_filter.2 ⟨mem_univ _, y1, by show wt z' ≤ _; omega⟩⟩, ?_⟩, mem_filter.2 ⟨mem_univ _, z3, y4⟩⟩)
        exact disjoint_left.2 fun q a b => (mem_filter.1 b).2 (y2 q (mem_filter.1 a).2)
    · exact mem_union_right _ (mem_filter.2 ⟨mem_univ _, by rw [inter_univ]; omega⟩)
  refine (sum_le_sum_of_subset_of_nonneg cover fun T _ _ => pos T).trans ((sum_union_le pos _ _).trans (add_le_add ((sum_union_le pos _ _).trans (add_le_add first ?_)) ?_))
  · -- two sets
    refine (sum_all_le pos _ _).trans ?_
    calc _ ≤ ∑ x ∈ (S ×ˢ S).filter fun x => Disjoint (support x.1) (support x.2), 2 * half p (wt x.1) * (2 * half p (wt x.2)) := sum_le_sum fun x hx => half_two h0 h1 (mem_filter.1 hx).2
      _ ≤ ∑ x ∈ S ×ˢ S, 2 * half p (wt x.1) * (2 * half p (wt x.2)) := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun x _ _ =>
          mul_nonneg (mul_nonneg (by norm_num) (half_pos h0 _)) (mul_nonneg (by norm_num) (half_pos h0 _))
      _ = _ := by rw [sum_product, sq, mul_sum, sum_mul_sum]
  · -- more than `t` errors
    have := hit (ι := Fin N) (z := univ) (k := t + 1) h0 h1
    rwa [card_univ, Fintype.card_fin] at this

/-- The answer is that of the other half for one of the two halves at most. -/
theorem other_half {d : Bits N →+ Bits m} {l : Bits N →+ Bits K} (answer : Bits m → Option (Bits K)) {z : Bits N} (small : Unseen d l z) (T : Finset (Fin N))
    (a : answer (d (ofSet T)) = some (l (ofSet T) + l z)) : ¬ answer (d (ofSet (symmDiff T (support z)))) = some (l (ofSet (symmDiff T (support z))) + l z) := fun b => small.logical (by
  rw [ofSet_symmDiff, map_add, map_add, small.closed, add_zero, a, add_assoc, twice, add_zero] at b
  exact add_eq_left.1 (Option.some.inj b))

open Classical in
theorem fewest_sum {d : Bits N →+ Bits m} {l : Bits N →+ Bits K} {t : ℕ} {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits m → Option (Bits K))
    (promise : ∀ T : Finset (Fin N), #T ≤ t → ∃ C : Finset (Fin N), answer (d (ofSet T)) = some (l (ofSet C)) ∧ d (ofSet C) = d (ofSet T) ∧
      ∀ T' : Finset (Fin N), d (ofSet T') = d (ofSet T) → #C ≤ #T') :
    ∑ T ∈ univ.filter (fun T => answer (d (ofSet T)) ≠ some (l (ofSet T))), chance p univ T ≤
      ∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), half p (wt z) +
        (2 * ∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), half p (wt z)) ^ 2 + N.choose (t + 1) * p ^ (t + 1) := by
  have pos : ∀ T, 0 ≤ chance p (univ : Finset (Fin N)) T := chance_nonneg h0 h1 _
  refine fewest_sum_of h0 h1 answer promise ?_
  refine (sum_le_sum_of_subset_of_nonneg (t := (univ.filter fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t).biUnion fun z => univ.filter fun T =>
    #(support z) ≤ 2 * #(T ∩ support z) ∧ answer (d (ofSet T)) = some (l (ofSet T) + l z)) (fun T hT => ?_) fun T _ _ => pos T).trans ((sum_all_le pos _ _).trans (sum_le_sum fun z hz => ?_))
  · obtain ⟨-, z, hz, h⟩ := mem_filter.1 hT
    exact mem_biUnion.2 ⟨z, mem_filter.2 ⟨mem_univ _, hz⟩, mem_filter.2 ⟨mem_univ _, h⟩⟩
  · exact le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) (tie (z := support z) (Q := fun T => answer (d (ofSet T)) = some (l (ofSet T) + l z)) h0 h1
      fun T a => other_half answer (mem_filter.1 hz).2.1.toUnseen T a)
end LogicalQ.Layers.Far
