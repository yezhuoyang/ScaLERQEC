import LogicalQ.FarGroups
import LogicalQ.SetRules
import LogicalQ.RoundCases
/-!
# The upper end, for answers with the fewest errors

`Upper.fewest`: if the answer belongs to a set with the fewest errors, for all sets `T` of at most `t` errors, then the answer is not what `T` changes with a probability of at most
`q + (2·S)² + (N choose t + 1)·p^(t + 1)`.  `S` is the sum of `half p |z|` over all smallest unseen sets `z` with at most `2·t` errors, and `q` is an upper end for the first case: at
least half of one such `z` happens, and the answer is that of the other half.  By `Upper.first`, `q` can be `S`.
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

theorem support_ofSet (s : Finset (Fin N)) : support (ofSet s) = s := by ext q; by_cases h : q ∈ s <;> simp [support, ofSet, h]

section
variable {d : Bits N →+ Bits m} {l : Bits N →+ Bits K} {t : ℕ} {p : ℝ} {most : (Finset (Fin N) → Option (Bits K) → Prop) → ℝ → Prop}

/-- `T` and `S` change the same checks. -/
abbrev Alike (d : Bits N →+ Bits m) (T S : Finset (Fin N)) : Prop := d (ofSet T) = d (ofSet S)

/-- The answer `c` belongs to a set with the fewest errors, among all that change the same checks as `T`. -/
def Least (d : Bits N →+ Bits m) (l : Bits N →+ Bits K) (T : Finset (Fin N)) (c : Option (Bits K)) : Prop :=
  ∃ C : Finset (Fin N), c = some (l (ofSet C)) ∧ d (ofSet C) = d (ofSet T) ∧ ∀ T' : Finset (Fin N), d (ofSet T') = d (ofSet T) → #C ≤ #T'

/-- At least half of one of the sets `z` happens, and the answer is that of the other half. -/
def Half (d : Bits N →+ Bits m) (l : Bits N →+ Bits K) (t : ℕ) (T : Finset (Fin N)) (c : Option (Bits K)) : Prop :=
  ∃ z, (Smallest₁ d l z ∧ wt z ≤ 2 * t) ∧ #(support z) ≤ 2 * #(T ∩ support z) ∧ c = some (l (ofSet T) + l z)

/-- Both halves change the same checks. -/
theorem unseen_alike {z : Bits N} (h : Unseen d l z) (T : Finset (Fin N)) :
    Alike d T (symmDiff T (support z)) ∧ Alike d (symmDiff T (support z)) T ∧ Alike d T T := by
  have e : d (ofSet (symmDiff T (support z))) = d (ofSet T) := by rw [ofSet_symmDiff, map_add, h.closed, add_zero]
  exact ⟨e.symm, e, rfl⟩

/-- The answer is that of the other half for one of the two halves at most. -/
theorem other_half {z : Bits N} (h : Unseen d l z) (T : Finset (Fin N)) (c : Option (Bits K)) (a : c = some (l (ofSet T) + l z)) :
    ¬ c = some (l (ofSet (symmDiff T (support z))) + l z) := fun b => h.logical (by
  rw [ofSet_symmDiff, map_add, a, add_assoc, twice, add_zero] at b
  exact add_eq_left.1 (Option.some.inj b))

open Classical in
/-- The first case, each `z` for itself. -/
theorem Upper.first (U : Upper p (Alike d) most) (h0 : 0 ≤ p) (h1 : p ≤ 1) : most (Half d l t) (∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), half p (wt z)) :=
  U.larger (fun _ _ ⟨z, hz, h⟩ => ⟨z, mem_filter.2 ⟨mem_univ _, hz⟩, h⟩)
    (U.any _ (B := fun z T c => #(support z) ≤ 2 * #(T ∩ support z) ∧ c = some (l (ofSet T) + l z)) fun z hz =>
      U.tie h0 h1 (unseen_alike (mem_filter.1 hz).2.1.toUnseen) (other_half (mem_filter.1 hz).2.1.toUnseen)) le_rfl

open Classical in
/-- **Answers with the fewest errors**: the first case, or half of two sets happens, or more than `t` errors. -/
theorem Upper.fewest (U : Upper p (Alike d) most) (h0 : 0 ≤ p) (h1 : p ≤ 1) (promise : most (fun T c => #T ≤ t ∧ ¬ Least d l T c) 0) {q : ℝ} (first : most (Half d l t) q) :
    most (fun T c => c ≠ some (l (ofSet T)))
      (q + (2 * ∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), half p (wt z)) ^ 2 + N.choose (t + 1) * p ^ (t + 1)) := by
  set S := univ.filter fun z : Bits N => Smallest₁ d l z ∧ wt z ≤ 2 * t with hS
  have two : most (fun T _ => ∃ x ∈ (S ×ˢ S).filter fun x : Bits N × Bits N => Disjoint (support x.1) (support x.2), #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2))
      ((2 * ∑ z ∈ S, half p (wt z)) ^ 2) := by
    refine U.larger (fun _ _ => id) (U.any _ (B := fun (x : Bits N × Bits N) T _ => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2))
      (f := fun x : Bits N × Bits N => 2 * half p (wt x.1) * (2 * half p (wt x.2))) fun x hx => ?_) ?_
    · refine U.larger (fun _ _ => id) (U.sum (fun T => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2))
        (univ.filter fun T => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2)) fun T => ?_) (half_two h0 h1 (mem_filter.1 hx).2)
      exact ⟨fun h => (mem_filter.1 h).2, fun h => mem_filter.2 ⟨mem_univ _, h⟩⟩
    · calc _ ≤ ∑ x ∈ S ×ˢ S, 2 * half p (wt x.1) * (2 * half p (wt x.2)) := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun x _ _ =>
          mul_nonneg (mul_nonneg (by norm_num) (half_pos h0 _)) (mul_nonneg (by norm_num) (half_pos h0 _))
        _ = _ := by rw [sum_product, sq, mul_sum, sum_mul_sum]
  have many : most (fun T _ => t + 1 ≤ #T) (N.choose (t + 1) * p ^ (t + 1)) := by
    have := hit (ι := Fin N) (z := univ) (k := t + 1) h0 h1
    rw [card_univ, Fintype.card_fin] at this
    exact U.larger (fun _ _ => id) (U.sum (fun T => t + 1 ≤ #T) (univ.filter fun T => t + 1 ≤ #(T ∩ univ)) fun T => by simp) this
  refine U.larger (fun T c ne => ?_) (U.either (U.either first two) (U.either many promise)) (le_of_eq (by ring))
  by_cases few : #T ≤ t
  · by_cases least : Least d l T c
    · obtain ⟨C, c1, c2, c3⟩ := least
      obtain ⟨z, z1, z2, z3, z4⟩ := fewest_cases (d := d) (l := l) (T := ofSet T) (C := ofSet C) c2
        (fun T' h => by
          rw [← ofSet_support T'] at h ⊢
          rw [wt_ofSet, wt_ofSet]; exact c3 _ h)
        (fun h => ne (by rw [c1, h]))
      rw [wt_ofSet] at z2
      rw [common_ofSet] at z3
      refine .inl ?_
      rcases z4 with z4 | ⟨z', y1, y2, y3, y4⟩
      · exact .inl ⟨z, ⟨z1, by omega⟩, z3, by rw [c1, z4]⟩
      · rw [wt_ofSet] at y3
        rw [common_ofSet] at y4
        refine .inr ⟨(z, z'), mem_filter.2 ⟨mem_product.2 ⟨mem_filter.2 ⟨mem_univ _, z1, by show wt z ≤ _; omega⟩, mem_filter.2 ⟨mem_univ _, y1, by show wt z' ≤ _; omega⟩⟩, ?_⟩, z3, y4⟩
        exact disjoint_left.2 fun q a b => (mem_filter.1 b).2 (y2 q (mem_filter.1 a).2)
    · exact .inr (.inr ⟨few, least⟩)
  · exact .inr (.inl (by omega))
end
end LogicalQ.Layers.Far
