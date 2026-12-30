import LogicalQ.FarGroups
import LogicalQ.SetRules
import LogicalQ.RoundCases
/-!
# The upper end, for answers with the fewest errors

An answer belongs to a set `C` with the fewest errors, for all sets `T` of at most `t` errors.  If it is not what `T` changes, then `T ⊕ C` has a smallest unseen part `z` with at
most `2·t` errors, and at least half of `z` has happened (`Least.cases`).  Then the answer is that of the other half, or the same is true for a second set `z'` without a common
place.  `Upper.one` and `Upper.two` say how likely this is.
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
variable {d : Bits N →+ Bits m} {l : Bits N →+ Bits K} {t : ℕ} {r : Fin N → ℝ} {p : ℝ} {most : (Finset (Fin N) → Option (Bits K) → Prop) → ℝ → Prop}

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

/-- At least half of two such sets without a common place happens. -/
def Two (d : Bits N →+ Bits m) (l : Bits N →+ Bits K) (t : ℕ) (T : Finset (Fin N)) : Prop :=
  ∃ x : Bits N × Bits N, ((Smallest₁ d l x.1 ∧ wt x.1 ≤ 2 * t) ∧ (Smallest₁ d l x.2 ∧ wt x.2 ≤ 2 * t) ∧ Disjoint (support x.1) (support x.2)) ∧
    #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2)

/-- **H-ties**, for one set `z`. -/
theorem Upper.one (U : Upper r (Alike d) most) (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {z : Bits N} (rate : ∀ i ∈ support z, r i = p) (h : Unseen d l z) :
    most (fun T c => #(support z) ≤ 2 * #(T ∩ support z) ∧ c = some (l (ofSet T) + l z)) (half p (wt z)) := U.tie h0 h1 rate (unseen_alike h) (other_half h)

/-- If the places of `z` have different probabilities, all halves count. -/
theorem Upper.mixed (U : Upper r (Alike d) most) (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {z : Bits N} :
    most (fun T c => #(support z) ≤ 2 * #(T ∩ support z) ∧ c = some (l (ofSet T) + l z)) (hits r (support z) ((wt z + 1) / 2)) := by
  classical
  refine U.larger (fun T _ h => ?_) (U.sum (fun T => (wt z + 1) / 2 ≤ #(T ∩ support z)) (univ.filter fun T => (wt z + 1) / 2 ≤ #(T ∩ support z)) fun T => by simp) (hit h0 h1)
  have := h.1
  have e : wt z = #(support z) := rfl
  omega

open Classical in
/-- Half of two sets.  `g z` is the price of `z`. -/
theorem Upper.two (U : Upper r (Alike d) most) (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {g : Bits N → ℝ} (pos : ∀ z, 0 ≤ g z)
    (price : ∀ z, Smallest₁ d l z → wt z ≤ 2 * t → hits r (support z) ((wt z + 1) / 2) ≤ 2 * g z) :
    most (fun T _ => Two d l t T) ((2 * ∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), g z) ^ 2) := by
  set S := univ.filter fun z : Bits N => Smallest₁ d l z ∧ wt z ≤ 2 * t with hS
  have a : ∀ {x : Bits N × Bits N}, x ∈ (S ×ˢ S).filter (fun x : Bits N × Bits N => Disjoint (support x.1) (support x.2)) →
      (Smallest₁ d l x.1 ∧ wt x.1 ≤ 2 * t) ∧ Smallest₁ d l x.2 ∧ wt x.2 ≤ 2 * t := fun hx =>
    have h := mem_product.1 (mem_filter.1 hx).1
    ⟨(mem_filter.1 h.1).2, (mem_filter.1 h.2).2⟩
  refine U.larger (fun T c h => ?_) (U.any ((S ×ˢ S).filter fun x : Bits N × Bits N => Disjoint (support x.1) (support x.2))
    (B := fun (x : Bits N × Bits N) T _ => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2))
    (f := fun x : Bits N × Bits N => 2 * g x.1 * (2 * g x.2)) fun x hx => ?_) ?_
  · obtain ⟨x, ⟨a, b, c⟩, h⟩ := h
    exact ⟨x, mem_filter.2 ⟨mem_product.2 ⟨mem_filter.2 ⟨mem_univ _, a⟩, mem_filter.2 ⟨mem_univ _, b⟩⟩, c⟩, h⟩
  · refine U.larger (fun _ _ => id) (U.sum (fun T => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2))
      (univ.filter fun T => #(support x.1) ≤ 2 * #(T ∩ support x.1) ∧ #(support x.2) ≤ 2 * #(T ∩ support x.2)) fun T => ?_)
      ((half_two h0 h1 (mem_filter.1 hx).2).trans (mul_le_mul (price _ (a hx).1.1 (a hx).1.2) (price _ (a hx).2.1 (a hx).2.2) (hits_nonneg h0) (mul_nonneg (by norm_num) (pos _))))
    exact ⟨fun h => (mem_filter.1 h).2, fun h => mem_filter.2 ⟨mem_univ _, h⟩⟩
  · calc _ ≤ ∑ x ∈ S ×ˢ S, 2 * g x.1 * (2 * g x.2) := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun x _ _ =>
        mul_nonneg (mul_nonneg (by norm_num) (pos _)) (mul_nonneg (by norm_num) (pos _))
      _ = _ := by rw [sum_product, sq, mul_sum, sum_mul_sum]

/-- **After few errors**, an answer with the fewest errors is what they change, or it is that of the other half of one `z`, or half of two sets happens. -/
theorem Least.cases {T : Finset (Fin N)} {c : Option (Bits K)} (least : Least d l T c) (few : #T ≤ t) : c = some (l (ofSet T)) ∨ Half d l t T c ∨ Two d l t T := by
  obtain ⟨C, c1, c2, c3⟩ := least
  by_cases ne : l (ofSet C) = l (ofSet T)
  · exact .inl (by rw [c1, ne])
  obtain ⟨z, z1, z2, z3, z4⟩ := fewest_cases (d := d) (l := l) (T := ofSet T) (C := ofSet C) c2
    (fun T' h => by
      rw [← ofSet_support T'] at h ⊢
      rw [wt_ofSet, wt_ofSet]; exact c3 _ h) ne
  rw [wt_ofSet] at z2
  rw [common_ofSet] at z3
  refine .inr ?_
  rcases z4 with z4 | ⟨z', y1, y2, y3, y4⟩
  · exact .inl ⟨z, ⟨z1, by omega⟩, z3, by rw [c1, z4]⟩
  · rw [wt_ofSet] at y3
    rw [common_ofSet] at y4
    exact .inr ⟨(z, z'), ⟨⟨z1, by show wt z ≤ _; omega⟩, ⟨y1, by show wt z' ≤ _; omega⟩, disjoint_left.2 fun q a b => (mem_filter.1 b).2 (y2 q (mem_filter.1 a).2)⟩, z3, y4⟩
end
end LogicalQ.Layers.Far
