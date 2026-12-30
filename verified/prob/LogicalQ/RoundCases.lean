import LogicalQ.RoundErrors
/-!
# When is the answer with the fewest errors not what the errors flip?

`T` are the errors that happened, and `C` is a smallest set with the same syndrome.  If `l C ≠ l T`, then (`fewest_cases`) there is a smallest unseen set `z` with

* at least half of `z` is in `T`, and `l C = l T + l z`, or
* there is a second one, `z'`, without a common error with `z`, and at least half of `z'` is in `T`, too.

This holds for every graph.  Nothing is run: only `|C| ≤ |T'|` for every `T'` with this syndrome is used.
-/
namespace LogicalQ.Layers
open Finset
variable {n m : ℕ} {Λ : Type*} [AddCommGroup Λ] {d : Bits n →+ Bits m} {l : Bits n →+ Λ}

/-- How many errors of `z` are in `T`. -/
def common (z T : Bits n) : ℕ := (univ.filter fun q => z q ≠ 0 ∧ T q ≠ 0).card

/-- No common error. -/
def Apart (z z' : Bits n) : Prop := ∀ q, z q ≠ 0 → z' q = 0

/-- Adding a set takes away what is common, and brings the rest of it. -/
theorem wt_add_common (C z : Bits n) : wt (C + z) + 2 * common z C = wt C + wt z := by
  classical
  have bit : ∀ a b : ZMod 2, (if a + b ≠ 0 then 1 else 0) + 2 * (if b ≠ 0 ∧ a ≠ 0 then 1 else 0) = (if a ≠ 0 then 1 else 0) + (if b ≠ 0 then 1 else 0 : ℕ) := by decide
  simp only [wt, common, card_filter]
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun q _ => bit (C q) (z q)

/-- A part of `T + C` lies partly in `T`, and the rest of it in `C`. -/
theorem common_both {T C z : Bits n} (part : Part z (T + C)) : common z T + common z C = wt z := by
  classical
  have bit : ∀ a t c : ZMod 2, (a ≠ 0 → t + c ≠ 0) → (if a ≠ 0 ∧ t ≠ 0 then 1 else 0) + (if a ≠ 0 ∧ c ≠ 0 then 1 else 0) = (if a ≠ 0 then 1 else 0 : ℕ) := by decide
  simp only [wt, common, card_filter]
  rw [← sum_add_distrib]
  exact sum_congr rfl fun q _ => bit _ _ _ (part q)

/-- **Each part of `T + C` that no check sees has at least half of its errors in `T`**: otherwise `C + z` would be smaller than `C`. -/
theorem half_of {T C z : Bits n} (same : d C = d T) (least : ∀ T', d T' = d T → wt C ≤ wt T') (part : Part z (T + C)) (closed : d z = 0) : wt z ≤ 2 * common z T := by
  have h1 := least (C + z) (by rw [map_add, closed, add_zero, same])
  have h2 := wt_add_common C z
  have h3 := common_both part
  omega

theorem twice (f : Bits n →+ Λ) (a : Bits n) : f a + f a = 0 := by rw [← map_add, two, map_zero]

/-- **The cases.** -/
theorem fewest_cases {T C : Bits n} (same : d C = d T) (least : ∀ T', d T' = d T → wt C ≤ wt T') (ne : l C ≠ l T) : ∃ z, Smallest₁ d l z ∧ wt z ≤ 2 * wt T ∧ wt z ≤ 2 * common z T ∧
    (l C = l T + l z ∨ ∃ z', Smallest₁ d l z' ∧ Apart z z' ∧ wt z + wt z' ≤ 2 * wt T ∧ wt z' ≤ 2 * common z' T) := by
  have few : wt (T + C) ≤ 2 * wt T := (wt_add_le _ _).trans (by have := least T rfl; omega)
  have back : l T + l (T + C) = l C := by rw [map_add, ← add_assoc, twice, zero_add]
  have hw : Unseen d l (T + C) := ⟨by rw [map_add, same, twice], fun h => ne (by rw [← back, h, add_zero])⟩
  · obtain ⟨z, hz, part⟩ := hw.smallest
    have rest := wt_rest part
    refine ⟨z, hz, by omega, half_of same least part hz.closed, ?_⟩
    by_cases h : l (T + C - z) = 0
    · left
      rw [map_sub, sub_eq_zero] at h
      rw [← back, h]
    · right
      obtain ⟨z', hz', part'⟩ := Unseen.smallest (d := d) (l := l) ⟨by rw [map_sub, hw.closed, hz.closed, sub_zero], h⟩
      have bit : ∀ a b c : ZMod 2, (a ≠ 0 → b ≠ 0) → (c ≠ 0 → b - a ≠ 0) → a ≠ 0 → c = 0 := by decide
      exact ⟨z', hz', fun q => bit _ _ _ (part q) (part' q), by have := wt_rest part'; omega, half_of same least (part'.trans part.rest) hz'.closed⟩
end LogicalQ.Layers
