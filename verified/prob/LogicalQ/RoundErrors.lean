import LogicalQ.RoundSets
import Mathlib.Tactic.Abel
/-!
# Errors and flipped results of all rounds

`x t` are the errors before the checks of round `t`, and `r t` the results that are flipped there.  The checks are compared from round to round, and after the last round once
more without noise.  A set that lights nothing is known by its `x` alone (`results_of`), so `sum_errors` turns a sum over all smallest unseen sets of errors **and** flipped
results into one over the `x` of `RoundSets.lean`.
-/
namespace LogicalQ.Layers
open Finset
variable {n m R : ℕ} {Λ : Type*} [AddCommGroup Λ]

/-- The errors before each round, and the flipped results of each round. -/
abbrev Errors (n m R : ℕ) := (Fin R → Bits n) × (Fin R → Bits m)

/-- Nothing happens in rounds that are not there. -/
def at_ {k : ℕ} (f : Fin R → Bits k) (t : ℕ) : Bits k := if h : t < R then f ⟨t, h⟩ else 0

section
variable (d : Bits n →+ Bits m) (l : Bits n →+ Λ)

/-- The changes of the checks from round `t - 1` to round `t`.  Round `R` is the last one, without noise. -/
def changed (z : Errors n m R) : ℕ → Bits m
  | 0 => d (at_ z.1 0) + at_ z.2 0
  | t + 1 => d (at_ z.1 (t + 1)) + at_ z.2 (t + 1) + at_ z.2 t

/-- How many errors and flipped results. -/
def many (z : Errors n m R) : ℕ := ∑ t, wt (z.1 t) + ∑ t, wt (z.2 t)

/-- `z` changes no check, and it changes a logical operator. -/
structure UnseenAll (z : Errors n m R) : Prop where
  closed : ∀ t ≤ R, changed d z t = 0
  logical : l (∑ t, z.1 t) ≠ 0

/-- And no smaller part of `z` does. -/
structure SmallestAll (z : Errors n m R) : Prop where
  unseen : UnseenAll d l z
  least : ∀ z' : Errors n m R, (∀ t, Part (z'.1 t) (z.1 t)) → (∀ t, Part (z'.2 t) (z.2 t)) → UnseenAll d l z' → z' = z

/-- The flipped results that hide the errors `x`. -/
def hide (x : Fin R → Bits n) : Fin R → Bits m := fun t => d (upto x t)
end

variable {d : Bits n →+ Bits m} {l : Bits n →+ Λ}

theorem two (a : Bits n) : a + a = 0 := by funext i; exact CharTwo.add_self_eq_zero _

theorem upto_zero (x : Fin R → Bits n) : upto x 0 = at_ x 0 := by
  rw [upto, at_]
  split
  · rename_i h
    rw [sum_eq_single (⟨0, h⟩ : Fin R) (fun s _ ne => if_neg fun le => ne (Fin.ext (Nat.le_zero.1 le))) fun no => absurd (mem_univ _) no, if_pos le_rfl]
  · rename_i h
    exact sum_eq_zero fun s _ => absurd s.isLt (by omega)

theorem upto_succ (x : Fin R → Bits n) (t : ℕ) : upto x (t + 1) = upto x t + at_ x (t + 1) := by
  have one : at_ x (t + 1) = ∑ s : Fin R, if s.val = t + 1 then x s else 0 := by
    rw [at_]
    split
    · rename_i h
      rw [sum_eq_single (⟨t + 1, h⟩ : Fin R) (fun s _ ne => if_neg fun e => ne (Fin.ext e)) fun no => absurd (mem_univ _) no, if_pos rfl]
    · rename_i h
      exact (sum_eq_zero fun s _ => if_neg fun e => h (by have := s.isLt; omega)).symm
  rw [one, upto, upto, ← sum_add_distrib]
  refine sum_congr rfl fun s _ => ?_
  rcases Nat.lt_trichotomy s.val (t + 1) with h | h | h
  · simp [h.le, h.ne, Nat.lt_succ_iff.1 h]
  · simp [h]
  · simp [Nat.not_le.2 h, h.ne', Nat.not_le.2 (Nat.lt_of_succ_lt h)]

theorem upto_all (x : Fin R → Bits n) {t : ℕ} (h : R ≤ t + 1) : upto x t = ∑ s, x s := sum_congr rfl fun s _ => if_pos (by have := s.isLt; omega)

/-- **What no check sees is known by the errors alone**: the flipped results are what all errors up to there light together. -/
theorem results_of {z : Errors n m R} (closed : ∀ t ≤ R, changed d z t = 0) : (∀ t, t ≤ R → at_ z.2 t = d (upto z.1 t)) ∧ z.2 = hide d z.1 ∧ d (∑ t, z.1 t) = 0 := by
  have all : ∀ t, t ≤ R → at_ z.2 t = d (upto z.1 t) := fun t => by
    induction t with
    | zero =>
      intro h
      have := closed 0 h
      rw [changed] at this
      rw [upto_zero]
      calc at_ z.2 0 = (d (at_ z.1 0) + d (at_ z.1 0)) + at_ z.2 0 := by rw [two, zero_add]
        _ = d (at_ z.1 0) := by rw [add_assoc, this, add_zero]
    | succ t ih =>
      intro h
      have := closed (t + 1) h
      rw [changed, ih (by omega)] at this
      rw [upto_succ, map_add]
      calc at_ z.2 (t + 1) = (d (at_ z.1 (t + 1)) + at_ z.2 (t + 1) + d (upto z.1 t)) + (d (upto z.1 t) + d (at_ z.1 (t + 1))) := by
            have h1 := two (d (at_ z.1 (t + 1)))
            have h2 := two (d (upto z.1 t))
            calc at_ z.2 (t + 1) = at_ z.2 (t + 1) + (d (at_ z.1 (t + 1)) + d (at_ z.1 (t + 1))) + (d (upto z.1 t) + d (upto z.1 t)) := by rw [h1, h2, add_zero, add_zero]
              _ = _ := by abel
        _ = _ := by rw [this, zero_add]
  refine ⟨all, funext fun t => ?_, ?_⟩
  · have := all t t.isLt.le
    rwa [at_, dif_pos t.isLt] at this
  · have := all R le_rfl
    rw [at_, dif_neg (Nat.lt_irrefl R), upto_all _ (Nat.le_succ R)] at this
    exact this.symm

theorem hide_closed {x : Fin R → Bits n} (h : d (∑ t, x t) = 0) : ∀ t ≤ R, changed d (x, hide d x) t = 0 := by
  have reads : ∀ t ≤ R, at_ (hide d x) t = d (upto x t) := fun t ht => by
    rw [at_]
    split
    · rfl
    · rename_i no
      rw [upto_all _ (by omega), h]
  intro t ht
  cases t with
  | zero => rw [changed]; dsimp only; rw [reads 0 ht, upto_zero, two]
  | succ t => rw [changed]; dsimp only; rw [reads _ ht, reads _ (by omega), upto_succ, map_add, add_comm (d (upto x t)), ← add_assoc, two, zero_add, two]

theorem SmallestAll.smallest {z : Errors n m R} (h : SmallestAll d l z) : Smallest d l z.1 ∧ z = (z.1, hide d z.1) ∧ many z = cost d z.1 := by
  obtain ⟨-, e, closed⟩ := results_of h.unseen.closed
  refine ⟨⟨⟨closed, h.unseen.logical⟩, fun x' part hx' => ?_⟩, Prod.ext rfl e, by rw [many, cost, e]; rfl⟩
  have := h.least (x', hide d x') part.errors (fun t => by rw [e]; exact part.results t) ⟨hide_closed hx'.closed, hx'.logical⟩
  exact congrArg Prod.fst this

open Classical in
/-- **A sum over all smallest unseen sets of errors and flipped results.** -/
theorem sum_errors {W : ℕ} {g : ℕ → ℝ} (pos : ∀ N, 0 ≤ g N) : ∑ z ∈ univ.filter (fun z : Errors n m R => SmallestAll d l z ∧ many z ≤ W), g (many z) ≤
    ∑ x ∈ univ.filter (fun x : Fin R → Bits n => Smallest d l x ∧ cost d x ≤ W), g (cost d x) := by
  have eq : ∑ z ∈ univ.filter (fun z : Errors n m R => SmallestAll d l z ∧ many z ≤ W), g (many z) =
      ∑ x ∈ (univ.filter fun z : Errors n m R => SmallestAll d l z ∧ many z ≤ W).image Prod.fst, g (cost d x) := by
    rw [sum_image]
    · exact sum_congr rfl fun z hz => by rw [(mem_filter.1 hz).2.1.smallest.2.2]
    · intro z hz z' hz' e
      rw [(mem_filter.1 hz).2.1.smallest.2.1, (mem_filter.1 hz').2.1.smallest.2.1, e]
  rw [eq]
  refine sum_le_sum_of_subset_of_nonneg (fun x hx => ?_) fun x _ _ => pos _
  obtain ⟨z, hz, rfl⟩ := mem_image.1 hx
  obtain ⟨-, h1, h2⟩ := mem_filter.1 hz
  obtain ⟨s1, -, s3⟩ := h1.smallest
  exact mem_filter.2 ⟨mem_univ _, s1, s3 ▸ h2⟩
end LogicalQ.Layers
