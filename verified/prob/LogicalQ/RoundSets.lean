import LogicalQ.LayerCounts
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.CharP.Two
import Mathlib.Algebra.BigOperators.NatAntidiagonal
import Mathlib.Algebra.BigOperators.Pi
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Order.Interval.Finset.Fin
/-!
# The unseen sets of many rounds, counted by those of one round

In each of `R` rounds errors `x t` can happen on `n` qubits, and then `m` checks are measured.  Each result can be flipped.  A set of errors is **unseen** if no
change of the results is lit, up to a last round without noise.  Then the flipped results are known: in round `t` those of the checks that all errors up to
round `t` light together.  So such a set is `x` alone.

* `Smallest.cut`: a smallest unseen set that changes a logical operator flips a result between any two of its errors in different rounds.
* `Smallest.cost_ge`: so it has at least `μ` flipped results for each step from round to round, if errors light no check or at least `μ`.
* `count_rounds`: it lies in one round, or it goes over `s` steps.  `count_over`: how many of the second kind there are, from the unseen sets of one round.
* `count_parts`: these, from the sets that are not made of two.
* `sum_rounds`: **the sum over all smallest unseen sets of `R` rounds, from two lists of numbers about one round.**
-/
namespace LogicalQ.Layers
open Finset
variable {n m R : ℕ} {Λ : Type*} [AddCommGroup Λ]

/-- A set of errors on `n` qubits, or of results. -/
abbrev Bits (n : ℕ) := Fin n → ZMod 2
/-- How many are in it. -/
def wt (v : Bits n) : ℕ := (univ.filter fun q => v q ≠ 0).card
/-- `a ⊆ b` -/
def Part (a b : Bits n) : Prop := ∀ q, a q ≠ 0 → b q ≠ 0

theorem Part.rfl {a : Bits n} : Part a a := fun _ h => h
theorem Part.none {a : Bits n} : Part 0 a := fun _ h => absurd _root_.rfl h
theorem Part.trans {a b c : Bits n} (h : Part a b) (g : Part b c) : Part a c := fun q i => g q (h q i)
theorem wt_zero : wt (0 : Bits n) = 0 := by simp [wt]
theorem wt_pos {v : Bits n} (h : v ≠ 0) : 0 < wt v := by
  obtain ⟨q, hq⟩ := Function.ne_iff.1 h
  exact card_pos.2 ⟨q, mem_filter.2 ⟨mem_univ q, hq⟩⟩

theorem wt_add_le (a b : Bits n) : wt (a + b) ≤ wt a + wt b := by
  classical
  refine (card_le_card fun q h => ?_).trans (card_union_le _ _)
  simp only [mem_filter, mem_univ, true_and, mem_union] at h ⊢
  by_contra no
  push Not at no
  exact h (by simp [no.1, no.2])

theorem wt_sum_le {ι : Type*} (s : Finset ι) (f : ι → Bits n) : wt (∑ i ∈ s, f i) ≤ ∑ i ∈ s, wt (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [wt_zero]
  | insert i s hi ih => rw [sum_insert hi, sum_insert hi]; exact (wt_add_le _ _).trans (Nat.add_le_add_left ih _)

/-- A part and the rest. -/
theorem wt_rest {u y : Bits n} (h : Part u y) : wt y = wt u + wt (y - u) := by
  classical
  have bit : ∀ a b : ZMod 2, (a ≠ 0 → b ≠ 0) → (b ≠ 0 ↔ a ≠ 0 ∨ b - a ≠ 0) ∧ ¬ (a ≠ 0 ∧ b - a ≠ 0) := by decide
  rw [wt, wt, wt, ← card_union_of_disjoint]
  · congr 1; ext q
    simp only [mem_filter, mem_univ, true_and, mem_union, Pi.sub_apply]
    exact (bit _ _ (h q)).1
  · refine disjoint_left.2 fun q a b => ?_
    simp only [mem_filter, mem_univ, true_and, Pi.sub_apply] at a b
    exact (bit _ _ (h q)).2 ⟨a, b⟩

theorem Part.rest {u y : Bits n} (h : Part u y) : Part (y - u) y := fun q => by
  have bit : ∀ a b : ZMod 2, (a ≠ 0 → b ≠ 0) → b - a ≠ 0 → b ≠ 0 := by decide
  exact bit _ _ (h q)

section
variable (d : Bits n →+ Bits m) (l : Bits n →+ Λ)

/-- The errors `y` of one round light no check, and change a logical operator. -/
structure Unseen (y : Bits n) : Prop where
  closed : d y = 0
  logical : l y ≠ 0

/-- And no smaller part of `y` does. -/
structure Smallest₁ (y : Bits n) : Prop extends Unseen d l y where
  least : ∀ y', Part y' y → Unseen d l y' → y' = y

/-- The errors up to round `t`, together. -/
def upto (x : Fin R → Bits n) (t : ℕ) : Bits n := ∑ s : Fin R, if s.val ≤ t then x s else 0

/-- How many errors: those on qubits, and the flipped results. -/
def cost (x : Fin R → Bits n) : ℕ := ∑ t, wt (x t) + ∑ t : Fin R, wt (d (upto x t))

/-- A part of the errors, and of the flipped results. -/
structure Within (x' x : Fin R → Bits n) : Prop where
  errors : ∀ t, Part (x' t) (x t)
  results : ∀ t : Fin R, Part (d (upto x' t)) (d (upto x t))

/-- The errors `x` of `R` rounds light no change and change a logical operator, and no smaller part of them does. -/
structure Smallest (x : Fin R → Bits n) : Prop where
  unseen : Unseen d l (∑ t, x t)
  least : ∀ x', Within d x' x → Unseen d l (∑ t, x' t) → x' = x
end

section
variable {d : Bits n →+ Bits m} {l : Bits n →+ Λ} {x : Fin R → Bits n}

/-! ## A smallest set cannot be cut -/

theorem upto_before (t u : ℕ) : upto (fun s => if s.val ≤ t then x s else 0) u = upto x (min u t) :=
  sum_congr rfl fun s _ => by
    by_cases h1 : s.val ≤ u <;> by_cases h2 : s.val ≤ t <;> simp [h1, h2]

theorem upto_after (t u : ℕ) : upto (fun s => if s.val ≤ t then 0 else x s) u + upto x (min u t) = upto x u := by
  rw [upto, upto, upto, ← sum_add_distrib]
  refine sum_congr rfl fun s _ => ?_
  by_cases h1 : s.val ≤ u <;> by_cases h2 : s.val ≤ t <;> simp [h1, h2]

theorem whole_after (t : ℕ) : (∑ s : Fin R, if s.val ≤ t then 0 else x s) + upto x t = ∑ s, x s := by
  rw [upto, ← sum_add_distrib]
  exact sum_congr rfl fun s _ => by by_cases h : s.val ≤ t <;> simp [h]

/-- **Between two errors in different rounds a result is flipped.** -/
theorem Smallest.cut (h : Smallest d l x) {a b : Fin R} (ha : x a ≠ 0) (hb : x b ≠ 0) {t : ℕ} (h1 : a.val ≤ t) (h2 : t < b.val) : d (upto x t) ≠ 0 := by
  intro z
  by_cases p : l (upto x t) = 0
  · have e := whole_after (x := x) t
    have eq := h.least (fun s => if s.val ≤ t then 0 else x s) ⟨fun s => ?_, fun u => ?_⟩ ⟨?_, ?_⟩
    · have := congrFun eq a
      simp only [h1, if_true] at this
      exact ha this.symm
    · dsimp only; split
      · exact .none
      · exact .rfl
    · have e := congrArg d (upto_after (x := x) t u)
      rcases Nat.le_total u.val t with i | i
      · rw [Nat.min_eq_left i, map_add, add_eq_right] at e
        rw [e]; exact .none
      · rw [Nat.min_eq_right i, map_add, z, add_zero] at e
        rw [e]; exact .rfl
    · have := h.unseen.closed
      rwa [← e, map_add, z, add_zero] at this
    · have := h.unseen.logical
      rwa [← e, map_add, p, add_zero] at this
  · have eq := h.least (fun s => if s.val ≤ t then x s else 0) ⟨fun s => ?_, fun u => ?_⟩ ⟨z, p⟩
    · have := congrFun eq b
      simp only [Nat.not_le.2 h2, if_false] at this
      exact hb this.symm
    · dsimp only; split
      · exact .rfl
      · exact .none
    · rw [upto_before]
      rcases Nat.le_total u.val t with i | i
      · rw [Nat.min_eq_left i]; exact .rfl
      · rw [Nat.min_eq_right i, z]; exact .none

/-- So many results are flipped, if errors light no check or at least `μ`. -/
theorem Smallest.steps {μ : ℕ} (hμ : ∀ y, d y = 0 ∨ μ ≤ wt (d y)) (h : Smallest d l x) {a b : Fin R} (ha : x a ≠ 0) (hb : x b ≠ 0) :
    μ * (b.val - a.val) ≤ ∑ t : Fin R, wt (d (upto x t)) := by
  calc μ * (b.val - a.val) = ∑ _t ∈ Ico a b, μ := by rw [sum_const, Fin.card_Ico, smul_eq_mul, Nat.mul_comm]
    _ ≤ ∑ t ∈ Ico a b, wt (d (upto x t)) := sum_le_sum fun t ht => by
      obtain ⟨h1, h2⟩ := mem_Ico.1 ht
      exact (hμ _).resolve_left (h.cut ha hb h1 h2)
    _ ≤ _ := sum_le_sum_of_subset (subset_univ _)

/-! ## In one round, or over some steps -/

/-- From the first round with an error to the last one: the number of steps. -/
def span (x : Fin R → Bits n) : ℕ := (univ.filter fun p : Fin R × Fin R => x p.1 ≠ 0 ∧ x p.2 ≠ 0).sup fun p => p.2.val - p.1.val

theorem ends (h : ∑ t, x t ≠ 0) : ∃ a b : Fin R, a ≤ b ∧ x a ≠ 0 ∧ x b ≠ 0 ∧ (∀ t, ¬ (a ≤ t ∧ t ≤ b) → x t = 0) ∧ span x = b.val - a.val := by
  have some : (univ.filter fun t => x t ≠ 0).Nonempty := by
    by_contra none
    rw [not_nonempty_iff_eq_empty, filter_eq_empty_iff] at none
    exact h (sum_eq_zero fun t _ => not_not.1 (none (mem_univ t)))
  have inside : ∀ t, x t ≠ 0 → (univ.filter fun t => x t ≠ 0).min' some ≤ t ∧ t ≤ (univ.filter fun t => x t ≠ 0).max' some := fun t ht =>
    have ht : t ∈ univ.filter fun t => x t ≠ 0 := mem_filter.2 ⟨mem_univ t, ht⟩
    ⟨min'_le _ _ ht, le_max' _ _ ht⟩
  have ha := (mem_filter.1 (min'_mem _ some)).2
  have hb := (mem_filter.1 (max'_mem _ some)).2
  refine ⟨_, _, min'_le_max' _ some, ha, hb, fun t no => not_not.1 fun ht => no (inside t ht), le_antisymm (Finset.sup_le fun p hp => ?_) ?_⟩
  · obtain ⟨-, h1, h2⟩ := mem_filter.1 hp
    have h1 : _ ≤ p.1.val := (inside _ h1).1
    have h2 : p.2.val ≤ _ := (inside _ h2).2
    omega
  · exact le_sup (f := fun p : Fin R × Fin R => p.2.val - p.1.val) (mem_filter.2 ⟨mem_univ (_, _), ha, hb⟩)

/-- The errors on qubits, and `μ` flipped results for each step. -/
def atLeast (μ : ℕ) (x : Fin R → Bits n) : ℕ := ∑ t, wt (x t) + μ * span x

/-- A smallest unseen set has at least so many errors. -/
theorem Smallest.cost_ge {μ : ℕ} (hμ : ∀ y, d y = 0 ∨ μ ≤ wt (d y)) (h : Smallest d l x) : atLeast μ x ≤ cost d x := by
  obtain ⟨a, b, -, ha, hb, -, e⟩ := ends (x := x) fun z => h.unseen.logical (by rw [z, map_zero])
  rw [atLeast, cost, e]; exact Nat.add_le_add_left (h.steps hμ ha hb) _

/-- The rounds `t₀, …, t₀ + s` of `R`. -/
def placed (R t₀ s : ℕ) (w : Fin (s + 1) → Bits n) : Fin R → Bits n := fun t => if h : t₀ ≤ t.val ∧ t.val ≤ t₀ + s then w ⟨t.val - t₀, by omega⟩ else 0

open Classical in
/-- Errors in `s + 1` rounds that are unseen together, `T` of them on qubits. -/
noncomputable def over (d : Bits n →+ Bits m) (l : Bits n →+ Λ) (s T : ℕ) : Finset (Fin (s + 1) → Bits n) := univ.filter fun w => Unseen d l (∑ i, w i) ∧ ∑ i, wt (w i) = T

theorem sum_window {M : Type*} [AddCommMonoid M] (f : Fin R → M) (t₀ s : ℕ) (h : t₀ + s < R) (out : ∀ t : Fin R, ¬ (t₀ ≤ t.val ∧ t.val ≤ t₀ + s) → f t = 0) :
    ∑ i : Fin (s + 1), f ⟨t₀ + i.val, by omega⟩ = ∑ t, f t := by
  refine Fintype.sum_of_injective (fun i : Fin (s + 1) => (⟨t₀ + i.val, by omega⟩ : Fin R)) (fun i j e => Fin.ext (by simpa using e)) _ _ (fun t ht => out t fun ⟨h1, h2⟩ => ?_)
    fun _ => rfl
  exact ht ⟨⟨t.val - t₀, by omega⟩, Fin.ext (by show t₀ + (t.val - t₀) = t.val; omega)⟩

open Classical in
/-- **The smallest sets of `R` rounds**: `a` for each round, and `c s` for each place of `s` steps. -/
theorem count_rounds {μ N a : ℕ} {c : ℕ → ℕ} (one : (univ.filter fun y => Smallest₁ d l y ∧ wt y = N).card ≤ a)
    (more : ∀ s, 1 ≤ s → μ * s ≤ N → (over d l s (N - μ * s)).card ≤ c s) :
    (univ.filter fun x : Fin R → Bits n => Smallest d l x ∧ atLeast μ x = N).card ≤ R * a + ∑ s ∈ Ico 1 R, if μ * s ≤ N then (R - s) * c s else 0 := by
  have cover : (univ.filter fun x : Fin R → Bits n => Smallest d l x ∧ atLeast μ x = N) ⊆
      ((univ : Finset (Fin R)) ×ˢ univ.filter fun y => Smallest₁ d l y ∧ wt y = N).image (fun p => Pi.single p.1 p.2) ∪
        ((Ico 1 R).filter fun s => μ * s ≤ N).biUnion fun s => (range (R - s)).biUnion fun t₀ => (over d l s (N - μ * s)).image (placed R t₀ s) := by
    intro x hx
    obtain ⟨-, h, hs⟩ := mem_filter.1 hx
    obtain ⟨a, b, le, ha, hb, out, e⟩ := ends (x := x) fun z => h.unseen.logical (by rw [z, map_zero])
    rw [atLeast, e] at hs
    rcases le.eq_or_lt with same | less
    · -- one round
      have only : x = Pi.single a (x a) := by
        funext t
        by_cases ht : t = a
        · subst ht; rw [Pi.single_eq_same]
        · rw [Pi.single_eq_of_ne ht]; exact out t fun ⟨h1, h2⟩ => ht (le_antisymm (same ▸ h2) h1)
      have sums : ∑ t, x t = x a := by rw [only]; simp
      have unseen := h.unseen
      rw [sums] at unseen
      have reads : ∀ (y : Bits n) (t : ℕ), upto (Pi.single a y : Fin R → Bits n) t = if a.val ≤ t then y else 0 := fun y t => by
        rw [upto, sum_eq_single a (fun s _ hs => by rw [Pi.single_eq_of_ne hs, ite_self]) fun no => absurd (mem_univ a) no, Pi.single_eq_same]
      refine mem_union_left _ (mem_image.2 ⟨(a, x a), mem_product.2 ⟨mem_univ _, mem_filter.2 ⟨mem_univ _, ⟨unseen, fun y' part hy' => ?_⟩, ?_⟩⟩, only.symm⟩)
      · have := h.least (Pi.single a y') ⟨fun t => ?_, fun t => ?_⟩ (by simpa using hy')
        · have := congrFun this a
          rwa [Pi.single_eq_same] at this
        · by_cases ht : t = a
          · subst ht; rw [Pi.single_eq_same]; exact part
          · rw [Pi.single_eq_of_ne ht]; exact .none
        · rw [reads]
          split
          · rw [hy'.closed]; exact .none
          · rw [map_zero]; exact .none
      · rw [← hs, same, Nat.sub_self, Nat.mul_zero, Nat.add_zero, ← same,
          sum_eq_single a (fun t _ ht => by rw [only, Pi.single_eq_of_ne ht, wt_zero]) fun no => absurd (mem_univ a) no]
    · -- over `b - a` steps
      have lt : a.val < b.val := less
      have hR := b.isLt
      have out' : ∀ t : Fin R, ¬ (a.val ≤ t.val ∧ t.val ≤ a.val + (b.val - a.val)) → x t = 0 := fun t no => out t fun ⟨h1, h2⟩ =>
        no ⟨h1, by have : t.val ≤ b.val := h2; omega⟩
      refine mem_union_right _ (mem_biUnion.2 ⟨b.val - a.val, mem_filter.2 ⟨mem_Ico.2 ⟨by omega, by omega⟩, by omega⟩, mem_biUnion.2 ⟨a.val, mem_range.2 (by omega),
        mem_image.2 ⟨fun i => x ⟨a.val + i.val, by omega⟩, ?_, ?_⟩⟩⟩)
      · rw [over, mem_filter]
        refine ⟨mem_univ _, ?_, ?_⟩
        · rw [sum_window x a.val (b.val - a.val) (by omega) out']; exact h.unseen
        · rw [sum_window (fun t => wt (x t)) a.val (b.val - a.val) (by omega) fun t no => by simp only [out' t no, wt_zero]]; omega
      · funext t
        rw [placed]
        split
        · rename_i i; congr 1; exact Fin.ext (by show a.val + (t.val - a.val) = t.val; omega)
        · rename_i i; exact (out' t i).symm
  refine (card_le_card cover).trans ((card_union_le _ _).trans (Nat.add_le_add ?_ ?_))
  · refine card_image_le.trans ?_
    rw [card_product, card_univ, Fintype.card_fin]; exact Nat.mul_le_mul_left _ one
  · rw [← sum_filter]
    refine card_biUnion_le.trans (sum_le_sum fun s hs => ?_)
    obtain ⟨hs, h3⟩ := mem_filter.1 hs
    refine (card_biUnion_le_card_mul _ _ (c s) fun t₀ _ => card_image_le.trans (more s (mem_Ico.1 hs).1 h3)).trans ?_
    rw [card_range]

/-! ## How many go over `s` steps -/

/-- In which rounds does a qubit have an error? -/
def pattern {r : ℕ} (w : Fin r → Bits n) : Fin n → Fin r → Bool := fun q t => decide (w t q ≠ 0)

theorem pattern_inj {r : ℕ} : Function.Injective (pattern (n := n) (r := r)) := fun w w' h => by
  have bit : ∀ a b : ZMod 2, decide (a ≠ 0) = decide (b ≠ 0) → a = b := by decide
  exact funext fun t => funext fun q => bit _ _ (congrFun (congrFun h q) t)

theorem parity_pattern {r : ℕ} (w : Fin r → Bits n) (q : Fin n) : parity (pattern w q) = decide ((∑ t, w t) q ≠ 0) := by
  have bit : ∀ a : ZMod 2, a = ((decide (a ≠ 0)).toNat : ZMod 2) := by decide
  have : (∑ t, w t) q = (size (pattern w q) : ZMod 2) := by
    rw [Finset.sum_apply, size, Nat.cast_sum]; exact sum_congr rfl fun t _ => bit _
  rw [this, parity, decide_eq_decide, Ne, ZMod.natCast_eq_zero_iff]; omega

theorem total_pattern {r : ℕ} (w : Fin r → Bits n) : total (pattern w) = ∑ t, wt (w t) := by
  rw [total]; simp only [size]
  rw [sum_comm]
  refine sum_congr rfl fun t _ => ?_
  rw [wt, card_filter]
  exact sum_congr rfl fun q _ => by by_cases h : w t q = 0 <;> simp [pattern, h]

/-- Together they are `y`, and `T` errors in all. -/
theorem count_one (r : ℕ) (y : Bits n) (T : ℕ) : (univ.filter fun w : Fin r → Bits n => ∑ t, w t = y ∧ ∑ t, wt (w t) = T).card ≤ ways n r (wt y) T := by
  have e := ways_right (r := r) (fun q => decide (y q ≠ 0)) T
  have on : (univ.filter fun q => decide (y q ≠ 0) = true).card = wt y := by simp [wt]
  rw [on] at e
  rw [← e, ← card_image_of_injective _ pattern_inj]
  refine card_le_card fun x hx => ?_
  obtain ⟨w, hw, rfl⟩ := mem_image.1 hx
  obtain ⟨-, h1, h2⟩ := mem_filter.1 hw
  refine mem_filter.2 ⟨mem_univ _, funext fun q => ?_, (total_pattern w).trans h2⟩
  rw [parity_pattern, h1]

open Classical in
/-- **From the unseen sets of one round to those over `s` steps**: `A k` bounds how many of them have `k` errors. -/
theorem count_over {s T : ℕ} {A : ℕ → ℕ} (few : ∀ k ≤ T, (univ.filter fun y => Unseen d l y ∧ wt y = k).card ≤ A k) :
    (over d l s T).card ≤ ∑ k ∈ range (T + 1), A k * ways n (s + 1) k T := by
  have cover : over d l s T ⊆ (range (T + 1)).biUnion fun k => (univ.filter fun y => Unseen d l y ∧ wt y = k).biUnion fun y =>
      univ.filter fun w : Fin (s + 1) → Bits n => ∑ t, w t = y ∧ ∑ t, wt (w t) = T := fun w hw => by
    obtain ⟨-, h1, h2⟩ := mem_filter.1 hw
    exact mem_biUnion.2 ⟨_, mem_range.2 (Nat.lt_succ_of_le ((wt_sum_le _ _).trans h2.le)), mem_biUnion.2 ⟨_, mem_filter.2 ⟨mem_univ _, h1, rfl⟩, mem_filter.2 ⟨mem_univ w, rfl, h2⟩⟩⟩
  refine (card_le_card cover).trans (card_biUnion_le.trans (sum_le_sum fun k hk => ?_))
  refine (card_biUnion_le_card_mul _ _ (ways n (s + 1) k T) fun y hy => ?_).trans (Nat.mul_le_mul_right _ (few k (Nat.lt_succ_iff.1 (mem_range.1 hk))))
  have := count_one (s + 1) y T
  rwa [(mem_filter.1 hy).2.2] at this

/-! ## Sets that are made of two -/

/-- The errors `w` of one round light no check, and they are not made of two such sets. -/
structure Piece (d : Bits n →+ Bits m) (w : Bits n) : Prop where
  closed : d w = 0
  some : w ≠ 0
  one : ∀ w', Part w' w → d w' = 0 → w' = 0 ∨ w' = w

theorem Part.whole {u y : Bits n} (h : Part u y) (le : wt y ≤ wt u) : u = y := by
  by_contra ne
  have := wt_rest h
  have := wt_pos (sub_ne_zero.2 (Ne.symm ne))
  omega

/-- A least part with some property. -/
theorem least_part {P : Bits n → Prop} {y : Bits n} (h : P y) : ∃ u, Part u y ∧ P u ∧ ∀ u', Part u' u → P u' → u' = u := by
  classical
  obtain ⟨u, hu, least⟩ := exists_min_image (univ.filter fun u => Part u y ∧ P u) wt ⟨y, mem_filter.2 ⟨mem_univ y, .rfl, h⟩⟩
  obtain ⟨-, part, hP⟩ := mem_filter.1 hu
  exact ⟨u, part, hP, fun u' sub hu' => sub.whole (least u' (mem_filter.2 ⟨mem_univ u', sub.trans part, hu'⟩))⟩

theorem Unseen.smallest {y : Bits n} (h : Unseen d l y) : ∃ u, Smallest₁ d l u ∧ Part u y := by
  obtain ⟨u, part, hu, least⟩ := least_part h
  exact ⟨u, ⟨hu, least⟩, part⟩

theorem piece_in {y : Bits n} (closed : d y = 0) (some : y ≠ 0) : ∃ w, Piece d w ∧ Part w y := by
  obtain ⟨w, part, ⟨h1, h2⟩, least⟩ := least_part (P := fun w => d w = 0 ∧ w ≠ 0) ⟨closed, some⟩
  exact ⟨w, ⟨h1, h2, fun w' sub hw' => or_iff_not_imp_left.2 fun ne => least w' sub ⟨hw', ne⟩⟩, part⟩

open Classical in
/-- **All unseen sets of `k` errors, from those that are not made of two**, if none of these has less than `δ` errors, and three of them are more than `k`. -/
theorem count_parts {δ k : ℕ} {a e : ℕ → ℕ} (big : ∀ w, Piece d w → δ ≤ wt w) (three : k < 3 * δ) (few : ∀ i ≤ k, (univ.filter fun y => Smallest₁ d l y ∧ wt y = i).card ≤ a i)
    (few' : ∀ j ≤ k, (univ.filter fun w => Piece d w ∧ wt w = j).card ≤ e j) :
    (univ.filter fun y => Unseen d l y ∧ wt y = k).card ≤ a k + ∑ i ∈ antidiagonal k, a i.1 * e i.2 := by
  have size : ∀ y, d y = 0 → y ≠ 0 → δ ≤ wt y := fun y h1 h2 => by
    obtain ⟨w, hw, part⟩ := piece_in h1 h2
    have := wt_rest part; have := big w hw; omega
  have cover : (univ.filter fun y => Unseen d l y ∧ wt y = k) ⊆ (univ.filter fun y => Smallest₁ d l y ∧ wt y = k) ∪ (antidiagonal k).biUnion fun i =>
      ((univ.filter fun y => Smallest₁ d l y ∧ wt y = i.1) ×ˢ univ.filter fun w => Piece d w ∧ wt w = i.2).image fun p => p.1 + p.2 := by
    intro y hy
    obtain ⟨-, h, hk⟩ := mem_filter.1 hy
    obtain ⟨u, hu, part⟩ := h.smallest
    by_cases all : u = y
    · subst all; exact mem_union_left _ (mem_filter.2 ⟨mem_univ u, hu, hk⟩)
    have rest := wt_rest part
    have closed : d (y - u) = 0 := by rw [map_sub, h.closed, hu.closed, sub_zero]
    have some : y - u ≠ 0 := sub_ne_zero.2 (Ne.symm all)
    have h1 := size u hu.closed fun z => hu.logical (by rw [z, map_zero])
    refine mem_union_right _ (mem_biUnion.2 ⟨(wt u, wt (y - u)), mem_antidiagonal.2 (by show wt u + wt (y - u) = k; omega), mem_image.2 ⟨(u, y - u), mem_product.2
      ⟨mem_filter.2 ⟨mem_univ u, hu, rfl⟩, mem_filter.2 ⟨mem_univ _, ⟨closed, some, fun w' sub hw' => ?_⟩, rfl⟩⟩, add_sub_cancel u y⟩⟩)
    by_contra no
    push Not at no
    have h2 : wt (y - u) = wt w' + wt (y - u - w') := wt_rest sub
    have h3 := size w' hw' no.1
    have h4 := size (y - u - w') (by rw [map_sub, closed, hw', sub_zero]) (sub_ne_zero.2 (Ne.symm no.2))
    omega
  refine (card_le_card cover).trans ((card_union_le _ _).trans (Nat.add_le_add (few k le_rfl) (card_biUnion_le.trans (sum_le_sum fun i hi => ?_))))
  have hi := mem_antidiagonal.1 hi
  refine card_image_le.trans ?_
  rw [card_product]
  exact Nat.mul_le_mul (few _ (by omega)) (few' _ (by omega))

/-! ## All together, as numbers -/

/-- All unseen sets of `k` errors of one round.  `a` counts those that are smallest, and `e` all pieces, by their sizes. -/
def made (a e : List ℕ) (k : ℕ) : ℕ := a.getD k 0 + ((List.range (k + 1)).map fun i => a.getD i 0 * e.getD (k - i) 0).sum

/-- So many smallest unseen sets of `R` rounds count as `N` errors. -/
def allRounds (n R μ : ℕ) (a e : List ℕ) (N : ℕ) : ℕ := R * a.getD N 0 + ((List.range (R - 1)).map fun i =>
  if μ * (i + 1) ≤ N then (R - (i + 1)) * ((List.range (N - μ * (i + 1) + 1)).map fun k => made a e k * ways n (i + 2) k (N - μ * (i + 1))).sum else 0).sum

theorem sum_list (f : ℕ → ℕ) (k : ℕ) : ((List.range k).map f).sum = ∑ i ∈ range k, f i := by
  rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range]

open Classical in
theorem counted {μ N δ : ℕ} {a e : List ℕ} (big : ∀ w, Piece d w → δ ≤ wt w) (three : N < 3 * δ + μ) (few : ∀ i ≤ N, (univ.filter fun y => Smallest₁ d l y ∧ wt y = i).card ≤ a.getD i 0)
    (few' : ∀ j ≤ N - μ, (univ.filter fun w => Piece d w ∧ wt w = j).card ≤ e.getD j 0) :
    (univ.filter fun x : Fin R → Bits n => Smallest d l x ∧ atLeast μ x = N).card ≤ allRounds n R μ a e N := by
  refine (count_rounds (c := fun s => ((List.range (N - μ * s + 1)).map fun k => made a e k * ways n (s + 1) k (N - μ * s)).sum) (few N le_rfl) fun s s1 sN => ?_).trans
    (Nat.add_le_add_left (le_of_eq ?_) _)
  · have le : μ ≤ μ * s := Nat.le_mul_of_pos_right _ s1
    dsimp only; rw [sum_list]
    refine count_over fun k hk => (count_parts (d := d) (l := l) big (by omega) (fun i hi => few i (by omega)) fun j hj => few' j (by omega)).trans (le_of_eq ?_)
    rw [made, sum_list, Nat.sum_antidiagonal_eq_sum_range_succ fun i j => a.getD i 0 * e.getD j 0]
  · rw [sum_Ico_eq_sum_range, sum_list]
    exact sum_congr rfl fun s _ => by rw [Nat.add_comm 1 s]

open Classical in
/-- **The sum over all smallest unseen sets of `R` rounds with at most `W` errors**, from what is known about one round.  `g` is how much a set of this size counts, and
it does not grow. -/
theorem sum_rounds {μ W δ : ℕ} {a e : List ℕ} {g : ℕ → ℝ} (pos : ∀ N, 0 ≤ g N) (down : Antitone g) (hμ : ∀ y, d y = 0 ∨ μ ≤ wt (d y)) (big : ∀ w, Piece d w → δ ≤ wt w)
    (three : W < 3 * δ + μ) (few : ∀ i ≤ W, (univ.filter fun y => Smallest₁ d l y ∧ wt y = i).card ≤ a.getD i 0)
    (few' : ∀ j ≤ W - μ, (univ.filter fun w => Piece d w ∧ wt w = j).card ≤ e.getD j 0) :
    ∑ x ∈ univ.filter (fun x : Fin R → Bits n => Smallest d l x ∧ cost d x ≤ W), g (cost d x) ≤ ∑ N ∈ range (W + 1), allRounds n R μ a e N * g N := by
  have low : ∀ x ∈ univ.filter (fun x : Fin R → Bits n => Smallest d l x ∧ cost d x ≤ W), atLeast μ x ≤ cost d x := fun x hx => (mem_filter.1 hx).2.1.cost_ge hμ
  calc _ ≤ ∑ x ∈ univ.filter (fun x : Fin R → Bits n => Smallest d l x ∧ cost d x ≤ W), g (atLeast μ x) := sum_le_sum fun x hx => down (low x hx)
    _ = ∑ N ∈ range (W + 1), ∑ x ∈ (univ.filter fun x : Fin R → Bits n => Smallest d l x ∧ cost d x ≤ W).filter (atLeast μ · = N), g (atLeast μ x) :=
      (sum_fiberwise_of_maps_to (fun x hx => mem_range.2 (Nat.lt_succ_of_le ((low x hx).trans (mem_filter.1 hx).2.2))) _).symm
    _ ≤ _ := sum_le_sum fun N hN => by
      have hN := Nat.lt_succ_iff.1 (mem_range.1 hN)
      rw [sum_congr rfl fun x hx => by rw [(mem_filter.1 hx).2], sum_const, nsmul_eq_mul]
      refine mul_le_mul_of_nonneg_right (Nat.cast_le.2 ((card_le_card fun x hx => ?_).trans (counted big (by omega) (fun i hi => few i (by omega)) fun j hj => few' j (by omega)))) (pos N)
      obtain ⟨h1, h2⟩ := mem_filter.1 hx
      exact mem_filter.2 ⟨mem_univ x, (mem_filter.1 h1).2.1, h2⟩
end
end LogicalQ.Layers
