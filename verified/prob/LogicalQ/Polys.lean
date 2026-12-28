import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.GCongr
/-!
# Polynomials that the kernel compares

A polynomial is the list of its coefficients, `[a₀, a₁, …]`.  To show that it is not negative for all `u` between `0` and `e/D`, this range is cut into parts.  In a part from `l/D` to `h/D` each
step of Horner's rule has a lower end: a number that is not negative is taken times `l/D`, and a negative one times `h/D` (`lowest`).  The kernel computes these ends with integers.
-/
namespace LogicalQ.Layers
open Finset

/-- `a₀ + a₁·u + a₂·u² + …` -/
noncomputable def poly : List ℤ → ℝ → ℝ
  | [], _ => 0
  | a :: l, u => a + u * poly l u

theorem poly_sum (u : ℝ) : ∀ c : List ℤ, ∑ h ∈ range c.length, (c.getD h 0 : ℝ) * u ^ h = poly c u
  | [] => by simp [poly]
  | a :: c => by
    rw [List.length_cons, sum_range_succ', poly, ← poly_sum u c, mul_sum, add_comm]
    simp only [List.getD_cons_zero, pow_zero, mul_one, List.getD_cons_succ]
    congr 1
    exact sum_congr rfl fun h _ => by ring

def addP : List ℤ → List ℤ → List ℤ
  | [], b => b
  | a, [] => a
  | x :: a, y :: b => (x + y) :: addP a b
def scaleP (k : ℤ) (a : List ℤ) : List ℤ := a.map (k * ·)
def mulP : List ℤ → List ℤ → List ℤ
  | [], _ => []
  | x :: a, b => addP (scaleP x b) (0 :: mulP a b)
/-- `t·u^k` -/
def powP (t : ℤ) (k : ℕ) : List ℤ := List.replicate k 0 ++ [t]

variable (u : ℝ)
theorem poly_add : ∀ a b : List ℤ, poly (addP a b) u = poly a u + poly b u
  | [], b => by rw [addP, poly, zero_add]
  | x :: a, [] => by rw [addP, poly.eq_1, add_zero]; simp
  | x :: a, y :: b => by rw [addP, poly, poly, poly, poly_add a b]; push_cast; ring
theorem poly_scale (k : ℤ) : ∀ a : List ℤ, poly (scaleP k a) u = k * poly a u
  | [] => by simp [scaleP, poly]
  | x :: a => by
    have := poly_scale k a
    rw [scaleP] at this ⊢
    rw [List.map_cons, poly, this, poly]; push_cast; ring
theorem poly_mul (b : List ℤ) : ∀ a : List ℤ, poly (mulP a b) u = poly a u * poly b u
  | [] => by simp [mulP, poly]
  | x :: a => by rw [mulP, poly_add, poly_scale, poly, poly_mul b a, poly]; push_cast; ring
theorem poly_pow (t : ℤ) : ∀ k : ℕ, poly (powP t k) u = t * u ^ k
  | 0 => by simp [powP, poly]
  | k + 1 => by
    have := poly_pow t k
    rw [powP] at this ⊢
    rw [List.replicate_succ, List.cons_append, poly, this]; push_cast; ring

/-! ## Not negative between two numbers -/

/-- A lower end for `D^n·poly a u` with `n = a.length`, if `l ≤ D·u ≤ h`. -/
def lowest (D l h : ℕ) : List ℤ → ℤ
  | [] => 0
  | a :: c => let L := lowest D l h c; a * (D : ℤ) ^ (c.length + 1) + (if 0 ≤ L then (l : ℤ) else h) * L

theorem lowest_right {D l h : ℕ} {u : ℝ} (h1 : (l : ℝ) ≤ D * u) (h2 : D * u ≤ h) : ∀ a : List ℤ, (lowest D l h a : ℝ) ≤ (D : ℝ) ^ a.length * poly a u
  | [] => by simp [lowest, poly]
  | a :: c => by
    have ih := lowest_right h1 h2 c
    have step : ((if 0 ≤ lowest D l h c then (l : ℤ) else h : ℤ) : ℝ) * (lowest D l h c : ℝ) ≤ D * u * ((D : ℝ) ^ c.length * poly c u) := by
      have l0 : (0 : ℝ) ≤ l := Nat.cast_nonneg l
      split
      · rename_i pos
        have pos : (0 : ℝ) ≤ lowest D l h c := by exact_mod_cast pos
        calc (((l : ℕ) : ℤ) : ℝ) * (lowest D l h c : ℝ) = (l : ℝ) * lowest D l h c := by push_cast; ring
          _ ≤ D * u * lowest D l h c := mul_le_mul_of_nonneg_right h1 pos
          _ ≤ _ := mul_le_mul_of_nonneg_left ih (l0.trans h1)
      · rename_i neg
        have neg : (lowest D l h c : ℝ) ≤ 0 := by exact_mod_cast (not_le.1 neg).le
        calc (((h : ℕ) : ℤ) : ℝ) * (lowest D l h c : ℝ) = (h : ℝ) * lowest D l h c := by push_cast; ring
          _ ≤ D * u * lowest D l h c := mul_le_mul_of_nonpos_right h2 neg
          _ ≤ _ := mul_le_mul_of_nonneg_left ih (l0.trans h1)
    rw [lowest, poly, List.length_cons]
    push_cast at step ⊢
    calc _ ≤ (a : ℝ) * (D : ℝ) ^ (c.length + 1) + D * u * ((D : ℝ) ^ c.length * poly c u) := by linarith
      _ = _ := by ring

/-- `a` is not negative in each part of the range: from the first cut to the next one, and so on. -/
def nonneg (D : ℕ) (a : List ℤ) : List ℕ → Bool
  | l :: h :: cuts => decide (0 ≤ lowest D l h a) && nonneg D a (h :: cuts)
  | _ => true

theorem nonneg_right {D : ℕ} {a : List ℤ} (hD : 0 < D) {u : ℝ} : ∀ {l : ℕ} {cuts : List ℕ}, nonneg D a (l :: cuts) = true → (l : ℝ) ≤ D * u → D * u ≤ (cuts.getLastD l : ℕ) →
    0 ≤ poly a u ∨ D * u = l
  | l, [], _, h1, h2 => .inr (le_antisymm h2 h1)
  | l, h :: cuts, ok, h1, h2 => by
    rw [nonneg, Bool.and_eq_true] at ok
    by_cases le : D * u ≤ h
    · have low : (0 : ℝ) ≤ lowest D l h a := by exact_mod_cast of_decide_eq_true ok.1
      have := low.trans (lowest_right h1 le a)
      exact .inl (nonneg_of_mul_nonneg_right this (by positivity))
    · rcases nonneg_right hD ok.2 (not_le.1 le).le (by rwa [List.getLastD_cons] at h2) with r | r
      · exact .inl r
      · exact absurd r.le le

/-! ## Both ends of a theorem -/

/-- `a` is not negative for small `u`, and `b` for the others. -/
def inParts (D : ℕ) (a b : List ℤ) (cuts more : List ℕ) : Bool :=
  decide (0 < D ∧ cuts.length ≠ 1 ∧ cuts.head? = some 0 ∧ more.head? = cuts.getLast?) && (nonneg D a cuts && nonneg D b more)

theorem inParts_right {D : ℕ} {a b : List ℤ} {cuts more : List ℕ} (ok : inParts D a b cuts more = true) {u : ℝ} (h0 : 0 ≤ u) (h1 : D * u ≤ (more.getLastD 0 : ℕ)) :
    0 ≤ poly b u ∨ 0 ≤ poly a u := by
  simp only [inParts, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨hD, n1, first, next⟩, ha, hb⟩ := ok
  obtain ⟨cuts', rfl⟩ : ∃ l, cuts = 0 :: l := by
    cases cuts with
    | nil => simp at first
    | cons x l => simp at first; exact ⟨l, by rw [first]⟩
  obtain ⟨m, more', rfl⟩ : ∃ m l, more = m :: l := by
    cases more with
    | nil => simp [List.getLast?_cons] at next
    | cons x l => exact ⟨x, l, rfl⟩
  have e : cuts'.getLastD 0 = m := by
    rw [List.head?_cons, List.getLast?_cons] at next
    rw [List.getLastD_eq_getLast?]
    exact (Option.some.inj next).symm
  have small : D * u ≤ m → 0 ≤ poly a u := fun le => by
    obtain ⟨x, l, rfl⟩ : ∃ x l, cuts' = x :: l := by
      cases cuts' with
      | nil => simp at n1
      | cons x l => exact ⟨x, l, rfl⟩
    rcases nonneg_right hD ha (by rw [Nat.cast_zero]; positivity) (by rw [e]; exact le) with r | r
    · exact r
    · -- `u = 0` is in the first part
      rw [nonneg, Bool.and_eq_true] at ha
      have low : (0 : ℝ) ≤ lowest D 0 x a := by exact_mod_cast of_decide_eq_true ha.1
      exact nonneg_of_mul_nonneg_right (low.trans (lowest_right (le_of_eq r.symm) (by rw [r, Nat.cast_zero]; positivity) _)) (by positivity)
  rcases le_total (D * u) m with le | le
  · exact .inr (small le)
  · rcases nonneg_right hD hb le (by rwa [List.getLastD_cons] at h1) with r | r
    · exact .inl r
    · exact .inr (small r.le)

/-- For small `u` the end `U` is at least `f + (2·c)² + t·u^k`, and for the others at least 1. -/
def upperOk (U f c : List ℤ) (t : ℤ) (k D : ℕ) (cuts more : List ℕ) : Bool :=
  inParts D (addP U (scaleP (-1) (addP (addP f (scaleP 4 (mulP c c))) (powP t k)))) (addP U [-1]) cuts more

theorem upper_ok {U f c : List ℤ} {t : ℤ} {k D : ℕ} {cuts more : List ℕ} (ok : upperOk U f c t k D cuts more = true) {u : ℝ} (h0 : 0 ≤ u) (h1 : D * u ≤ (more.getLastD 0 : ℕ)) :
    1 ≤ poly U u ∨ poly f u + (2 * poly c u) ^ 2 + t * u ^ k ≤ poly U u := by
  refine (inParts_right ok h0 h1).imp (fun r => ?_) fun r => ?_
  · rw [poly_add] at r
    simp only [poly] at r
    push_cast at r
    linarith
  · rw [poly_add, poly_scale, poly_add, poly_add, poly_scale, poly_mul, poly_pow] at r
    push_cast at r
    nlinarith

/-- For small `u` the end `L` is at most `a`, and for the others it is not positive. -/
def lowerOk (L a : List ℤ) (D : ℕ) (cuts more : List ℕ) : Bool := inParts D (addP a (scaleP (-1) L)) (scaleP (-1) L) cuts more

theorem lower_ok {L a : List ℤ} {D : ℕ} {cuts more : List ℕ} (ok : lowerOk L a D cuts more = true) {u : ℝ} (h0 : 0 ≤ u) (h1 : D * u ≤ (more.getLastD 0 : ℕ)) :
    poly L u ≤ 0 ∨ poly L u ≤ poly a u := by
  refine (inParts_right ok h0 h1).imp (fun r => ?_) fun r => ?_
  · rw [poly_scale] at r; push_cast at r; linarith
  · rw [poly_add, poly_scale] at r; push_cast at r; linarith
end LogicalQ.Layers
