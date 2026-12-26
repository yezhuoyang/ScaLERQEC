import Mathlib.Probability.Distributions.Poisson.Basic
import Mathlib.Probability.Distributions.Uniform
import Mathlib.Topology.Algebra.InfiniteSum.NatInt

/-!
# Laws, independence and total variation distance

All random objects of the sampler are discrete, so a law is a `PMF`. This file adds what Mathlib does
not have yet: independent draws (`draws`, `indep`) and the total variation distance (`tv`).
-/

namespace ScalerProb

open Finset ProbabilityTheory
open scoped ENNReal NNReal

variable {α β ι κ : Type*}

/-! ### Total variation distance -/

/-- Total variation distance of two laws: the sum of all positive differences `p a - q a` (subtraction
in `ℝ≥0∞` stops at 0). `prob_le_add_tv` and `exists_prob_eq_add_tv` say that it is the largest amount by
which the probabilities of any event differ. -/
noncomputable def tv (p q : PMF α) : ℝ≥0∞ := ∑' a, (p a - q a)

@[simp] theorem tv_self (p : PMF α) : tv p p = 0 := by simp [tv]

theorem tv_comm (p q : PMF α) : tv p q = tv q p := by
  have key : ∀ p q : PMF α, 1 + tv p q = ∑' a, max (q a) (p a) := fun p q => by
    rw [← q.tsum_coe, tv, ← ENNReal.tsum_add]
    exact tsum_congr fun a => add_tsub_eq_max
  refine (ENNReal.add_right_inj ENNReal.one_ne_top).1 ?_
  rw [key, key]
  exact tsum_congr fun a => max_comm _ _

theorem tv_triangle (p q r : PMF α) : tv p r ≤ tv p q + tv q r := by
  rw [tv, tv, tv, ← ENNReal.tsum_add]
  exact ENNReal.tsum_le_tsum fun a => tsub_le_tsub_add_tsub

/-- No event is more probable under `p` than under `q` by more than `tv p q`. -/
theorem prob_le_add_tv (p q : PMF α) (A : Set α) :
    p.toOuterMeasure A ≤ q.toOuterMeasure A + tv p q := by
  classical
  rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, tv, ← ENNReal.tsum_add]
  refine ENNReal.tsum_le_tsum fun a => ?_
  by_cases h : a ∈ A
  · simpa [h] using le_add_tsub
  · simp [h]

/-- The bound is attained, so `tv` is exactly the largest difference. -/
theorem exists_prob_eq_add_tv (p q : PMF α) :
    ∃ A : Set α, p.toOuterMeasure A = q.toOuterMeasure A + tv p q := by
  classical
  refine ⟨{a | q a ≤ p a}, ?_⟩
  rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, tv, ← ENNReal.tsum_add]
  refine tsum_congr fun a => ?_
  by_cases h : q a ≤ p a
  · simp [h, add_tsub_cancel_of_le h]
  · simp [h, tsub_eq_zero_of_le (le_of_not_ge h)]

/-- The distance is half of the sum of all differences. -/
theorem two_mul_tv (p q : PMF α) : 2 * tv p q = ∑' a, ENNReal.ofReal |(p a).toReal - (q a).toReal| := by
  rw [two_mul]
  nth_rw 2 [tv_comm]
  rw [tv, tv, ← ENNReal.tsum_add]
  refine tsum_congr fun a => ?_
  have hp := p.apply_ne_top a
  have hq := q.apply_ne_top a
  rcases le_total (p a) (q a) with h | h
  · rw [tsub_eq_zero_of_le h, zero_add, abs_sub_comm,
      abs_of_nonneg (sub_nonneg.2 ((ENNReal.toReal_le_toReal hp hq).2 h)),
      ENNReal.ofReal_sub _ ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hp, ENNReal.ofReal_toReal hq]
  · rw [tsub_eq_zero_of_le h, add_zero, abs_of_nonneg (sub_nonneg.2 ((ENNReal.toReal_le_toReal hq hp).2 h)),
      ENNReal.ofReal_sub _ ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hp, ENNReal.ofReal_toReal hq]

/-- Total variation distance of two random computations: first the distance of their inputs, then the
mean distance of what they do with the same input. -/
theorem tv_bind_le (p q : PMF α) (f g : α → PMF β) :
    tv (p.bind f) (q.bind g) ≤ tv p q + ∑' a, q a * tv (f a) (g a) := by
  have h1 : ∀ x y u v : ℝ≥0∞, x * u - y * v ≤ (x - y) * u + y * (u - v) := fun x y u v => by
    rw [tsub_le_iff_right, add_assoc, ← mul_add]
    calc x * u ≤ (x - y + y) * u := by gcongr; exact le_tsub_add
      _ = (x - y) * u + y * u := add_mul ..
      _ ≤ _ := by gcongr; exact le_tsub_add
  calc tv (p.bind f) (q.bind g) ≤ ∑' b, ∑' a, (p a * f a b - q a * g a b) := by
        refine ENNReal.tsum_le_tsum fun b => ?_
        rw [PMF.bind_apply, PMF.bind_apply, tsub_le_iff_right, ← ENNReal.tsum_add]
        exact ENNReal.tsum_le_tsum fun a => le_tsub_add
    _ ≤ ∑' b, ∑' a, ((p a - q a) * f a b + q a * (f a b - g a b)) :=
        ENNReal.tsum_le_tsum fun b => ENNReal.tsum_le_tsum fun a => h1 ..
    _ = tv p q + ∑' a, q a * tv (f a) (g a) := by
        rw [ENNReal.tsum_comm]
        simp only [ENNReal.tsum_add, ENNReal.tsum_mul_left, PMF.tsum_coe, mul_one, tv]

theorem tv_bind_left_le (p q : PMF α) (f : α → PMF β) : tv (p.bind f) (q.bind f) ≤ tv p q := by
  simpa using tv_bind_le p q f f

theorem tv_map_le (p q : PMF α) (f : α → β) : tv (p.map f) (q.map f) ≤ tv p q :=
  tv_bind_left_le p q _

/-! ### Independent draws -/

/-- `n` independent draws from `q`, as a list. -/
noncomputable def draws (q : PMF α) : ℕ → PMF (List α)
  | 0 => PMF.pure []
  | n + 1 => q.bind fun a => (draws q n).map (a :: ·)

theorem map_cons_apply [DecidableEq α] (p : PMF (List α)) (a c : α) (l : List α) :
    p.map (a :: ·) (c :: l) = if c = a then p l else 0 := by
  classical
  rw [PMF.map_apply]
  split_ifs with h
  · subst h
    rw [tsum_eq_single l fun l' hl' => by simp [hl'.symm]]
    simp
  · simp [h]

/-- The probability of drawing exactly the list `l`. -/
theorem draws_apply (q : PMF α) (n : ℕ) (l : List α) :
    draws q n l = if l.length = n then (l.map q).prod else 0 := by
  classical
  induction n generalizing l with
  | zero => cases l <;> simp [draws]
  | succ n ih =>
    rw [draws, PMF.bind_apply]
    cases l with
    | nil => simp
    | cons c l =>
      simp only [map_cons_apply, ih]
      rw [tsum_eq_single c fun a ha => by simp [ha.symm]]
      simp

/-- Sampling from a rounded table instead of the exact law costs at most `tv` per draw. -/
theorem tv_draws_le (p q : PMF α) (n : ℕ) : tv (draws p n) (draws q n) ≤ n * tv p q := by
  induction n with
  | zero => simp [draws]
  | succ n ih =>
    calc _ ≤ tv p q + ∑' a, q a * tv ((draws p n).map (a :: ·)) ((draws q n).map (a :: ·)) :=
          tv_bind_le ..
      _ ≤ tv p q + ∑' a, q a * (n * tv p q) := by
          gcongr with a
          exact (tv_map_le ..).trans ih
      _ = _ := by
          rw [ENNReal.tsum_mul_right, PMF.tsum_coe, Nat.cast_add, Nat.cast_one]
          ring

/-- A Poisson variable has mean `Λ`. -/
theorem tsum_poisson_mul_self (Λ : ℝ≥0) : ∑' n, poissonPMF Λ n * n = Λ := by
  have h : ∀ n : ℕ, poissonPMF Λ (n + 1) * (n + 1 : ℕ) = Λ * poissonPMF Λ n := fun n => by
    simp only [← poissonPMFReal_ofReal_eq_poissonPMF]
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul poissonPMFReal_nonneg,
      ← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_mul Λ.coe_nonneg]
    congr 1
    simp only [poissonPMFReal, Nat.factorial_succ, Nat.cast_mul, pow_succ]
    field_simp
  rw [tsum_eq_zero_add' ENNReal.summable]
  simp only [h, ENNReal.tsum_mul_left, PMF.tsum_coe]
  simp

/-- The error of a sampler that draws the number of events from the table law `r` instead of
Poisson(Λ), and each event from the table law `p` instead of `q`. -/
theorem tv_events_le (r : PMF ℕ) (Λ : ℝ≥0) (p q : PMF α) :
    tv (r.bind (draws p)) ((poissonPMF Λ).bind (draws q)) ≤ tv r (poissonPMF Λ) + Λ * tv p q :=
  calc _ ≤ tv r (poissonPMF Λ) + ∑' n, poissonPMF Λ n * tv (draws p n) (draws q n) := tv_bind_le ..
    _ ≤ tv r (poissonPMF Λ) + ∑' n, poissonPMF Λ n * (n * tv p q) := by
        gcongr with n
        exact tv_draws_le ..
    _ = _ := by simp only [← mul_assoc, ENNReal.tsum_mul_right, tsum_poisson_mul_self]

/-! ### Independent families -/

theorem tsum_fin_prod (n : ℕ) (f : Fin n → α → ℝ≥0∞) :
    ∑' x : Fin n → α, ∏ i, f i (x i) = ∏ i, ∑' a, f i a := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [← (Fin.consEquiv fun _ => α).tsum_eq, ENNReal.tsum_prod']
    simp only [Fin.consEquiv, Equiv.coe_fn_mk, Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ,
      ENNReal.tsum_mul_left, ENNReal.tsum_mul_right, ih fun i => f i.succ]

theorem tsum_prod [Fintype ι] (f : ι → α → ℝ≥0∞) :
    ∑' x : ι → α, ∏ i, f i (x i) = ∏ i, ∑' a, f i a := by
  let e := Fintype.equivFin ι
  rw [← (Equiv.arrowCongr e.symm (Equiv.refl α)).tsum_eq, ← e.symm.prod_comp,
    ← tsum_fin_prod _ fun j => f (e.symm j)]
  refine tsum_congr fun x => ?_
  rw [← e.symm.prod_comp]
  simp

/-- The law of independent `x i ~ p i`. -/
noncomputable def indep [Fintype ι] (p : ι → PMF α) : PMF (ι → α) :=
  ⟨fun x => ∏ i, p i (x i), ENNReal.summable.hasSum_iff.2 (by rw [tsum_prod]; simp)⟩

theorem indep_apply [Fintype ι] (p : ι → PMF α) (x : ι → α) : indep p x = ∏ i, p i (x i) := rfl

/-- Functions of different members of an independent family are independent. -/
theorem indep_map [Fintype ι] (p : ι → PMF α) (f : ι → α → β) :
    (indep p).map (fun x i => f i (x i)) = indep fun i => (p i).map (f i) := by
  classical
  ext y
  simp only [PMF.map_apply, indep_apply, ← tsum_prod, funext_iff, prod_ite_zero, mem_univ,
    forall_true_left]

/-- Independent random computations with independent inputs are independent. -/
theorem indep_bind [Fintype ι] (p : ι → PMF α) (f : ι → α → PMF β) :
    ((indep p).bind fun x => indep fun i => f i (x i)) = indep fun i => (p i).bind (f i) := by
  ext y
  simp only [PMF.bind_apply, indep_apply, ← prod_mul_distrib]
  exact tsum_prod fun i a => p i a * f i a (y i)

/-- The sequence `a, x 0, x 1, …`. -/
def push {n : ℕ} (a : α) (x : Fin n → α) : Fin (n + 1) → α := Fin.cons a x

@[simp] theorem push_zero {n : ℕ} (a : α) (x : Fin n → α) : push a x 0 = a := rfl

@[simp] theorem push_succ {n : ℕ} (a : α) (x : Fin n → α) (i : Fin n) : push a x i.succ = x i := rfl

theorem push_inj {n : ℕ} {a b : α} {x y : Fin n → α} : push a x = push b y ↔ a = b ∧ x = y := Fin.cons_inj

/-- An independent sequence is drawn by drawing its first member, and then the others. -/
theorem indep_succ {n : ℕ} (p : Fin (n + 1) → PMF α) :
    indep p = (p 0).bind fun a => (indep fun i : Fin n => p i.succ).map (push a) := by
  classical
  ext x
  obtain ⟨a, x, rfl⟩ : ∃ a x', x = push a x' := ⟨x 0, Fin.tail x, (Fin.cons_self_tail x).symm⟩
  have h : ∀ b, (indep fun i : Fin n => p i.succ).map (push b) (push a x) =
      if a = b then (indep fun i : Fin n => p i.succ) x else 0 := fun b => by
    simp only [PMF.map_apply, push_inj, ite_and]
    split_ifs
    · rw [tsum_eq_single x fun y hy => if_neg hy.symm, if_pos rfl]
    · simp
  simp only [PMF.bind_apply, h]
  rw [tsum_eq_single a fun b hb => by rw [if_neg hb.symm, mul_zero], if_pos rfl]
  simp [indep_apply, Fin.prod_univ_succ]

/-- `n` draws are an independent sequence: entry `i` of the list has the law of one draw, for all `i < n`. -/
theorem draws_indep (q : PMF α) (n : ℕ) (f : α → β) (d : α) :
    (draws q n).map (fun l (i : Fin n) => f (l.getD i d)) = indep fun _ => q.map f := by
  induction n with
  | zero =>
    ext x
    rw [draws, PMF.pure_map, PMF.pure_apply, if_pos (Subsingleton.elim _ _)]
    simp [indep_apply]
  | succ n ih =>
    rw [indep_succ, draws, PMF.map_bind, PMF.bind_map]
    congr 1
    funext a
    rw [Function.comp_apply, ← ih, PMF.map_comp, PMF.map_comp]
    congr 1
    funext l i
    refine Fin.cases ?_ (fun i => ?_) i <;> simp

theorem map_equiv_apply (p : PMF α) (e : α ≃ β) (b : β) : p.map e b = p (e.symm b) := by
  classical
  rw [PMF.map_apply, tsum_eq_single (e.symm b) fun a ha => if_neg fun h => ha (by simp [h])]
  simp

/-- An independent family with two indices, seen as an independent family of independent families. -/
theorem indep_curry [Fintype ι] [Fintype κ] (p : ι → κ → PMF α) :
    (indep fun x : ι × κ => p x.1 x.2).map (fun x i k => x (i, k)) = indep fun i => indep (p i) := by
  ext y
  refine (map_equiv_apply _ (Equiv.curry ι κ α) y).trans ?_
  simp [indep_apply, Fintype.prod_prod_type]

end ScalerProb
