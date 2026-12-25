import ScalerProb.Shots

/-!
# Whole runs: after how many shots could anybody notice?

The total variation distance of two runs is at most the sum over their chunks. That is far too pessimistic for
the rounding errors of the column tables, which are small and independent: they add up like the steps of a random
walk. The right tool is the mean square of the likelihood ratio (`second`), which multiplies over independent
draws. `Close a b P Q` keeps account of both kinds of errors, and `Close.tv_le` says what they amount to.
-/

namespace ScalerProb

open Finset ProbabilityTheory
open scoped ENNReal NNReal Nat

variable {α β ι : Type*}

/-! ### The mean square of the likelihood ratio -/

/-- The mean under `q` of `(p / q)²`, that is `1 + χ²(p ‖ q)`. It is 1 for equal laws. -/
noncomputable def second (p q : PMF α) : ℝ≥0∞ := ∑' a, p a ^ 2 / q a

@[simp] theorem second_self (p : PMF α) : second p p = 1 := by
  rw [← p.tsum_coe]
  refine tsum_congr fun a => ?_
  by_cases h : p a = 0
  · simp [h]
  · rw [pow_two, ENNReal.mul_div_cancel_right h (p.apply_ne_top a)]

theorem two_mul_mul_le (u v t : ℝ≥0∞) (ht : t ≠ ∞) : 2 * t * u ≤ t ^ 2 * v + u ^ 2 / v := by
  rcases eq_or_ne u 0 with rfl | hu
  · simp
  rcases eq_or_ne v 0 with rfl | hv
  · simp [ENNReal.div_zero, hu]
  rcases eq_or_ne v ∞ with rfl | hv'
  · rcases eq_or_ne t 0 with rfl | ht0
    · simp
    · simp [ENNReal.mul_top, ht0]
  rcases eq_or_ne u ∞ with rfl | hu'
  · simp [ENNReal.top_div, hv']
  lift u to ℝ≥0 using hu'
  lift v to ℝ≥0 using hv'
  lift t to ℝ≥0 using ht
  have hv0 : v ≠ 0 := by simpa using hv
  have h : 2 * t * u ≤ t ^ 2 * v + u ^ 2 / v := by
    have hv1 : (0 : ℝ) < v := by positivity
    rw [← NNReal.coe_le_coe, ← sub_nonneg]
    push_cast
    rw [show (t : ℝ) ^ 2 * v + u ^ 2 / v - 2 * t * u = (t * v - u) ^ 2 / v by field_simp; ring]
    positivity
  rw [← ENNReal.coe_pow u, ← ENNReal.coe_div hv0]
  exact_mod_cast h

/-- The Cauchy-Schwarz inequality for quotients. -/
theorem sq_tsum_div_le (u v : ι → ℝ≥0∞) (hv : ∑' i, v i ≠ ∞) :
    (∑' i, u i) ^ 2 / ∑' i, v i ≤ ∑' i, u i ^ 2 / v i := by
  have h : ∀ t : ℝ≥0∞, t ≠ ∞ → 2 * t * ∑' i, u i ≤ t ^ 2 * ∑' i, v i + ∑' i, u i ^ 2 / v i := fun t ht => by
    rw [← ENNReal.tsum_mul_left, ← ENNReal.tsum_mul_left, ← ENNReal.tsum_add]
    exact ENNReal.tsum_le_tsum fun i => two_mul_mul_le _ _ t ht
  rcases eq_or_ne (∑' i, u i ^ 2 / v i) ∞ with hR | hR
  · rw [hR]; exact le_top
  rcases eq_or_ne (∑' i, v i) 0 with hV | hV
  · have hu : ∀ i, u i = 0 := fun i => by
      by_contra hi
      refine hR (ENNReal.tsum_eq_top_of_eq_top ⟨i, ?_⟩)
      rw [ENNReal.tsum_eq_zero.1 hV i, ENNReal.div_zero (pow_ne_zero 2 hi)]
    simp [hu]
  · have hU : ∑' i, u i ≠ ∞ := fun hU => by
      have := h 1 ENNReal.one_ne_top
      rw [hU, one_pow, one_mul, mul_one, ENNReal.mul_top two_ne_zero, top_le_iff] at this
      exact ENNReal.add_ne_top.2 ⟨hv, hR⟩ this
    have h' := h ((∑' i, u i) / ∑' i, v i) (ENNReal.div_ne_top hU hV)
    have e1 : 2 * ((∑' i, u i) / ∑' i, v i) * ∑' i, u i =
        (∑' i, u i) ^ 2 / ∑' i, v i + (∑' i, u i) ^ 2 / ∑' i, v i := by
      simp only [div_eq_mul_inv]; ring
    have e2 : ((∑' i, u i) / ∑' i, v i) ^ 2 * ∑' i, v i = (∑' i, u i) ^ 2 / ∑' i, v i := by
      rw [div_eq_mul_inv, mul_pow, mul_assoc, pow_two (∑' i, v i)⁻¹, mul_assoc, ENNReal.inv_mul_cancel hV hv, mul_one,
        ← div_eq_mul_inv]
    rw [e1, e2] at h'
    exact (ENNReal.add_le_add_iff_left (ENNReal.div_ne_top (ENNReal.pow_ne_top hU) hV)).1 h'

/-- Two random computations, compared step by step. -/
theorem second_bind_le (p q : PMF α) (f g : α → PMF β) :
    second (p.bind f) (q.bind g) ≤ ∑' a, p a ^ 2 / q a * second (f a) (g a) := by
  have h : ∀ a b, (p a * f a b) ^ 2 / (q a * g a b) = p a ^ 2 / q a * (f a b ^ 2 / g a b) := fun a b => by
    rw [div_eq_mul_inv, ENNReal.mul_inv (.inr ((g a).apply_ne_top b)) (.inl (q.apply_ne_top a)), mul_pow,
      div_eq_mul_inv, div_eq_mul_inv]
    ring
  calc second (p.bind f) (q.bind g) ≤ ∑' b, ∑' a, (p a * f a b) ^ 2 / (q a * g a b) :=
        ENNReal.tsum_le_tsum fun b => by
          rw [PMF.bind_apply, PMF.bind_apply]
          exact sq_tsum_div_le _ _ (by rw [← PMF.bind_apply]; exact PMF.apply_ne_top _ _)
    _ = _ := by
        rw [ENNReal.tsum_comm]
        simp only [h, ENNReal.tsum_mul_left]
        rfl

theorem second_bind_le' {p q : PMF α} {f g : α → PMF β} {x y : ℝ≥0∞} (h : second p q ≤ x)
    (h' : ∀ a, second (f a) (g a) ≤ y) : second (p.bind f) (q.bind g) ≤ x * y :=
  calc _ ≤ ∑' a, p a ^ 2 / q a * second (f a) (g a) := second_bind_le ..
    _ ≤ ∑' a, p a ^ 2 / q a * y := by gcongr with a; exact h' a
    _ = second p q * y := ENNReal.tsum_mul_right
    _ ≤ x * y := by gcongr

theorem second_map_le (p q : PMF α) (f : α → β) : second (p.map f) (q.map f) ≤ second p q := by
  have := second_bind_le' (f := PMF.pure ∘ f) (g := PMF.pure ∘ f) (le_refl (second p q))
    fun a => (second_self _).le
  rwa [mul_one] at this

theorem second_draws_le (p q : PMF α) (n : ℕ) : second (draws p n) (draws q n) ≤ second p q ^ n := by
  induction n with
  | zero => simp [draws]
  | succ n ih =>
    rw [pow_succ']
    exact second_bind_le' le_rfl fun a => (second_map_le ..).trans ih

/-- The chi-squared distance `Σ (p - q)² / q`. (In `ℝ≥0∞`, `x - y` is 0 for `x ≤ y`, so that the sum of `p - q`
and `q - p` is the absolute difference.) -/
noncomputable def chi2 (p q : PMF α) : ℝ≥0∞ := ∑' a, (p a - q a + (q a - p a)) ^ 2 / q a

theorem second_eq (p q : PMF α) : second p q = chi2 p q + 1 := by
  have h2 : ∀ a, (p a - q a + (q a - p a)) ^ 2 / q a + 2 * p a = p a ^ 2 / q a + q a := fun a => by
    have hp := p.apply_ne_top a
    have hq := q.apply_ne_top a
    generalize p a = x at *
    generalize q a = y at *
    lift x to ℝ≥0 using hp
    lift y to ℝ≥0 using hq
    rcases eq_or_ne y 0 with rfl | hy
    · rcases eq_or_ne x 0 with rfl | hx
      · simp
      · simp [ENNReal.div_zero, hx]
    rcases le_total x y with h | h
    · obtain ⟨d, rfl⟩ := exists_add_of_le h
      rw [tsub_eq_zero_of_le (by exact_mod_cast h), zero_add, ENNReal.coe_add,
        ENNReal.add_sub_cancel_left ENNReal.coe_ne_top, ← ENNReal.coe_add, ← ENNReal.coe_pow, ← ENNReal.coe_pow,
        ← ENNReal.coe_div hy, ← ENNReal.coe_div hy]
      norm_cast
      field_simp
      ring
    · obtain ⟨d, rfl⟩ := exists_add_of_le h
      rw [tsub_eq_zero_of_le (a := (y : ℝ≥0∞)) (by exact_mod_cast h), add_zero, ENNReal.coe_add,
        ENNReal.add_sub_cancel_left ENNReal.coe_ne_top, ← ENNReal.coe_add, ← ENNReal.coe_pow, ← ENNReal.coe_pow,
        ← ENNReal.coe_div hy, ← ENNReal.coe_div hy]
      norm_cast
      field_simp
      ring
  have h : ∑' a, ((p a - q a + (q a - p a)) ^ 2 / q a + 2 * p a) = ∑' a, (p a ^ 2 / q a + q a) := tsum_congr h2
  rw [ENNReal.tsum_add, ENNReal.tsum_add, ENNReal.tsum_mul_left, p.tsum_coe, q.tsum_coe, mul_one] at h
  refine ((ENNReal.add_left_inj ENNReal.one_ne_top).1 ?_).symm
  rw [add_assoc, one_add_one_eq_two]
  exact h

/-- `second` bounds the total variation distance: `(2 tv)² ≤ χ²`. -/
theorem two_mul_tv_sq_le (p q : PMF α) : (2 * tv p q) ^ 2 + 1 ≤ second p q := by
  have h1 : 2 * tv p q = ∑' a, (p a - q a + (q a - p a)) := by
    rw [ENNReal.tsum_add, two_mul]
    nth_rw 2 [tv_comm]
    rfl
  have h2 := sq_tsum_div_le (fun a => p a - q a + (q a - p a)) q q.tsum_coe_ne_top
  rw [q.tsum_coe, div_one, ← h1] at h2
  rw [second_eq]
  gcongr
  exact h2

/-- The chi-squared distance is finite if `p` has finitely many outcomes, all of which are possible under `q`. -/
theorem chi2_ne_top {p q : PMF α} (s : Finset α) (h : ∀ a, p a ≠ 0 → a ∈ s ∧ q a ≠ 0) : chi2 p q ≠ ∞ := by
  have h0 : second p q ≠ ∞ := by
    rw [second, tsum_eq_sum (s := s) fun a ha => by
      rw [not_not.1 fun h' => ha (h a h').1, zero_pow two_ne_zero, ENNReal.zero_div]]
    refine ENNReal.sum_ne_top.2 fun a _ => ?_
    by_cases hp : p a = 0
    · simp [hp]
    · exact ENNReal.div_ne_top (ENNReal.pow_ne_top (p.apply_ne_top a)) (h a hp).2
  rw [second_eq] at h0
  exact ne_top_of_le_ne_top h0 le_self_add

/-! ### Two kinds of errors -/

/-- `P` is close to `Q`, with an account of the errors in between: there is a law `M` at distance at most `a`
from `P`, whose likelihood ratio to `Q` has mean square at most `exp b`. -/
def Close (a : ℝ≥0∞) (b : ℝ) (P Q : PMF α) : Prop :=
  ∃ M, tv P M ≤ a ∧ second M Q ≤ ENNReal.ofReal (Real.exp b)

/-- What the two errors amount to: `a + √(exp b - 1) / 2`. -/
theorem Close.tv_le {a : ℝ≥0∞} {b : ℝ} {P Q : PMF α} (h : Close a b P Q) :
    tv P Q ≤ a + ENNReal.ofReal (√(Real.exp b - 1) / 2) := by
  obtain ⟨M, h1, h2⟩ := h
  refine (tv_triangle P M Q).trans (add_le_add h1 ?_)
  have h3 := (two_mul_tv_sq_le M Q).trans h2
  have hfin : tv M Q ≠ ∞ := fun h => by
    rw [h, ENNReal.mul_top two_ne_zero, ENNReal.top_pow two_ne_zero, top_add, top_le_iff] at h3
    exact ENNReal.ofReal_ne_top h3
  rw [← ENNReal.ofReal_toReal hfin] at h3 ⊢
  refine ENNReal.ofReal_le_ofReal ?_
  have h4 : (2 * (tv M Q).toReal) ^ 2 + 1 ≤ Real.exp b := by
    rw [← ENNReal.ofReal_le_ofReal_iff (Real.exp_pos b).le, ENNReal.ofReal_add (by positivity) zero_le_one,
      ENNReal.ofReal_pow (by positivity), ENNReal.ofReal_mul zero_le_two, ENNReal.ofReal_one, ENNReal.ofReal_ofNat]
    exact h3
  have h5 := Real.le_sqrt_of_sq_le (show (2 * (tv M Q).toReal) ^ 2 ≤ Real.exp b - 1 by linarith)
  linarith

theorem Close.refl (P : PMF α) : Close 0 0 P P := ⟨P, by simp, by simp⟩

/-- Only the first kind of error: any two laws are close with `a = tv P Q`. -/
theorem Close.of_tv {a : ℝ≥0∞} {P Q : PMF α} (h : tv P Q ≤ a) : Close a 0 P Q := ⟨Q, h, by simp⟩

theorem Close.mono {a a' : ℝ≥0∞} {b b' : ℝ} {P Q : PMF α} (h : Close a b P Q) (ha : a ≤ a') (hb : b ≤ b') :
    Close a' b' P Q := by
  obtain ⟨M, h1, h2⟩ := h
  exact ⟨M, h1.trans ha, h2.trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 hb))⟩

/-- Errors of successive steps add up. -/
theorem Close.bind {a a' : ℝ≥0∞} {b b' : ℝ} {p q : PMF α} {f g : α → PMF β} (h : Close a b p q)
    (h' : ∀ x, Close a' b' (f x) (g x)) : Close (a + a') (b + b') (p.bind f) (q.bind g) := by
  obtain ⟨M, h1, h2⟩ := h
  choose N h3 h4 using h'
  refine ⟨M.bind N, ?_, ?_⟩
  · calc _ ≤ tv p M + ∑' x, M x * tv (f x) (N x) := tv_bind_le ..
      _ ≤ a + ∑' x, M x * a' := by gcongr with x; exact h3 x
      _ = a + a' := by rw [ENNReal.tsum_mul_right, M.tsum_coe, one_mul]
  · rw [Real.exp_add, ENNReal.ofReal_mul (Real.exp_pos b).le]
    exact second_bind_le' h2 h4

theorem Close.map {a : ℝ≥0∞} {b : ℝ} {p q : PMF α} (h : Close a b p q) (f : α → β) :
    Close a b (p.map f) (q.map f) := by
  have := h.bind (f := PMF.pure ∘ f) (g := PMF.pure ∘ f) fun x => Close.refl _
  rwa [add_zero, add_zero] at this

/-- Errors of independent parts add up, for example those of the chunks of a run. -/
theorem Close.indep {n : ℕ} {a : Fin n → ℝ≥0∞} {b : Fin n → ℝ} {p q : Fin n → PMF α}
    (h : ∀ i, Close (a i) (b i) (p i) (q i)) : Close (∑ i, a i) (∑ i, b i) (indep p) (indep q) := by
  induction n with
  | zero =>
    have : ScalerProb.indep p = ScalerProb.indep q := by ext x; simp [indep_apply]
    rw [this]
    simpa using Close.refl _
  | succ n ih =>
    rw [indep_succ, indep_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
    exact (h 0).bind fun x => (ih fun i => h i.succ).map _

theorem Close.indep_const {a : ℝ≥0∞} {b : ℝ} {p q : PMF α} (n : ℕ) (h : Close a b p q) :
    Close (n * a) (n * b) (ScalerProb.indep fun _ : Fin n => p) (ScalerProb.indep fun _ : Fin n => q) := by
  simpa using Close.indep fun _ : Fin n => h

/-! ### Streams of events -/

/-- `Σ_n Pois(n; Λ) (1 + χ)^n = exp (Λ χ)`. -/
theorem tsum_poisson_mul_pow (Λ χ : ℝ≥0) :
    ∑' n, poissonPMF Λ n * (1 + χ : ℝ≥0∞) ^ n = ENNReal.ofReal (Real.exp (Λ * χ)) := by
  have h : ∀ n, poissonPMF Λ n * (1 + χ : ℝ≥0∞) ^ n =
      ENNReal.ofReal (Real.exp (Λ * χ)) * poissonPMF (Λ * (1 + χ)) n := fun n => by
    have he : Real.exp (-Λ) = Real.exp (Λ * χ) * Real.exp (-(Λ * (1 + χ) : ℝ≥0)) := by
      rw [← Real.exp_add]; congr 1; push_cast; ring
    rw [poisson_apply, poisson_apply, he, ENNReal.ofReal_mul (Real.exp_pos _).le]
    push_cast
    rw [mul_pow]
    ring
  simp only [h, ENNReal.tsum_mul_left, PMF.tsum_coe, mul_one]

/-- **Tables.** Draw the number of events from the table law `r` instead of Poisson(Λ), and the events from the
table law `p` instead of `q`. The first error counts with its total variation distance, the second one with the
expected number of events times the chi-squared distance. -/
theorem close_events (r : PMF ℕ) (Λ : ℝ≥0) {p q : PMF α} (h : chi2 p q ≠ ∞) :
    Close (tv r (poissonPMF Λ)) (Λ * (chi2 p q).toReal) (r.bind (draws p)) ((poissonPMF Λ).bind (draws q)) := by
  refine ⟨(poissonPMF Λ).bind (draws p), tv_bind_left_le .., (second_bind_le ..).trans ?_⟩
  have hsecond : second p q = 1 + ((chi2 p q).toNNReal : ℝ≥0∞) := by
    rw [second_eq, ENNReal.coe_toNNReal h, add_comm]
  rw [← ENNReal.coe_toNNReal_eq_toReal, ← tsum_poisson_mul_pow]
  refine ENNReal.tsum_le_tsum fun n => ?_
  have h0 : poissonPMF Λ n ^ 2 / poissonPMF Λ n = poissonPMF Λ n := by
    by_cases h : poissonPMF Λ n = 0
    · simp [h]
    · rw [pow_two, ENNReal.mul_div_cancel_right h (PMF.apply_ne_top _ _)]
  rw [h0, ← hsecond]
  gcongr
  exact second_draws_le ..

end ScalerProb
