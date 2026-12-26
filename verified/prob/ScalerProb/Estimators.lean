import ScalerProb.Poisson
import Mathlib.Probability.Moments.Variance
import Mathlib.Probability.Independence.Basic

/-!
# T6 and T7: the estimators

A shot fails or not depending on its fault events, and perhaps on further random choices (coins, leaked
readouts): `shot l : PMF Bool` is the law of "fails" given the list `l` of events. The logical error rate
is the probability of failure when the events are a Poisson stream (`failureRate`), and `failAt q shot n`
is the probability of failure given exactly `n` events, the `f_n` of stratified sampling.
-/

namespace ScalerProb

open Finset ProbabilityTheory MeasureTheory
open scoped ENNReal NNReal

variable {α : Type*}

/-- `f_n`: the probability that a shot with exactly `n` events, drawn with law `q`, fails. -/
noncomputable def failAt (q : PMF α) (shot : List α → PMF Bool) (n : ℕ) : ℝ≥0∞ :=
  ((draws q n).bind shot) true

/-- The logical error rate: the probability that a shot fails, if the number of its events is Poisson
with mean `Λ` and the events have law `q`. -/
noncomputable def failureRate (Λ : ℝ≥0) (q : PMF α) (shot : List α → PMF Bool) : ℝ≥0∞ :=
  (((poissonPMF Λ).bind (draws q)).bind shot) true

/-- `LER = Σ_n Pois(n; Λ) f_n`, for every noise model. -/
theorem failureRate_eq_tsum (Λ : ℝ≥0) (q : PMF α) (shot : List α → PMF Bool) :
    failureRate Λ q shot = ∑' n, poissonPMF Λ n * failAt q shot n := by
  simp only [failureRate, failAt, PMF.bind_bind, PMF.bind_apply]

theorem failAt_eq_tsum (q : PMF α) (shot : List α → PMF Bool) (n : ℕ) :
    failAt q shot n = ∑' l, draws q n l * shot l true := rfl

/-! ### Stratified sampling -/

section Stratified

variable {Ω : Type*}

/-- The stratified estimator. For every stratum `n ∈ S` (number of events) it takes `m n` shots; shot `j`
of stratum `n` fails iff `Z n j`. The fractions of failures are added up with the weights `w n`. -/
noncomputable def stratified (S : Finset ℕ) (w : ℕ → ℝ) (m : ℕ → ℕ) (Z : ℕ → ℕ → Ω → Bool) (ω : Ω) : ℝ :=
  ∑ n ∈ S, w n * ((#{j ∈ range (m n) | Z n j ω} : ℝ) / m n)

variable {S : Finset ℕ} {w f : ℕ → ℝ} {m : ℕ → ℕ} {Z : ℕ → ℕ → Ω → Bool}

/-- One shot's share in the estimator. -/
noncomputable def share (w : ℕ → ℝ) (m : ℕ → ℕ) (Z : ℕ → ℕ → Ω → Bool) (p : (_ : ℕ) × ℕ) (ω : Ω) : ℝ :=
  w p.1 / m p.1 * if Z p.1 p.2 ω then 1 else 0

theorem stratified_eq_sum :
    stratified S w m Z = ∑ p ∈ S.sigma fun n => range (m n), share w m Z p := by
  funext ω
  rw [Finset.sum_apply, sum_sigma, stratified]
  refine sum_congr rfl fun n _ => ?_
  simp only [share, ← mul_sum, sum_boole]
  ring

theorem indicator_bool_eq (z : Ω → Bool) :
    (fun ω => if z ω then (1 : ℝ) else 0) = Set.indicator {ω | z ω} 1 := by
  funext ω
  simp [Set.indicator_apply]

variable [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

theorem memLp_share (hZ : ∀ n j, Measurable (Z n j)) (p : (_ : ℕ) × ℕ) : MemLp (share w m Z p) 2 P := by
  refine MemLp.const_mul ?_ _
  rw [indicator_bool_eq]
  exact memLp_indicator_const 2 (hZ _ _ (measurableSet_singleton true)) 1 (Or.inr (measure_ne_top _ _))

omit [IsProbabilityMeasure P] in
theorem integral_share (hZ : ∀ n j, Measurable (Z n j)) (hf : ∀ n ∈ S, ∀ j, P.real {ω | Z n j ω} = f n)
    {p : (_ : ℕ) × ℕ} (hp : p.1 ∈ S) : ∫ ω, share w m Z p ω ∂P = w p.1 / m p.1 * f p.1 := by
  have hs : MeasurableSet {ω | Z p.1 p.2 ω} := hZ _ _ (measurableSet_singleton true)
  simp only [share]
  rw [integral_const_mul, indicator_bool_eq, integral_indicator_one hs, hf _ hp]

theorem variance_share (hZ : ∀ n j, Measurable (Z n j)) (hf : ∀ n ∈ S, ∀ j, P.real {ω | Z n j ω} = f n)
    {p : (_ : ℕ) × ℕ} (hp : p.1 ∈ S) :
    Var[share w m Z p; P] = (w p.1 / m p.1) ^ 2 * (f p.1 * (1 - f p.1)) := by
  have hs : MeasurableSet {ω | Z p.1 p.2 ω} := hZ _ _ (measurableSet_singleton true)
  have h2 : MemLp (Set.indicator {ω | Z p.1 p.2 ω} (1 : Ω → ℝ)) 2 P :=
    memLp_indicator_const 2 hs 1 (Or.inr (measure_ne_top _ _))
  have hsq : (Set.indicator {ω | Z p.1 p.2 ω} (1 : Ω → ℝ)) ^ 2 = Set.indicator {ω | Z p.1 p.2 ω} 1 := by
    funext ω
    by_cases h : Z p.1 p.2 ω <;> simp [h]
  unfold share
  rw [variance_const_mul, indicator_bool_eq, variance_eq_sub h2, hsq, integral_indicator_one hs, hf _ hp]
  ring

/-- **T6, stratified sampling is unbiased.** If a shot of stratum `n` fails with probability `f n`, the
estimator has mean `Σ_{n ∈ S} w n · f n`. -/
theorem stratified_mean (hZ : ∀ n j, Measurable (Z n j)) (hf : ∀ n ∈ S, ∀ j, P.real {ω | Z n j ω} = f n)
    (hm : ∀ n ∈ S, m n ≠ 0) : ∫ ω, stratified S w m Z ω ∂P = ∑ n ∈ S, w n * f n := by
  rw [stratified_eq_sum]
  simp only [Finset.sum_apply]
  rw [integral_finset_sum _ fun p _ => (memLp_share hZ p).integrable (by norm_num),
    sum_congr rfl fun p hp => integral_share hZ hf (mem_sigma.1 hp).1, sum_sigma]
  refine sum_congr rfl fun n hn => ?_
  have : (m n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (hm n hn)
  simp only [sum_const, card_range, nsmul_eq_mul]
  field_simp

/-- **T6, its variance.** If the shots are independent, the variance is
`Σ_{n ∈ S} (w n)² · f n (1 - f n) / m n`. -/
theorem stratified_variance (hZ : ∀ n j, Measurable (Z n j)) (hf : ∀ n ∈ S, ∀ j, P.real {ω | Z n j ω} = f n)
    (hm : ∀ n ∈ S, m n ≠ 0) (hind : iIndepFun (fun p : (_ : ℕ) × ℕ => Z p.1 p.2) P) :
    Var[stratified S w m Z; P] = ∑ n ∈ S, w n ^ 2 * (f n * (1 - f n) / m n) := by
  have hpair : Set.Pairwise (S.sigma fun n => range (m n) : Set ((_ : ℕ) × ℕ))
      fun p p' => share w m Z p ⟂ᵢ[P] share w m Z p' := fun p _ p' _ hne =>
    (hind.indepFun hne).comp (φ := fun b : Bool => w p.1 / m p.1 * if b then 1 else 0)
      (ψ := fun b : Bool => w p'.1 / m p'.1 * if b then 1 else 0) (measurable_of_finite _) (measurable_of_finite _)
  have h := IndepFun.variance_sum (X := share w m Z) (s := S.sigma fun n => range (m n))
    (fun p _ => memLp_share hZ p) hpair
  rw [stratified_eq_sum, h, sum_congr rfl fun p hp => variance_share hZ hf (mem_sigma.1 hp).1, sum_sigma]
  refine sum_congr rfl fun n hn => ?_
  have : (m n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (hm n hn)
  simp only [sum_const, card_range, nsmul_eq_mul]
  field_simp

end Stratified

/-- What stratified sampling leaves out: with the weights `Pois(n; Λ)`, the mean of the estimator is the
logical error rate minus the contribution of the strata that were not sampled. -/
theorem failureRate_eq_strata (Λ : ℝ≥0) (q : PMF α) (shot : List α → PMF Bool) (S : Finset ℕ) :
    failureRate Λ q shot = ∑ n ∈ S, poissonPMF Λ n * failAt q shot n +
      ∑' n : {n // n ∉ S}, poissonPMF Λ n * failAt q shot n := by
  rw [failureRate_eq_tsum]
  exact (ENNReal.sum_add_tsum_compl S fun n => poissonPMF Λ n * failAt q shot n).symm

/-! ### Importance sampling -/

/-- Reweighting draws: under `q'`, the likelihood ratio `∏ q c / q' c` turns the law of `n` draws into
that under `q`. -/
theorem draws_reweight (q q' : PMF α) (h : ∀ c, q' c = 0 → q c = 0) (n : ℕ) (l : List α) :
    draws q' n l * (l.map fun c => q c / q' c).prod = draws q n l := by
  have : ∀ c, q' c * (q c / q' c) = q c := fun c => by
    by_cases hc : q' c = 0
    · rw [hc, h c hc, zero_mul]
    · exact ENNReal.mul_div_cancel hc (q'.apply_ne_top c)
  rw [draws_apply, draws_apply, ite_mul, zero_mul, ← List.prod_map_mul]
  simp only [this]

/-- **T6, importance sampling is unbiased**, for any law `ν` of the number of events (for example
prescribed numbers) and any law `q'` of the events that can produce all that `q` can: the weight
`Pois(n; Λ) / ν n · ∏ q c / q' c` of the failing shots has the logical error rate as its mean. -/
theorem importance_general (Λ : ℝ≥0) (q q' : PMF α) (h : ∀ c, q' c = 0 → q c = 0) (ν : PMF ℕ)
    (hν : ∀ n, ν n ≠ 0) (shot : List α → PMF Bool) :
    ∑' l, (ν.bind (draws q')) l *
      (poissonPMF Λ l.length / ν l.length * (l.map fun c => q c / q' c).prod * shot l true) =
      failureRate Λ q shot := by
  rw [failureRate, PMF.bind_apply]
  refine tsum_congr fun l => ?_
  have h1 : ∀ (r : PMF ℕ) (p : PMF α), (r.bind (draws p)) l = r l.length * draws p l.length l := fun r p => by
    rw [PMF.bind_apply, tsum_eq_single l.length fun n hn => by rw [draws_apply, if_neg hn.symm, mul_zero]]
  rw [h1, h1, ← draws_reweight q q' h]
  calc _ = ν l.length * (poissonPMF Λ l.length / ν l.length) * (draws q' l.length l *
        (l.map fun c => q c / q' c).prod) * shot l true := by ring
    _ = _ := by rw [ENNReal.mul_div_cancel (hν _) (ν.apply_ne_top _)]

/-- The likelihood ratio of `EventSampler` with draw rates `rate'`: `exp (Λ' - Λ) · ∏ rate c / rate' c`,
over the events of the shot. The product is `exp (log_ratio)` in the notation of `sampler.hpp`. -/
noncomputable def likelihoodRatio [Fintype α] (rate rate' : α → ℝ≥0) (l : List α) : ℝ≥0∞ :=
  ENNReal.ofReal (Real.exp ((∑ c, rate' c : ℝ≥0) - (∑ c, rate c : ℝ≥0))) *
    (l.map fun c => (rate c : ℝ≥0∞) / rate' c).prod

/-- The likelihood ratio turns the stream with the rates `rate'` into the one with the rates `rate`. -/
theorem events_reweight [Fintype α] (rate rate' : α → ℝ≥0) (h : ∀ c, rate' c = 0 → rate c = 0) (l : List α) :
    events rate' l * likelihoodRatio rate rate' l = events rate l := by
  have h1 : ∀ c, (rate' c : ℝ≥0∞) * (rate c / rate' c) = rate c := fun c => by
    by_cases hc : rate' c = 0
    · simp [hc, h c hc]
    · exact ENNReal.mul_div_cancel (by simpa using hc) ENNReal.coe_ne_top
  have h2 : (l.map fun c => (rate c : ℝ≥0∞)).prod =
      (l.map fun c => (rate' c : ℝ≥0∞)).prod * (l.map fun c => (rate c : ℝ≥0∞) / rate' c).prod := by
    rw [← List.prod_map_mul]; simp only [h1]
  have h3 : ENNReal.ofReal (Real.exp (-(∑ c, rate c : ℝ≥0))) =
      ENNReal.ofReal (Real.exp (-(∑ c, rate' c : ℝ≥0))) *
        ENNReal.ofReal (Real.exp ((∑ c, rate' c : ℝ≥0) - (∑ c, rate c : ℝ≥0))) := by
    rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
    congr 2; ring
  rw [events_apply, events_apply, likelihoodRatio, listWeight, listWeight, h2, h3]
  ring

/-- **T6, importance sampling with tilted rates is unbiased.** Draw the events with the rates `rate'`
instead of `rate`, and count a failing shot with its likelihood ratio: the mean is the logical error rate
for the rates `rate`. -/
theorem importance_mean [Fintype α] (rate rate' : α → ℝ≥0) (h : ∀ c, rate' c = 0 → rate c = 0)
    (shot : List α → PMF Bool) :
    ∑' l, events rate' l * (likelihoodRatio rate rate' l * shot l true) = ((events rate).bind shot) true := by
  rw [PMF.bind_apply]
  exact tsum_congr fun l => by rw [← mul_assoc, events_reweight rate rate' h]

/-- The same for the average over `M` shots of a simulation: shot `j` has the events `E j` and fails iff
`Z j`. No independence is needed for the mean. -/
theorem importance_estimator [Fintype α] [MeasurableSpace α] [MeasurableSingletonClass α]
    (rate rate' : α → ℝ≥0) (h : ∀ c, rate' c = 0 → rate c = 0)
    (shot : List α → PMF Bool) {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (M : ℕ) (hM : M ≠ 0)
    (E : ℕ → Ω → List α) (Z : ℕ → Ω → Bool)
    (hE : ∀ j l, MeasurableSet {ω | E j ω = l ∧ Z j ω})
    (hlaw : ∀ j l, P {ω | E j ω = l ∧ Z j ω} = events rate' l * shot l true) :
    ∫⁻ ω, (∑ j ∈ range M, if Z j ω then likelihoodRatio rate rate' (E j ω) else 0) / M ∂P =
      ((events rate).bind shot) true := by
  classical
  have h1 : ∀ j ω, (if Z j ω then likelihoodRatio rate rate' (E j ω) else 0) =
      ∑' l, Set.indicator {ω | E j ω = l ∧ Z j ω} (fun _ => likelihoodRatio rate rate' l) ω := fun j ω => by
    rw [tsum_eq_single (E j ω) fun l hl => by simp [hl.symm]]
    simp [Set.indicator_apply]
  have hmeas : ∀ j, Measurable fun ω => if Z j ω then likelihoodRatio rate rate' (E j ω) else 0 := fun j => by
    simp only [h1]
    exact Measurable.ennreal_tsum fun l => measurable_const.indicator (hE j l)
  have h2 : ∀ j, ∫⁻ ω, (if Z j ω then likelihoodRatio rate rate' (E j ω) else 0) ∂P =
      ((events rate).bind shot) true := fun j => by
    simp only [h1]
    rw [lintegral_tsum fun l => (measurable_const.indicator (hE j l)).aemeasurable,
      ← importance_mean rate rate' h shot]
    refine tsum_congr fun l => ?_
    rw [lintegral_indicator_const (hE j l), hlaw]
    ring
  simp only [div_eq_mul_inv]
  rw [lintegral_mul_const _ (Finset.measurable_sum _ fun j _ => hmeas j),
    lintegral_finset_sum _ fun j _ => hmeas j]
  simp only [h2, sum_const, card_range, nsmul_eq_mul]
  rw [mul_right_comm, ENNReal.mul_inv_cancel (by simpa using hM) (by simp), one_mul]

/-- **T6, importance sampling from several laws at once is unbiased.** Shot `j` is drawn from a law `q j` of its own.
What it draws is `E j`, and `shot s` is the law of "fails" for a shot that drew `s`. A failing shot counts with the
weight `p s / ∑ i, q i s`, with the laws of all shots in the sum. The mean of the sum of these weights is the
probability of failure under the law `p`, if all that is possible under `p` is possible for one of the shots.
No independence is needed. -/
theorem importance_mixture {β Ω : Type*} [Countable β] [MeasurableSpace Ω] (P : Measure Ω) (p : PMF β) {M : ℕ}
    (q : Fin M → PMF β) (h : ∀ s, (∀ j, q j s = 0) → p s = 0) (shot : β → PMF Bool)
    (E : Fin M → Ω → β) (Z : Fin M → Ω → Bool) (hE : ∀ j s, MeasurableSet {ω | E j ω = s ∧ Z j ω})
    (hlaw : ∀ j s, P {ω | E j ω = s ∧ Z j ω} = q j s * shot s true) :
    ∫⁻ ω, ∑ j, (if Z j ω then p (E j ω) / ∑ i, q i (E j ω) else 0) ∂P = (p.bind shot) true := by
  classical
  have split : ∀ j ω, (if Z j ω then p (E j ω) / ∑ i, q i (E j ω) else 0) =
      ∑' s, Set.indicator {ω | E j ω = s ∧ Z j ω} (fun _ => p s / ∑ i, q i s) ω := fun j ω => by
    rw [tsum_eq_single (E j ω) fun s hs => by simp [hs.symm]]
    simp [Set.indicator_apply]
  have weight : ∀ s, p s / (∑ i, q i s) * ∑ i, q i s = p s := fun s => by
    by_cases hs : ∑ i, q i s = 0
    · rw [hs, mul_zero, h s fun j => (Finset.sum_eq_zero_iff.1 hs) j (mem_univ j)]
    · exact ENNReal.div_mul_cancel hs (ENNReal.sum_ne_top.2 fun i _ => (q i).apply_ne_top s)
  simp only [split]
  rw [lintegral_finset_sum _ fun j _ => Measurable.ennreal_tsum fun s => measurable_const.indicator (hE j s),
    PMF.bind_apply]
  simp only [lintegral_tsum fun s => (measurable_const.indicator (hE _ s)).aemeasurable,
    lintegral_indicator_const (hE _ _), hlaw]
  rw [← Summable.tsum_finsetSum fun _ _ => ENNReal.summable]
  refine tsum_congr fun s => ?_
  rw [← mul_sum, ← sum_mul, ← mul_assoc, weight]

/-- The same for fault events, as in `rare/importance.py`: shot `j` has events with the rates `rate' j`. One of these
laws must have a rate for every fault that can happen. -/
theorem importance_laws {Ω : Type*} [Fintype α] [MeasurableSpace Ω] (P : Measure Ω) (rate : α → ℝ≥0) {M : ℕ}
    (rate' : Fin M → α → ℝ≥0) (i : Fin M) (h : ∀ c, rate' i c = 0 → rate c = 0) (shot : List α → PMF Bool)
    (E : Fin M → Ω → List α) (Z : Fin M → Ω → Bool) (hE : ∀ j l, MeasurableSet {ω | E j ω = l ∧ Z j ω})
    (hlaw : ∀ j l, P {ω | E j ω = l ∧ Z j ω} = events (rate' j) l * shot l true) :
    ∫⁻ ω, ∑ j, (if Z j ω then events rate (E j ω) / ∑ i, events (rate' i) (E j ω) else 0) ∂P =
      ((events rate).bind shot) true :=
  importance_mixture P _ (fun j => events (rate' j))
    (fun l hl => by rw [← events_reweight rate (rate' i) h, hl i, zero_mul]) shot E Z hE hlaw

/-! ### Rounded tables -/

/-- Drawing the `n` events of a shot from a table with law `p` instead of the exact law `q` changes `f_n`
by at most `n · tv p q`. -/
theorem failAt_le_of_tv (p q : PMF α) (shot : List α → PMF Bool) (n : ℕ) :
    failAt p shot n ≤ failAt q shot n + n * tv p q := by
  have h := prob_le_add_tv ((draws p n).bind shot) ((draws q n).bind shot) {true}
  rw [PMF.toOuterMeasure_apply_singleton, PMF.toOuterMeasure_apply_singleton] at h
  exact h.trans (add_le_add le_rfl ((tv_bind_left_le ..).trans (tv_draws_le ..)))

/-- For rare failures the relative error matters. If the table never exaggerates a probability by more
than the factor `r`, then `f_n` grows at most by the factor `r ^ n`. -/
theorem failAt_le_of_ratio (p q : PMF α) (r : ℝ≥0∞) (h : ∀ c, p c ≤ r * q c) (shot : List α → PMF Bool)
    (n : ℕ) : failAt p shot n ≤ r ^ n * failAt q shot n := by
  have hl : ∀ l : List α, (l.map p).prod ≤ r ^ l.length * (l.map q).prod := fun l => by
    induction l with
    | nil => simp
    | cons c l ih =>
      simp only [List.map_cons, List.prod_cons, List.length_cons]
      calc p c * (l.map p).prod ≤ r * q c * (r ^ l.length * (l.map q).prod) := mul_le_mul' (h c) ih
        _ = _ := by ring
  rw [failAt_eq_tsum, failAt_eq_tsum, ← ENNReal.tsum_mul_left]
  refine ENNReal.tsum_le_tsum fun l => ?_
  rw [draws_apply, draws_apply]
  split_ifs with hn
  · rw [← hn, ← mul_assoc]; gcongr; exact hl l
  · simp

/-- The same from below: if the table has at least `r` times every probability, `f_n` shrinks at most by
the factor `r ^ n`. -/
theorem le_failAt_of_ratio (p q : PMF α) (r : ℝ≥0∞) (h : ∀ c, r * q c ≤ p c) (shot : List α → PMF Bool)
    (n : ℕ) : r ^ n * failAt q shot n ≤ failAt p shot n := by
  have hl : ∀ l : List α, r ^ l.length * (l.map q).prod ≤ (l.map p).prod := fun l => by
    induction l with
    | nil => simp
    | cons c l ih =>
      simp only [List.map_cons, List.prod_cons, List.length_cons]
      calc r ^ (l.length + 1) * (q c * (l.map q).prod) = r * q c * (r ^ l.length * (l.map q).prod) := by ring
        _ ≤ _ := mul_le_mul' (h c) ih
  rw [failAt_eq_tsum, failAt_eq_tsum, ← ENNReal.tsum_mul_left]
  refine ENNReal.tsum_le_tsum fun l => ?_
  rw [draws_apply, draws_apply]
  split_ifs with hn
  · rw [← hn, ← mul_assoc]; gcongr; exact hl l
  · simp

/-! ### T7: the ladder -/

section Reversed

variable {β γ δ ζ : Type*} {P : PMF β} {K : β → PMF γ} {Q : PMF γ} {D : γ → PMF β}

/-- The moves `K` and `D` are the reverse of each other: a random `s` with law `P` and then the move `K`, or a random `t` with
law `Q` and then the move `D`, give the pair `(s, t)` the same probability. -/
def Reversed (P : PMF β) (K : β → PMF γ) (Q : PMF γ) (D : γ → PMF β) : Prop := ∀ s t, P s * K s t = Q t * D t s

theorem Reversed.refl (P : PMF β) : Reversed P PMF.pure P PMF.pure := by
  classical
  intro s t
  by_cases h : s = t
  · rw [h]
  · rw [PMF.pure_apply, PMF.pure_apply, if_neg (Ne.symm h), if_neg h, mul_zero, mul_zero]

/-- Two moves up, or two moves down. -/
theorem Reversed.comp (h : Reversed P K Q D) {R : PMF δ} {K' : γ → PMF δ} {D' : δ → PMF γ} (h' : Reversed Q K' R D') :
    Reversed P (fun s => (K s).bind K') R (fun r => (D' r).bind D) := by
  intro s r
  simp only [PMF.bind_apply, ← ENNReal.tsum_mul_left]
  refine tsum_congr fun t => ?_
  calc P s * (K s t * K' t r) = P s * K s t * K' t r := by ring
    _ = Q t * K' t r * D t s := by rw [h]; ring
    _ = _ := by rw [h']; ring

theorem pair_apply [DecidableEq β] [DecidableEq ζ] (P : PMF β) (seed : PMF ζ) (s : β) (z : ζ) :
    (P.bind fun s => seed.map fun z => (s, z)) (s, z) = P s * seed z := by
  rw [PMF.bind_apply, tsum_eq_single s fun s' hs => by simp [PMF.map_apply, hs.symm]]
  congr 1
  rw [PMF.map_apply, tsum_eq_single z fun z' hz => by simp [hz.symm]]
  simp

theorem map_pair_apply [DecidableEq β] [DecidableEq ζ] (P : PMF β) (s : β) (z z' : ζ) :
    (P.map fun s => (s, z)) (s, z') = if z = z' then P s else 0 := by
  rw [PMF.map_apply]
  split_ifs with hz
  · rw [tsum_eq_single s fun s' hs => by simp [hs.symm]]; simp [hz]
  · exact ENNReal.tsum_eq_zero.2 fun s' => if_neg fun h' => hz (Prod.mk.inj h').2.symm

/-- Coins and leaked readouts can be drawn with a random seed. If the moves keep the seed, nothing changes. -/
theorem Reversed.seed (h : Reversed P K Q D) (seed : PMF ζ) :
    Reversed (P.bind fun s => seed.map fun z => (s, z)) (fun x => (K x.1).map fun t => (t, x.2))
      (Q.bind fun t => seed.map fun z => (t, z)) (fun y => (D y.1).map fun s => (s, y.2)) := by
  classical
  rintro ⟨s, z⟩ ⟨t, z'⟩
  rw [pair_apply, pair_apply, map_pair_apply, map_pair_apply]
  by_cases hz : z = z'
  · rw [if_pos hz, if_pos hz.symm, mul_right_comm, h, mul_right_comm, hz]
  · rw [if_neg hz, if_neg (Ne.symm hz), mul_zero, mul_zero]

variable {F : Set β} {G : Set γ}

theorem toOuterMeasure_ne_zero (h : ∃ s ∈ F, s ∈ P.support) : P.toOuterMeasure F ≠ 0 := by
  obtain ⟨s, hF, hs⟩ := h
  rw [Ne, PMF.toOuterMeasure_apply_eq_zero_iff]
  exact Set.not_disjoint_iff.2 ⟨s, hs, hF⟩

theorem toOuterMeasure_ne_top (P : PMF β) (F : Set β) : P.toOuterMeasure F ≠ ⊤ := by
  rw [PMF.toOuterMeasure_apply]; exact P.tsum_coe_indicator_ne_top F

/-- The law of the lower end `s`, if the upper end is a random member of `G`. -/
theorem Reversed.filter_bind_apply (h : Reversed P K Q D) (hG : ∃ t ∈ G, t ∈ Q.support) (s : β) :
    (Q.filter G hG).bind D s = (Q.toOuterMeasure G)⁻¹ * (P s * (K s).toOuterMeasure G) := by
  classical
  rw [PMF.bind_apply, PMF.toOuterMeasure_apply (K s), ← ENNReal.tsum_mul_left, ← ENNReal.tsum_mul_left]
  refine tsum_congr fun t => ?_
  rw [PMF.filter_apply, ← PMF.toOuterMeasure_apply]
  by_cases ht : t ∈ G
  · rw [Set.indicator_of_mem ht, Set.indicator_of_mem ht, h]; ring
  · simp [ht]

/-- **T7, the ladder identity**, for any moves that are the reverse of each other. Let `F` and `G` be the failing sequences
of two lengths. The move `K` from a random member of `F` leads to a member of `G` with probability `a`, the move `D` from a
random member of `G` to a member of `F` with probability `b`. Then `P(F) · a = P(G) · b`. ("Random member" is
`PMF.filter`: a random sequence, given that it fails.) -/
theorem Reversed.ladder (h : Reversed P K Q D) (hF : ∃ s ∈ F, s ∈ P.support) (hG : ∃ t ∈ G, t ∈ Q.support) :
    P.toOuterMeasure F * ((P.filter F hF).bind K).toOuterMeasure G =
      Q.toOuterMeasure G * ((Q.filter G hG).bind D).toOuterMeasure F := by
  have h1 : P.toOuterMeasure F * ((P.filter F hF).bind K).toOuterMeasure G =
      ∑' s, F.indicator P s * (K s).toOuterMeasure G := by
    rw [PMF.toOuterMeasure_bind_apply, ← ENNReal.tsum_mul_left]
    refine tsum_congr fun s => ?_
    rw [PMF.filter_apply, ← PMF.toOuterMeasure_apply, ← mul_assoc, mul_left_comm,
      ENNReal.mul_inv_cancel (toOuterMeasure_ne_zero hF) (toOuterMeasure_ne_top _ _), mul_one]
  rw [h1, PMF.toOuterMeasure_apply ((Q.filter G hG).bind D), ← ENNReal.tsum_mul_left]
  refine tsum_congr fun s => ?_
  by_cases hs : s ∈ F
  · rw [Set.indicator_of_mem hs, Set.indicator_of_mem hs, h.filter_bind_apply, ← mul_assoc,
      ENNReal.mul_inv_cancel (toOuterMeasure_ne_zero hG) (toOuterMeasure_ne_top _ _), one_mul]
  · simp [hs]

/-- **T7, the weights of `rare/ladder.py`.** Let `a s` be the probability that the move `K` from `s` leads to a member of `G`,
and let it be positive for every `s` in `F`. Take a random member of `G`, make the move `D`, and give the result `s` the
weight `1 / a s` if it is in `F`, and 0 otherwise. Then the mean weight is `P(F) / P(G)` (take `g = 1`), and with these
weights, `s` is a random member of `F`: the mean of the weight times any function `g ≥ 0` of `s` is `P(F) / P(G)` times the
mean of `g` for a random member of `F`.

(The program does not know `a s`. It tries the move `K` from `s` until it leads to a member of `G`; the number of trials
has the mean `Σ_k (1 - a s)^k = 1 / a s` and is independent of everything else, so it can be used in place of `1 / a s`.) -/
theorem Reversed.weights (h : Reversed P K Q D) (hF : ∃ s ∈ F, s ∈ P.support) (hG : ∃ t ∈ G, t ∈ Q.support)
    [DecidablePred (· ∈ F)] (ha : ∀ s ∈ F, s ∈ P.support → (K s).toOuterMeasure G ≠ 0) (g : β → ℝ≥0∞) :
    ∑' s, (Q.filter G hG).bind D s * ((if s ∈ F then ((K s).toOuterMeasure G)⁻¹ else 0) * g s) =
      P.toOuterMeasure F / Q.toOuterMeasure G * ∑' s, P.filter F hF s * g s := by
  rw [← ENNReal.tsum_mul_left]
  refine tsum_congr fun s => ?_
  rw [h.filter_bind_apply, PMF.filter_apply, ← PMF.toOuterMeasure_apply]
  by_cases hs : s ∈ F
  · rw [if_pos hs, Set.indicator_of_mem hs]
    by_cases h0 : P s = 0
    · simp [h0]
    · calc (Q.toOuterMeasure G)⁻¹ * (P s * (K s).toOuterMeasure G) * (((K s).toOuterMeasure G)⁻¹ * g s)
          = (Q.toOuterMeasure G)⁻¹ * P s * g s * ((K s).toOuterMeasure G * ((K s).toOuterMeasure G)⁻¹) := by ring
        _ = (Q.toOuterMeasure G)⁻¹ * P s * g s * (P.toOuterMeasure F * (P.toOuterMeasure F)⁻¹) := by
          rw [ENNReal.mul_inv_cancel (ha s hs ((P.mem_support_iff s).2 h0)) (toOuterMeasure_ne_top _ _),
            ENNReal.mul_inv_cancel (toOuterMeasure_ne_zero hF) (toOuterMeasure_ne_top _ _)]
        _ = _ := by rw [ENNReal.div_eq_inv_mul]; ring
  · simp [hs]

end Reversed

/-- `n` independent events, as a sequence. -/
noncomputable abbrev sequence (q : PMF α) (n : ℕ) : PMF (Fin n → α) := indep fun _ => q

/-- How a list is rearranged when an event is inserted at place `i`: first the event is appended, then entry `j` of the new list
is entry `place n i j` of the old one. In `ladder.py`, the event takes place `i`, and the entry that was there moves to the
end. (Any other permutations would do as well.) -/
def place (n : ℕ) (i : Fin (n + 1)) : Equiv.Perm (Fin (n + 1)) := Equiv.swap i (Fin.last n)

variable (move : ∀ n, Fin (n + 1) → Equiv.Perm (Fin (n + 1)))

/-- Insert a fresh event at a uniformly random one of the `n + 1` places: `_insert` in `ladder.py`, if `move` is `place`. -/
noncomputable def insertRandom (q : PMF α) {n : ℕ} (s : Fin n → α) : PMF (Fin (n + 1) → α) :=
  (PMF.uniformOfFintype (Fin (n + 1))).bind fun i => q.map fun e => (Fin.snoc s e : Fin (n + 1) → α) ∘ move n i

/-- Delete a uniformly random one of the `n + 1` entries, by the reverse of the same move: `_delete` in `ladder.py`. There the
last entry takes the place of the deleted one. -/
noncomputable def deleteRandom {n : ℕ} (t : Fin (n + 1) → α) : PMF (Fin n → α) :=
  (PMF.uniformOfFintype (Fin (n + 1))).map fun i => Fin.init (t ∘ (move n i).symm)

/-- `k` insertions, one after the other -/
noncomputable def insertMany (q : PMF α) {n : ℕ} : (k : ℕ) → (Fin n → α) → PMF (Fin (n + k) → α)
  | 0, s => PMF.pure s
  | k + 1, s => (insertMany q k s).bind (insertRandom move q)

/-- `k` deletions, one after the other -/
noncomputable def deleteMany {n : ℕ} : (k : ℕ) → (Fin (n + k) → α) → PMF (Fin n → α)
  | 0, t => PMF.pure t
  | k + 1, t => (deleteRandom move t).bind (deleteMany k)

/-- **Balance.** Take `n` random events and insert one more at a random place, or take `n + 1` random events and delete a
random one: the pair (short sequence, long sequence) has the same law. -/
theorem reversed_one (q : PMF α) (n : ℕ) :
    Reversed (sequence q n) (insertRandom move q) (sequence q (n + 1)) (deleteRandom move) := by
  classical
  intro s t
  rw [insertRandom, deleteRandom, PMF.bind_apply, PMF.map_apply, ← ENNReal.tsum_mul_left, ← ENNReal.tsum_mul_left]
  refine tsum_congr fun i => ?_
  -- the sequence before the rearrangement
  set u := t ∘ (move n i).symm with hu
  have hsnoc : ∀ e, t = (Fin.snoc s e : Fin (n + 1) → α) ∘ move n i ↔ s = Fin.init u ∧ e = u (Fin.last n) := fun e => by
    rw [show t = (Fin.snoc s e : Fin (n + 1) → α) ∘ move n i ↔ u = Fin.snoc s e from
      ⟨fun h => by rw [hu, h]; funext j; simp, fun h => by rw [← h, hu]; funext j; simp⟩]
    constructor
    · rintro h; rw [h, Fin.init_snoc, Fin.snoc_last]; exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩; exact (Fin.snoc_init_self u).symm
  have h1 : (q.map fun e => (Fin.snoc s e : Fin (n + 1) → α) ∘ move n i) t = if s = Fin.init u then q (u (Fin.last n)) else 0 := by
    simp only [PMF.map_apply, hsnoc]
    split_ifs with hs
    · rw [tsum_eq_single (u (Fin.last n)) fun e he => if_neg fun h => he h.2, if_pos ⟨hs, rfl⟩]
    · exact ENNReal.tsum_eq_zero.2 fun e => if_neg fun h => hs h.1
  have h2 : sequence q (n + 1) t = sequence q n (Fin.init u) * q (u (Fin.last n)) := by
    rw [indep_apply, indep_apply, ← Equiv.prod_comp (move n i).symm, Fin.prod_univ_castSucc]; rfl
  rw [h1, h2]
  split_ifs with hs
  · rw [← hs]; ring
  · rw [mul_zero, mul_zero, mul_zero]

theorem reversed_many (q : PMF α) (n k : ℕ) :
    Reversed (sequence q n) (insertMany move q k) (sequence q (n + k)) (deleteMany move k) := by
  induction k with
  | zero => exact .refl _
  | succ k ih => exact ih.comp (reversed_one move q (n + k))

/-- **T7, the ladder identity.** Let `F n` be the set of failing sequences of `n` events and `f n = P(F n)`. Draw a random
failing sequence of length `n`, insert a fresh event at a random place: it still fails with probability `a`. Draw a random
failing sequence of length `n + 1`, delete a random entry: it still fails with probability `b`. Then
`f n · a = f (n+1) · b`, so `b / a` estimates the ratio `f n / f (n+1)`. -/
theorem ladder (q : PMF α) (n : ℕ) (F : ∀ n, Set (Fin n → α))
    (h0 : ∃ s ∈ F n, s ∈ (sequence q n).support) (h1 : ∃ t ∈ F (n + 1), t ∈ (sequence q (n + 1)).support) :
    (sequence q n).toOuterMeasure (F n) *
        (((sequence q n).filter (F n) h0).bind (insertRandom move q)).toOuterMeasure (F (n + 1)) =
      (sequence q (n + 1)).toOuterMeasure (F (n + 1)) *
        (((sequence q (n + 1)).filter (F (n + 1)) h1).bind (deleteRandom move)).toOuterMeasure (F n) :=
  (reversed_one move q n).ladder h0 h1

/-- **T7, one step of a sweep in `rare/ladder.py`** from length `n + k` to length `n`: `Reversed.weights` for `k` deletions and
`k` insertions. Let `a s` be the probability that `s` still fails after `k` random insertions, positive for all failing `s`.
Take a random failing sequence of length `n + k`, delete `k` random entries, and give the result `s` the weight `1 / a s` if
it still fails, else 0. The mean weight is `f n / f (n+k)`, … -/
theorem ladder_weight_mean (q : PMF α) (n k : ℕ) (F : ∀ n, Set (Fin n → α)) [DecidablePred (· ∈ F n)]
    (h0 : ∃ s ∈ F n, s ∈ (sequence q n).support) (h1 : ∃ t ∈ F (n + k), t ∈ (sequence q (n + k)).support)
    (ha : ∀ s ∈ F n, s ∈ (sequence q n).support → (insertMany move q k s).toOuterMeasure (F (n + k)) ≠ 0) :
    ∑' s, ((sequence q (n + k)).filter (F (n + k)) h1).bind (deleteMany move k) s *
        (if s ∈ F n then ((insertMany move q k s).toOuterMeasure (F (n + k)))⁻¹ else 0) =
      (sequence q n).toOuterMeasure (F n) / (sequence q (n + k)).toOuterMeasure (F (n + k)) := by
  have h := (reversed_many move q n k).weights h0 h1 ha fun _ => 1
  simpa only [mul_one, PMF.tsum_coe] using h

/-- … and with these weights, `s` is a random failing sequence of length `n`: for every function `g ≥ 0`, the mean of the weight
times `g s` is `f n / f (n+k)` times the mean of `g` for a random failing sequence of length `n`. -/
theorem ladder_weights (q : PMF α) (n k : ℕ) (F : ∀ n, Set (Fin n → α)) [DecidablePred (· ∈ F n)]
    (h0 : ∃ s ∈ F n, s ∈ (sequence q n).support) (h1 : ∃ t ∈ F (n + k), t ∈ (sequence q (n + k)).support)
    (ha : ∀ s ∈ F n, s ∈ (sequence q n).support → (insertMany move q k s).toOuterMeasure (F (n + k)) ≠ 0)
    (g : (Fin n → α) → ℝ≥0∞) :
    ∑' s, ((sequence q (n + k)).filter (F (n + k)) h1).bind (deleteMany move k) s *
        ((if s ∈ F n then ((insertMany move q k s).toOuterMeasure (F (n + k)))⁻¹ else 0) * g s) =
      (sequence q n).toOuterMeasure (F n) / (sequence q (n + k)).toOuterMeasure (F (n + k)) *
        ∑' s, (sequence q n).filter (F n) h0 s * g s :=
  (reversed_many move q n k).weights h0 h1 ha g

/-- The events of a sequence, as a list, have the law `draws`: so `f n` above is `failAt` for a failure criterion that depends
on the events only. -/
theorem sequence_toList (q : PMF α) (n : ℕ) : (sequence q n).map List.ofFn = draws q n := by
  induction n with
  | zero =>
    rw [draws, ← PMF.bind_const (sequence q 0) (PMF.pure [])]
    simp [PMF.map, Function.comp_def]
  | succ n ih =>
    rw [sequence, indep_succ, draws, ← ih, PMF.map_bind]
    simp only [PMF.map_comp, Function.comp_def, push_zero, push_succ, List.ofFn_succ]

end ScalerProb
