import ScalerProb.Poisson
import ScalerProb.Xor
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Noise channels as independent faults

`noise p flips` is the noise model that the samplers implement: independent faults, each flipping a set
of output bits. The law of a bit vector is determined by its characters (`char_injective`), and those of
a noise model are products (`char_noise`). Hence

* `channel_rates`: the rate formula that turns the distribution of a noise channel into fault rates;
* `depolarize1`, `depolarize2`: the rates of Stim's `DEPOLARIZE1` and `DEPOLARIZE2`;
* `noise_merge`: faults with the same symptoms can be merged by adding their rates;
* `coins_span`: of a set of coins, only the span matters, so a basis of it suffices.
-/

namespace ScalerProb

open Finset ProbabilityTheory
open scoped ENNReal NNReal

variable {ι ι' κ β : Type*}

/-! ### Faults and flips -/

/-- The probability that a Poisson variable with this mean is odd. -/
noncomputable def flipProb (rate : ℝ≥0) : ℝ≥0 :=
  ⟨(1 - Real.exp (-2 * rate)) / 2, by
    have := Real.exp_le_one_iff.2 (show -2 * (rate : ℝ) ≤ 0 by linarith [rate.coe_nonneg])
    linarith⟩

theorem flipProb_le_one (rate : ℝ≥0) : flipProb rate ≤ 1 := by
  rw [← NNReal.coe_le_coe]
  have := Real.exp_pos (-2 * rate)
  simp only [flipProb, NNReal.coe_mk, NNReal.coe_one]
  linarith

/-- The law of a fault that fires with probability `(1 - exp (-2 rate)) / 2`. -/
noncomputable def flipLaw (rate : ℝ≥0) : PMF Bool := PMF.bernoulli (flipProb rate) (flipProb_le_one rate)

/-- A fault of probability `p < 1/2` is a flip with the rate `-ln (1 - 2p) / 2`. -/
theorem flipProb_of_rate {p : ℝ} (hp : p < 1 / 2) {rate : ℝ≥0} (h : (rate : ℝ) = -Real.log (1 - 2 * p) / 2) :
    (flipProb rate : ℝ) = p := by
  simp only [flipProb, NNReal.coe_mk, h]
  rw [show -2 * (-Real.log (1 - 2 * p) / 2) = Real.log (1 - 2 * p) by ring, Real.exp_log (by linarith)]
  ring

/-- **The noise model.** Fault `c` fires with law `p c`, independently of all others; output bit `b` is
the XOR of all fired faults that flip it. -/
noncomputable def noise [Fintype ι] (p : ι → PMF Bool) (flips : ι → β → Bool) : PMF (β → Bool) :=
  (indep p).map fun x b => xorAll fun c => x c && flips c b

/-! ### Characters -/

/-- The mean of `(-1)^(a · x)`, where `x` has law `P`. -/
noncomputable def char [Fintype κ] [DecidableEq κ] (P : PMF (κ → Bool)) (a : κ → Bool) : ℝ :=
  ∑ x, (P x).toReal * chi a x

/-- The characters determine the law. -/
theorem char_injective [Fintype κ] [DecidableEq κ] {P Q : PMF (κ → Bool)} (h : ∀ a, char P a = char Q a) :
    P = Q := by
  ext x
  rw [← ENNReal.toReal_eq_toReal_iff' (P.apply_ne_top x) (Q.apply_ne_top x)]
  have hP := fourier_inversion (fun x => (P x).toReal) x
  have hQ := fourier_inversion (fun x => (Q x).toReal) x
  have : ∀ a, ∑ x, (P x).toReal * chi a x = ∑ x, (Q x).toReal * chi a x := h
  simp only [this] at hP
  exact mul_left_cancel₀ (by positivity) (hP.symm.trans hQ)

theorem sum_toReal [Fintype κ] (P : PMF κ) : ∑ x, (P x).toReal = 1 := by
  have h := P.tsum_coe
  rw [tsum_fintype] at h
  rw [← ENNReal.toReal_sum fun x _ => P.apply_ne_top x, h, ENNReal.toReal_one]

@[simp] theorem char_zero [Fintype κ] [DecidableEq κ] (P : PMF (κ → Bool)) : char P (fun _ => false) = 1 := by
  simp [char, sum_toReal]

/-- The mean of a function of `f x`. -/
theorem sum_map [Fintype ι] [Fintype κ] (P : PMF ι) (f : ι → κ) (F : κ → ℝ) :
    ∑ y, ((P.map f) y).toReal * F y = ∑ x, (P x).toReal * F (f x) := by
  classical
  have h : ∀ y, ((P.map f) y).toReal = ∑ x, if y = f x then (P x).toReal else 0 := fun y => by
    rw [PMF.map_apply, tsum_fintype, ENNReal.toReal_sum fun x _ => by split_ifs <;> simp [P.apply_ne_top]]
    exact sum_congr rfl fun x _ => by split_ifs <;> simp
  simp only [h, sum_mul, ite_mul, zero_mul]
  rw [sum_comm]
  simp

theorem toReal_flipLaw (rate : ℝ≥0) (b : Bool) :
    (flipLaw rate b).toReal = (1 + sgn b * Real.exp (-2 * rate)) / 2 := by
  have h : (flipProb rate : ℝ) = (1 - Real.exp (-2 * rate)) / 2 := rfl
  cases b
  · rw [flipLaw, PMF.bernoulli_apply, cond_false, ENNReal.coe_toReal, NNReal.coe_sub (flipProb_le_one rate), h,
      sgn_false, NNReal.coe_one]
    ring
  · rw [flipLaw, PMF.bernoulli_apply, cond_true, ENNReal.coe_toReal, h, sgn_true]
    ring

/-- The characters of a noise model are products over its faults. -/
theorem char_noise_eq_prod [Fintype ι] [Fintype β] [DecidableEq β] (p : ι → PMF Bool) (flips : ι → β → Bool)
    (a : β → Bool) :
    char (noise p flips) a = ∏ c, ((p c false).toReal + (p c true).toReal * chi a (flips c)) := by
  classical
  have h : ∀ x : ι → Bool, (indep p x).toReal * (∏ c, if x c then chi a (flips c) else 1) =
      ∏ c, (fun c b => (p c b).toReal * if b then chi a (flips c) else 1) c (x c) := fun x => by
    rw [indep_apply, ENNReal.toReal_prod, ← prod_mul_distrib]
  rw [char, noise, sum_map]
  simp only [chi_xorAll, h]
  rw [sum_prod_bool fun c b => (p c b).toReal * if b then chi a (flips c) else 1]
  simp

/-- With rates, only faults with `a · flips c = 1` contribute. -/
theorem char_noise [Fintype ι] [Fintype β] [DecidableEq β] (rate : ι → ℝ≥0) (flips : ι → β → Bool)
    (a : β → Bool) :
    char (noise (fun c => flipLaw (rate c)) flips) a = Real.exp (∑ c, rate c * (chi a (flips c) - 1)) := by
  rw [char_noise_eq_prod, Real.exp_sum]
  refine prod_congr rfl fun c _ => ?_
  simp only [toReal_flipLaw]
  rcases chi_or a (flips c) with h | h
  · rw [h]; simp; ring
  · rw [h, show (rate c : ℝ) * (-1 - 1) = -2 * rate c by ring]; simp; ring

theorem sum_by_symptoms [Fintype ι] [Fintype β] [DecidableEq β] (rate : ι → ℝ≥0) (flips : ι → β → Bool)
    (F : (β → Bool) → ℝ) :
    ∑ c, (rate c : ℝ) * F (flips c) = ∑ s, ((∑ c with flips c = s, rate c : ℝ≥0) : ℝ) * F s := by
  rw [← sum_fiberwise univ flips]
  refine sum_congr rfl fun s _ => ?_
  rw [NNReal.coe_sum, sum_mul]
  exact sum_congr rfl fun c hc => by rw [(mem_filter.1 hc).2]

/-- **Merging.** Only the total rate of each non-empty set of symptoms matters. So faults with equal
symptoms can be merged by adding their rates, and faults without symptoms can be dropped. -/
theorem noise_merge [Fintype ι] [Fintype ι'] [Fintype β] [DecidableEq β] (rate : ι → ℝ≥0) (flips : ι → β → Bool)
    (rate' : ι' → ℝ≥0) (flips' : ι' → β → Bool)
    (h : ∀ s : β → Bool, s ≠ (fun _ => false) →
      ∑ c with flips c = s, rate c = ∑ c with flips' c = s, rate' c) :
    noise (fun c => flipLaw (rate c)) flips = noise (fun c => flipLaw (rate' c)) flips' := by
  refine char_injective fun a => ?_
  rw [char_noise, char_noise, sum_by_symptoms rate flips fun s => chi a s - 1,
    sum_by_symptoms rate' flips' fun s => chi a s - 1]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  by_cases hs : s = fun _ => false
  · simp [hs]
  · rw [h s hs]

/-- The XOR of two independent bit vectors. -/
noncomputable def conv (P Q : PMF (β → Bool)) : PMF (β → Bool) := P.bind fun x => Q.map fun y b => x b ^^ y b

theorem char_conv [Fintype β] [DecidableEq β] (P Q : PMF (β → Bool)) (a : β → Bool) :
    char (conv P Q) a = char P a * char Q a := by
  have h : ∀ z, (conv P Q z).toReal = ∑ x, (P x).toReal * ((Q.map fun y b => x b ^^ y b) z).toReal := fun z => by
    rw [conv, PMF.bind_apply, tsum_fintype,
      ENNReal.toReal_sum fun x _ => ENNReal.mul_ne_top (P.apply_ne_top x) (PMF.apply_ne_top _ _)]
    simp only [ENNReal.toReal_mul]
  simp only [char, h, sum_mul, mul_assoc]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [← mul_sum, sum_map Q (fun y b => x b ^^ y b) (chi a)]
  simp only [chi_xor, mul_sum]
  exact sum_congr rfl fun y _ => by ring

theorem char_pure [Fintype β] [DecidableEq β] (x a : β → Bool) : char (PMF.pure x) a = chi a x := by
  simp [char, PMF.pure_apply, ite_mul, apply_ite ENNReal.toReal]

/-! ### Coins -/

/-- Fair coins: every set `v i` of output bits is flipped with probability 1/2, independently of the others. -/
noncomputable def coins [Fintype ι] (v : ι → β → Bool) : PMF (β → Bool) :=
  noise (fun _ => PMF.uniformOfFintype Bool) v

theorem char_coins [Fintype ι] [Fintype β] [DecidableEq β] (v : ι → β → Bool) (a : β → Bool) :
    char (coins v) a = if ∀ i, chi a (v i) = 1 then 1 else 0 := by
  have hu : ∀ b, (PMF.uniformOfFintype Bool b).toReal = 1 / 2 := fun b => by simp
  rw [coins, char_noise_eq_prod]
  simp only [hu]
  split_ifs with h
  · refine prod_eq_one fun i _ => ?_
    rw [h i]; norm_num
  · obtain ⟨i, hi⟩ := not_forall.1 h
    refine prod_eq_zero (mem_univ i) ?_
    rw [(chi_or a (v i)).resolve_left hi]; norm_num

/-- **A basis suffices.** If two families of coins span the same space, that is, if every set of one family is the XOR of
some sets of the other, then they have the same law. -/
theorem coins_span [Fintype ι] [Fintype ι'] [Fintype β] [DecidableEq β] (u : ι → β → Bool) (v : ι' → β → Bool)
    (hu : ∀ i, ∃ x : ι' → Bool, u i = fun b => xorAll fun k => x k && v k b)
    (hv : ∀ k, ∃ x : ι → Bool, v k = fun b => xorAll fun i => x i && u i b) : coins u = coins v := by
  refine char_injective fun a => ?_
  rw [char_coins, char_coins]
  congr 1
  refine propext ⟨fun h k => ?_, fun h i => ?_⟩
  · obtain ⟨x, hx⟩ := hv k
    rw [hx, chi_xorAll]; simp [h]
  · obtain ⟨x, hx⟩ := hu i
    rw [hx, chi_xorAll]; simp [h]

/-! ### Channels -/

/-- **The rate formula.** Let `P` be the distribution of a noise channel over the combinations `b` of its
`k` basis symptoms, with positive characters. If the numbers `2^(-k) Σ_a ln (char P a) (-1)^(a·b)` for
`b ≠ 0` are non-negative, then independent faults with these rates have exactly the law `P`. -/
theorem channel_rates [Fintype κ] [DecidableEq κ] (P : PMF (κ → Bool)) (hpos : ∀ a, 0 < char P a)
    (rate : (κ → Bool) → ℝ≥0)
    (hrate : ∀ b, b ≠ (fun _ => false) →
      (rate b : ℝ) = (∑ a, Real.log (char P a) * chi a b) / 2 ^ Fintype.card κ) :
    noise (fun b => flipLaw (rate b)) (fun b i => b i) = P := by
  refine char_injective fun a => ?_
  rw [char_noise, ← Real.exp_log (hpos a)]
  congr 1
  have h1 : ∀ b, (rate b : ℝ) * (chi a b - 1) =
      ((∑ a, Real.log (char P a) * chi b a) * chi b a - (∑ a, Real.log (char P a) * chi b a) *
        chi b (fun _ => false)) / 2 ^ Fintype.card κ := fun b => by
    by_cases hb : b = fun _ => false
    · subst hb; simp
    · rw [hrate b hb, chi_zero_right, chi_comm b a]
      simp only [fun x => chi_comm b x]
      ring
  rw [sum_congr rfl fun b _ => h1 b, ← sum_div, sum_sub_distrib,
    fourier_inversion (fun a => Real.log (char P a)), fourier_inversion (fun a => Real.log (char P a))]
  simp

/-- The converse: if any non-negative rates give the channel, its characters are positive and the rates
are those of the formula. So the formula decides whether a channel is a product of independent faults. -/
theorem channel_rates_unique [Fintype κ] [DecidableEq κ] (P : PMF (κ → Bool)) (rate : (κ → Bool) → ℝ≥0)
    (h : noise (fun b => flipLaw (rate b)) (fun b i => b i) = P) :
    (∀ a, 0 < char P a) ∧ ∀ b, b ≠ (fun _ => false) →
      (rate b : ℝ) = (∑ a, Real.log (char P a) * chi a b) / 2 ^ Fintype.card κ := by
  subst h
  refine ⟨fun a => by rw [char_noise]; exact Real.exp_pos _, fun b hb => ?_⟩
  have h1 : ∀ a, Real.log (char (noise (fun b => flipLaw (rate b)) fun b i => b i) a) =
      ∑ x, (rate x : ℝ) * chi a x - ∑ x, (rate x : ℝ) := fun a => by
    rw [char_noise, Real.log_exp, ← sum_sub_distrib]
    exact sum_congr rfl fun x _ => by ring
  have h2 : ∑ a, chi a b = 0 := by
    have := sum_chi_mul_chi b (fun _ => false)
    simpa [hb] using this
  simp only [h1, sub_mul, sum_sub_distrib, ← mul_sum, h2]
  rw [fourier_inversion]
  field_simp
  simp

/-- What follows for the output bits: if basis error `i` of the channel flips the bits `sym i`, then the
channel flips the outputs as independent faults with the symptoms of the combinations `b` do. -/
theorem channel_symptoms [Fintype κ] [DecidableEq κ] (P : PMF (κ → Bool)) (p : (κ → Bool) → PMF Bool)
    (h : noise p (fun b i => b i) = P) (sym : κ → β → Bool) :
    P.map (fun x o => xorAll fun i => x i && sym i o) = noise p fun b o => xorAll fun i => b i && sym i o := by
  subst h
  rw [noise, noise, PMF.map_comp]
  congr 1
  funext x o
  apply sgn_injective
  simp only [Function.comp_apply, sgn_xorAll, sgn_xorAll_and]
  rw [prod_comm]
  refine prod_congr rfl fun b _ => ?_
  cases x b <;> simp [sgn_xorAll]

/-- A channel that applies each of the `2^k - 1` non-trivial errors with the same probability `e`. -/
theorem depolarizing [Fintype κ] [DecidableEq κ] {e : ℝ} (h1 : 2 ^ Fintype.card κ * e < 1)
    (P : PMF (κ → Bool)) (hP : ∀ x, x ≠ (fun _ => false) → (P x).toReal = e) (rate : ℝ≥0)
    (hrate : (rate : ℝ) = -Real.log (1 - 2 ^ Fintype.card κ * e) / 2 ^ Fintype.card κ) :
    noise (fun _ : κ → Bool => flipLaw rate) (fun b i => b i) = P := by
  have hsum : ∀ a : κ → Bool, a ≠ (fun _ => false) → ∑ x, chi a x = 0 := fun a ha => by
    have := sum_chi_mul_chi a (fun _ => false)
    simpa [ha, chi_comm a] using this
  have hchar : ∀ a : κ → Bool, a ≠ (fun _ => false) → char P a = 1 - 2 ^ Fintype.card κ * e := fun a ha => by
    have hd : ∀ x, (P x).toReal = e + if x = (fun _ => false) then (P fun _ => false).toReal - e else 0 := by
      intro x
      split_ifs with hx
      · rw [hx]; ring
      · rw [hP x hx, add_zero]
    have h2 := sum_toReal P
    rw [sum_congr rfl fun x _ => hd x, sum_add_distrib] at h2
    simp only [sum_const, card_univ, Fintype.card_fun, Fintype.card_bool, nsmul_eq_mul, Nat.cast_pow,
      Nat.cast_ofNat, sum_ite_eq', mem_univ, if_true] at h2
    rw [char, sum_congr rfl fun x _ => by rw [hd x, add_mul], sum_add_distrib, ← mul_sum, hsum a ha]
    simp only [ite_mul, zero_mul, sum_ite_eq', mem_univ, if_true, chi_zero_right]
    linarith
  refine channel_rates P (fun a => ?_) _ fun b hb => ?_
  · by_cases ha : a = fun _ => false
    · rw [ha, char_zero]; exact one_pos
    · rw [hchar a ha]; linarith
  · have h2 : ∀ a, Real.log (char P a) * chi a b = Real.log (1 - 2 ^ Fintype.card κ * e) * chi a b -
        if a = (fun _ => false) then Real.log (1 - 2 ^ Fintype.card κ * e) else 0 := fun a => by
      split_ifs with ha
      · rw [ha, char_zero]; simp
      · rw [hchar a ha, sub_zero]
    simp only [h2, sum_sub_distrib, ← mul_sum]
    rw [show ∑ a, chi a b = 0 by simpa only [chi_comm b] using hsum b hb, hrate]
    simp

/-- `DEPOLARIZE1(p)`: errors X, Z, Y (bits `(1,0), (0,1), (1,1)`), each with probability `p/3`, are three
independent faults with rate `-ln (1 - 4p/3) / 4`. -/
theorem depolarize1 {p : ℝ} (h1 : p < 3 / 4) (P : PMF (Fin 2 → Bool))
    (hP : ∀ x, x ≠ (fun _ => false) → (P x).toReal = p / 3) (rate : ℝ≥0)
    (hrate : (rate : ℝ) = -(1 / 4) * Real.log (1 - 4 * p / 3)) :
    noise (fun _ : Fin 2 → Bool => flipLaw rate) (fun b i => b i) = P := by
  refine depolarizing (e := p / 3) ?_ P hP rate ?_ <;> rw [Fintype.card_fin]
  · linarith
  · rw [hrate, show (1 : ℝ) - 2 ^ 2 * (p / 3) = 1 - 4 * p / 3 by ring]; ring

/-- `DEPOLARIZE2(p)`: the 15 non-trivial Pauli pairs, each with probability `p/15`, are 15 independent
faults with rate `-ln (1 - 16p/15) / 16`. -/
theorem depolarize2 {p : ℝ} (h1 : p < 15 / 16) (P : PMF (Fin 4 → Bool))
    (hP : ∀ x, x ≠ (fun _ => false) → (P x).toReal = p / 15) (rate : ℝ≥0)
    (hrate : (rate : ℝ) = -(1 / 16) * Real.log (1 - 16 * p / 15)) :
    noise (fun _ : Fin 4 → Bool => flipLaw rate) (fun b i => b i) = P := by
  refine depolarizing (e := p / 15) ?_ P hP rate ?_ <;> rw [Fintype.card_fin]
  · linarith
  · rw [hrate, show (1 : ℝ) - 2 ^ 4 * (p / 15) = 1 - 16 * p / 15 by ring]; ring

end ScalerProb
