import ScalerProb.Channel

/-!
# T3: Poisson events flip bits like independent faults

An output bit sees only the parity of the number of events that flip it. Here we show that the parities
of a Poisson stream of events are independent, so that the stream has the law of the noise model
(`events_noise`); that events with a uniformly random shot give independent shots (`events_noise_chunk`);
and that the first event is each column with the right probability (`events_head_none`, `events_head_some`).
-/

namespace ScalerProb

open Finset ProbabilityTheory
open scoped ENNReal NNReal Nat

variable {α β ι : Type*}

/-! ### XOR over a list of events -/

/-- The XOR of the bits `f c` over the events `c` in the list. -/
def xorList (f : α → Bool) (l : List α) : Bool := decide (Odd (l.countP f))

theorem sgn_xorList (f : α → Bool) (l : List α) : sgn (xorList f l) = (l.map fun c => sgn (f c)).prod := by
  rw [xorList, sgn_odd]
  induction l with
  | nil => simp
  | cons c l ih =>
    rw [List.map_cons, List.prod_cons, ← ih, List.countP_cons]
    cases f c <;> simp [pow_succ]

theorem xorList_eq_foldl (f : α → Bool) (l : List α) : xorList f l = l.foldl (fun p c => p ^^ f c) false := by
  have h : ∀ p, sgn (l.foldl (fun p c => p ^^ f c) p) = sgn p * (l.map fun c => sgn (f c)).prod := by
    induction l with
    | nil => simp
    | cons c l ih => intro p; rw [List.foldl_cons, ih, sgn_xor, List.map_cons, List.prod_cons, mul_assoc]
  exact sgn_injective (by rw [sgn_xorList, h, sgn_false, one_mul])

theorem xorList_map (f : β → Bool) (g : α → β) (l : List α) : xorList f (l.map g) = xorList (f ∘ g) l := by
  rw [xorList, xorList, List.countP_map]

/-- Only the parities of the numbers of events matter. -/
theorem xorList_eq_xorAll [Fintype α] [DecidableEq α] (f : α → Bool) (l : List α) :
    xorList f l = xorAll fun c => decide (Odd (l.count c)) && f c := by
  have h : ∀ c, sgn (decide (Odd (l.count c)) && f c) = sgn (f c) ^ l.count c := fun c => by
    cases f c
    · simp
    · rw [Bool.and_true, sgn_odd, sgn_true]
  refine sgn_injective ?_
  rw [sgn_xorList, sgn_xorAll, prod_congr rfl fun c _ => h c, prod_list_map_count]
  exact prod_subset (subset_univ _) fun c _ hc => by
    rw [List.count_eq_zero_of_not_mem (by simpa using hc), pow_zero]

/-! ### Numbers of events, and their parities -/

theorem draws_map (q : PMF α) (f : α → β) (n : ℕ) : (draws q n).map (List.map f) = draws (q.map f) n := by
  induction n with
  | zero => simp [draws, PMF.pure_map]
  | succ n ih =>
    simp only [draws, PMF.map_bind, PMF.bind_map, PMF.map_comp, Function.comp_def, ← ih, List.map_cons]

theorem draws_length (q : PMF α) (n : ℕ) : (draws q n).map List.length = PMF.pure n := by
  induction n with
  | zero => simp [draws, PMF.pure_map]
  | succ n ih =>
    have : ∀ a : α, (draws q n).map (List.length ∘ (a :: ·)) = PMF.pure (n + 1) := fun a => by
      rw [show (List.length ∘ (a :: ·) : List α → ℕ) = (· + 1) ∘ List.length by funext l; simp,
        ← PMF.map_comp, ih, PMF.pure_map]
    simp only [draws, PMF.map_bind, PMF.map_comp, this, PMF.bind_const]

/-- The number of events is Poisson. -/
theorem events_length [Fintype α] (rate : α → ℝ≥0) :
    (events rate).map List.length = poissonPMF (∑ c, rate c) := by
  unfold events
  split_ifs with h
  · ext n
    rw [PMF.pure_map, PMF.pure_apply, poisson_apply, h]
    cases n <;> simp
  · simp only [PMF.map_bind, draws_length, PMF.bind_pure]

/-- A Poisson variable is odd with probability `(1 - exp (-2Λ)) / 2`. -/
theorem poisson_odd (Λ : ℝ≥0) : (poissonPMF Λ).map (fun n => decide (Odd n)) = flipLaw Λ := by
  have h1 : HasSum (fun n => poissonPMFReal Λ n) 1 := poissonPMFRealSum Λ
  have h2 : HasSum (fun n => (-1) ^ n * poissonPMFReal Λ n) (Real.exp (-2 * Λ)) := by
    have := (NormedSpace.expSeries_div_hasSum_exp (-(Λ : ℝ))).mul_left (Real.exp (-Λ))
    rw [← Real.exp_eq_exp_ℝ, ← Real.exp_add, show -(Λ : ℝ) + -Λ = -2 * Λ by ring] at this
    refine this.congr_fun fun n => ?_
    rw [poissonPMFReal, neg_pow]
    ring
  ext b
  have h3 : HasSum (fun n => if b = decide (Odd n) then poissonPMFReal Λ n else 0)
      ((1 + sgn b * Real.exp (-2 * Λ)) / 2) := by
    refine ((h1.add (h2.mul_left (sgn b))).div_const 2).congr_fun fun n => ?_
    rcases Nat.even_or_odd n with hn | hn
    · rw [hn.neg_one_pow, decide_eq_false (Nat.not_odd_iff_even.2 hn)]
      cases b <;> simp
    · rw [hn.neg_one_pow, decide_eq_true hn]
      cases b <;> simp
  rw [PMF.map_apply, ← ENNReal.toReal_eq_toReal_iff' ?_ (PMF.apply_ne_top _ _), toReal_flipLaw, ← h3.tsum_eq,
    ENNReal.tsum_toReal_eq]
  · refine tsum_congr fun n => ?_
    rw [← poissonPMFReal_ofReal_eq_poissonPMF]
    split_ifs
    · exact ENNReal.toReal_ofReal poissonPMFReal_nonneg
    · rfl
  · intro n; split_ifs <;> simp [PMF.apply_ne_top]
  · exact ne_top_of_le_ne_top ((poissonPMF Λ).tsum_coe_ne_top)
      (ENNReal.tsum_le_tsum fun n => by split_ifs <;> simp)

/-- **T3, parity Poissonization.** Draw `N ~ Poisson(Λ)` events with probabilities `rate c / Λ`. Then the
parities of the numbers of events of the single columns are independent, and column `c` is odd with
probability `(1 - exp (-2 rate c)) / 2`. -/
theorem events_parity [Fintype α] [DecidableEq α] (rate : α → ℝ≥0) :
    (events rate).map (fun l c => decide (Odd (l.count c))) = indep fun c => flipLaw (rate c) := by
  have h := congrArg (PMF.map fun y c => decide (Odd (y c).length)) (events_split rate fun c => c)
  rw [PMF.map_comp, indep_map (fun g => events fun c => if c = g then rate c else 0)
    fun _ u => decide (Odd u.length)] at h
  have h1 : (fun (y : α → List α) c => decide (Odd (y c).length)) ∘ classOf (fun c => c) =
      fun (l : List α) c => decide (Odd (l.count c)) := by
    funext l c
    simp only [Function.comp_apply, classOf, List.count_eq_length_filter]
    rfl
  have h2 : ∀ c, (events fun c' => if c' = c then rate c' else 0).map (fun u => decide (Odd u.length)) =
      flipLaw (rate c) := fun c => by
    rw [show (fun u : List α => decide (Odd u.length)) = (fun n => decide (Odd n)) ∘ List.length from rfl,
      ← PMF.map_comp, events_length, poisson_odd]
    simp
  rw [h1] at h
  simp only [h, h2]

/-- **T3 for output bits.** XOR the columns of a Poisson stream of events into a row of bits: the row has
the law of the noise model with independent faults of probability `(1 - exp (-2 rate c)) / 2`. -/
theorem events_noise [Fintype ι] (rate : ι → ℝ≥0) (flips : ι → β → Bool) :
    (events rate).map (fun l b => xorList (fun c => flips c b) l) = noise (fun c => flipLaw (rate c)) flips := by
  classical
  rw [noise, ← events_parity, PMF.map_comp]
  congr 1
  funext l b
  rw [xorList_eq_xorAll]
  rfl

/-- **T3 for a whole chunk.** Let every event also pick one of `B` shots uniformly at random, so that the
pairs (shot, column) form one stream with the rates `rate c` for every shot, `B · Λ` in total. XOR each
event's column into the row of its shot: the `B` rows are independent shots of the noise model. -/
theorem events_noise_chunk [Fintype ι] (B : ℕ) (rate : ι → ℝ≥0) (flips : ι → β → Bool) :
    (events fun e : Fin B × ι => rate e.2).map
        (fun l i b => xorList (fun e => decide (e.1 = i) && flips e.2 b) l) =
      indep fun _ : Fin B => noise (fun c => flipLaw (rate c)) flips := by
  classical
  have h : (indep fun _ : Fin B => noise (fun c => flipLaw (rate c)) flips) =
      ((indep fun e : Fin B × ι => flipLaw (rate e.2)).map fun x i c => x (i, c)).map
        fun y i b => xorAll fun c => y i c && flips c b := by
    rw [indep_curry fun (_ : Fin B) c => flipLaw (rate c),
      indep_map (fun _ : Fin B => indep fun c => flipLaw (rate c)) fun _ x b => xorAll fun c => x c && flips c b]
    rfl
  rw [h, ← events_parity, PMF.map_comp, PMF.map_comp]
  congr 1
  funext l i b
  rw [xorList_eq_xorAll]
  apply sgn_injective
  simp only [Function.comp_apply, sgn_xorAll, Fintype.prod_prod_type]
  rw [prod_eq_single i (fun i' _ hi => prod_eq_one fun c _ => by simp [hi]) (by simp)]
  simp

/-! ### Relabelling events, and the events of the single shots -/

theorem eventLaw_map [Fintype α] [Fintype β] [DecidableEq β] (rate : α → ℝ≥0) (f : α → β)
    (h : ∑ a, rate a ≠ 0) (h' : ∑ b, ∑ a with f a = b, rate a ≠ 0) :
    (eventLaw rate h).map f = eventLaw (fun b => ∑ a with f a = b, rate a) h' := by
  ext b
  have hsum : ∑ b, ∑ a with f a = b, rate a = ∑ a, rate a := sum_fiberwise _ _ _
  rw [PMF.map_apply, eventLaw_apply, tsum_fintype, hsum, ENNReal.coe_finset_sum, sum_filter]
  simp only [eventLaw_apply, eq_comm (a := b), div_eq_mul_inv, sum_mul, ite_mul, zero_mul]

/-- Merging events: if columns are given new names, the rates of columns with equal names add up. -/
theorem events_map [Fintype α] [Fintype β] [DecidableEq β] (rate : α → ℝ≥0) (f : α → β) :
    (events rate).map (List.map f) = events fun b => ∑ a with f a = b, rate a := by
  have hsum : ∑ b, ∑ a with f a = b, rate a = ∑ a, rate a := sum_fiberwise _ _ _
  unfold events
  by_cases h : ∑ a, rate a = 0
  · rw [dif_pos h, dif_pos (hsum.trans h), PMF.pure_map]; rfl
  · rw [dif_neg h, dif_neg (hsum ▸ h), PMF.map_bind]
    simp only [draws_map, eventLaw_map rate f h (hsum ▸ h), hsum]

/-- Events with the rates `rate c` for every one of `B` shots: a uniformly random shot, and a column with
the law of the events of one shot. -/
theorem eventLaw_shots [Fintype ι] {B : ℕ} [NeZero B] (rate : ι → ℝ≥0) (h : ∑ c, rate c ≠ 0)
    (h' : ∑ e : Fin B × ι, rate e.2 ≠ 0) :
    eventLaw (fun e : Fin B × ι => rate e.2) h' =
      (PMF.uniformOfFintype (Fin B)).bind fun i => (eventLaw rate h).map (Prod.mk i) := by
  classical
  have hsum : ∑ e : Fin B × ι, rate e.2 = B * ∑ c, rate c := by simp [Fintype.sum_prod_type]
  ext ⟨i, c⟩
  have h1 : ∀ j, ((eventLaw rate h).map (Prod.mk j)) (i, c) = if i = j then eventLaw rate h c else 0 := fun j => by
    simp only [PMF.map_apply, Prod.mk.injEq, ite_and]
    split_ifs
    · exact (tsum_eq_single c fun c' hc => if_neg hc.symm).trans (if_pos rfl)
    · simp
  simp only [PMF.bind_apply, h1]
  rw [tsum_eq_single i fun j hj => by rw [if_neg hj.symm, mul_zero], if_pos rfl, eventLaw_apply, eventLaw_apply,
    hsum, PMF.uniformOfFintype_apply, Fintype.card_fin, ENNReal.coe_mul, ENNReal.div_eq_inv_mul,
    ENNReal.mul_inv (.inr ENNReal.coe_ne_top) (.inr (by simpa using h)), mul_assoc, ENNReal.div_eq_inv_mul]
  simp

/-- **One stream for a whole chunk.** If every event picks its shot uniformly at random, then each shot
sees its own independent stream of events with the rates of the columns. So the kernel `scatter`, which
draws the events of all shots at once, and the kernels `draw` and `apply`, which work shot by shot, sample
the same law. -/
theorem events_by_shot [Fintype ι] (B : ℕ) (rate : ι → ℝ≥0) :
    (events fun e : Fin B × ι => rate e.2).map
        (fun l i => (l.filter fun e => e.1 = i).map Prod.snd) =
      indep fun _ : Fin B => events rate := by
  classical
  have h := congrArg (PMF.map fun (y : Fin B → List (Fin B × ι)) i => (y i).map Prod.snd)
    (events_split (fun e : Fin B × ι => rate e.2) Prod.fst)
  rw [PMF.map_comp, indep_map (fun i => events fun e : Fin B × ι => if e.1 = i then rate e.2 else 0)
    fun _ u => u.map Prod.snd] at h
  refine h.trans (congrArg indep (funext fun i => ?_))
  rw [events_map]
  congr 1
  funext c
  rw [sum_filter, Fintype.sum_prod_type]
  simp [sum_ite_eq']

/-! ### The first event -/

/-- Which event comes first: none with probability `exp (-Λ)`, … -/
theorem events_head_none [Fintype α] (rate : α → ℝ≥0) :
    (events rate).map List.head? none = ENNReal.ofReal (Real.exp (-(∑ c, rate c : ℝ≥0))) := by
  classical
  rw [PMF.map_apply]
  refine (tsum_eq_single [] fun l hl => if_neg fun h => hl (List.head?_eq_none_iff.1 h.symm)).trans ?_
  simp [events_apply]

/-- … and column `c` with probability `(1 - exp (-Λ)) · rate c / Λ`. -/
theorem events_head_some [Fintype α] (rate : α → ℝ≥0) (c : α) :
    (events rate).map List.head? (some c) =
      ENNReal.ofReal (1 - Real.exp (-(∑ c, rate c : ℝ≥0))) * (rate c / (∑ c, rate c : ℝ≥0)) := by
  classical
  unfold events
  split_ifs with h
  · simp [h, PMF.pure_map]
  · have h1 : ∀ n, (draws (eventLaw rate h) n).map List.head? (some c) =
        if n = 0 then 0 else (rate c / (∑ c, rate c : ℝ≥0) : ℝ≥0∞) := fun n => by
      cases n with
      | zero => simp [draws, PMF.pure_map]
      | succ n =>
        simp only [draws, PMF.map_bind, PMF.map_comp, Function.comp_def, List.head?_cons]
        rw [show (fun a => (draws (eventLaw rate h) n).map fun _ : List α => some a) = fun a => PMF.pure (some a)
          from funext fun a => PMF.map_const _ _]
        rw [PMF.bind_apply, tsum_eq_single c fun a ha => by simp [ha.symm]]
        simp [eventLaw_apply]
    have h2 : ∑' n, (if n = 0 then 0 else poissonPMF (∑ c, rate c) n) =
        ENNReal.ofReal (1 - Real.exp (-(∑ c, rate c : ℝ≥0))) := by
      have h3 := (poissonPMF (∑ c, rate c)).tsum_coe
      rw [tsum_eq_zero_add' ENNReal.summable, poisson_apply] at h3
      simp only [pow_zero, Nat.factorial_zero, Nat.cast_one, inv_one, mul_one] at h3
      rw [tsum_eq_zero_add' ENNReal.summable, ENNReal.ofReal_sub _ (Real.exp_pos _).le, ENNReal.ofReal_one, ← h3,
        ENNReal.add_sub_cancel_left ENNReal.ofReal_ne_top]
      simp
    rw [PMF.map_bind, PMF.bind_apply, ← h2, ← ENNReal.tsum_mul_right]
    refine tsum_congr fun n => ?_
    rw [h1]
    split_ifs <;> simp

end ScalerProb
