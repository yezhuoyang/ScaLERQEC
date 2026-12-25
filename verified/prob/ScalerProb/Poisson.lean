import ScalerProb.Law

/-!
# T3: Poisson streams of fault events

`events rate` is the law that all samplers draw from: a Poisson number of events, each an independent
draw of a column with probability proportional to its rate. The main tool is `events_split`: sort the
events into classes, by any rule; then the classes are independent, and each is again such a stream,
with the rates of its own columns. From it follow

* `events_parity`: the parities of the numbers of events of the single columns are independent, and odd
  with probability `(1 - exp (-2 rate)) / 2`;
* `events_by_shot`: events that pick a uniformly random shot make the shots independent and alike;
* `events_head`: which event of an exclusive group comes first (`Groups.lean`).
-/

namespace ScalerProb

open Finset ProbabilityTheory
open scoped ENNReal NNReal Nat

variable {α β G : Type*}

/-- The law of one event: column `c` with probability `rate c / Λ`, where `Λ` is the sum of all rates. -/
noncomputable def eventLaw [Fintype α] (rate : α → ℝ≥0) (h : ∑ c, rate c ≠ 0) : PMF α :=
  PMF.ofFintype (fun c => (rate c / ∑ c', rate c' : ℝ≥0)) (by
    rw [← ENNReal.coe_finset_sum, ← sum_div, div_self h, ENNReal.coe_one])

/-- The fault events: first their number `N ~ Poisson(Λ)`, where `Λ` is the sum of all rates, then `N`
independent events with law `rate c / Λ`. If all rates are 0 there are no events. -/
noncomputable def events [Fintype α] (rate : α → ℝ≥0) : PMF (List α) :=
  if h : ∑ c, rate c = 0 then PMF.pure []
  else (poissonPMF (∑ c, rate c)).bind (draws (eventLaw rate h))

/-! ### The probability of a list of events -/

theorem poisson_apply (Λ : ℝ≥0) (n : ℕ) :
    poissonPMF Λ n = ENNReal.ofReal (Real.exp (-Λ)) * (Λ : ℝ≥0∞) ^ n * ((n ! : ℕ) : ℝ≥0∞)⁻¹ := by
  rw [← poissonPMFReal_ofReal_eq_poissonPMF, poissonPMFReal, ENNReal.ofReal_div_of_pos (by positivity),
    ENNReal.ofReal_mul (Real.exp_pos _).le, ENNReal.ofReal_pow Λ.coe_nonneg, ENNReal.ofReal_coe_nnreal,
    ENNReal.ofReal_natCast, div_eq_mul_inv]

/-- The product of the rates of a list of events, divided by the factorial of its length. -/
noncomputable def listWeight (w : α → ℝ≥0∞) (l : List α) : ℝ≥0∞ :=
  (l.map w).prod * ((l.length ! : ℕ) : ℝ≥0∞)⁻¹

@[simp] theorem listWeight_nil (w : α → ℝ≥0∞) : listWeight w [] = 1 := by simp [listWeight]

theorem listWeight_scale (x : ℝ≥0∞) (w : α → ℝ≥0∞) (l : List α) :
    x ^ l.length * listWeight w l = listWeight (fun c => x * w c) l := by
  have : x ^ l.length * (l.map w).prod = (l.map fun c => x * w c).prod := by
    induction l with
    | nil => simp
    | cons c l ih => simp only [List.length_cons, List.map_cons, List.prod_cons, ← ih]; ring
  rw [listWeight, listWeight, ← mul_assoc, this]

/-- `w c` times the weight of the rest is the weight of the list times its length. -/
theorem listWeight_cons (w : α → ℝ≥0∞) (c : α) (l : List α) :
    w c * listWeight w l = (l.length + 1 : ℕ) * listWeight w (c :: l) := by
  have h : ((l.length + 1 : ℕ) : ℝ≥0∞) * (((l.length + 1)! : ℕ) : ℝ≥0∞)⁻¹ = ((l.length ! : ℕ) : ℝ≥0∞)⁻¹ := by
    rw [Nat.factorial_succ, Nat.cast_mul, ENNReal.mul_inv (by simp) (by simp), ← mul_assoc,
      ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]
  simp only [listWeight, List.map_cons, List.prod_cons, List.length_cons, ← h]
  ring

theorem listWeight_ne_zero {w : α → ℝ≥0∞} {l : List α} (h : listWeight w l ≠ 0) :
    ∀ c ∈ l, w c ≠ 0 := fun c hc h0 =>
  h (by rw [listWeight, List.prod_eq_zero (List.mem_map.2 ⟨c, hc, h0⟩), zero_mul])

theorem eventLaw_apply [Fintype α] {rate : α → ℝ≥0} (h : ∑ c, rate c ≠ 0) (c : α) :
    eventLaw rate h c = rate c / (∑ c', rate c' : ℝ≥0) := by
  rw [eventLaw, PMF.ofFintype_apply, ENNReal.coe_div h]

theorem mul_eventLaw [Fintype α] {rate : α → ℝ≥0} (h : ∑ c, rate c ≠ 0) (c : α) :
    ((∑ c', rate c' : ℝ≥0) : ℝ≥0∞) * eventLaw rate h c = rate c := by
  rw [eventLaw_apply, ENNReal.mul_div_cancel (by simpa using h) ENNReal.coe_ne_top]

/-- The probability of the events `l`, in this order: `exp (-Λ) · ∏ rates / (length of l)!`. -/
theorem events_apply [Fintype α] (rate : α → ℝ≥0) (l : List α) :
    events rate l =
      ENNReal.ofReal (Real.exp (-(∑ c, rate c : ℝ≥0))) * listWeight (fun c => (rate c : ℝ≥0∞)) l := by
  classical
  unfold events
  split_ifs with h
  · rw [h]
    cases l with
    | nil => simp
    | cons c l =>
      have : rate c = 0 := (sum_eq_zero_iff.1 h) c (mem_univ c)
      simp [listWeight, this]
  · rw [PMF.bind_apply, tsum_eq_single l.length fun n hn => by simp [draws_apply, hn.symm],
      draws_apply, if_pos rfl, poisson_apply]
    simp only [← mul_eventLaw h, ← listWeight_scale]
    rw [listWeight]
    ring

/-! ### Sorting the events into classes -/

/-- The events of class `g`, in the order in which they come. -/
def classOf [DecidableEq G] (cls : α → G) (l : List α) (g : G) : List α := l.filter fun c => cls c = g

theorem classOf_cons [DecidableEq G] (cls : α → G) (a : α) (l : List α) :
    classOf cls (a :: l) = Function.update (classOf cls l) (cls a) (a :: classOf cls l (cls a)) := by
  funext g
  by_cases h : cls a = g
  · subst h; simp [classOf]
  · rw [Function.update_of_ne (Ne.symm h)]; simp [classOf, h]

/-- Drawing `n + 1` events with first event `a` and classes `y` is drawing `n` events with the classes
`y` from which this first `a` has been removed. -/
theorem map_classOf_cons [DecidableEq G] [DecidableEq α] (p : PMF (List α)) (cls : α → G) (a : α) (y : G → List α) :
    (p.map (a :: ·)).map (classOf cls) y =
      if (y (cls a)).head? = some a then
        p.map (classOf cls) (Function.update y (cls a) (y (cls a)).tail) else 0 := by
  classical
  rw [PMF.map_comp, PMF.map_apply]
  split_ifs with h
  · rw [PMF.map_apply]
    refine tsum_congr fun l => if_congr ?_ rfl rfl
    have hy : y (cls a) = a :: (y (cls a)).tail := by
      cases hc : y (cls a) with
      | nil => simp [hc] at h
      | cons b t => simp_all
    simp only [Function.comp_apply, classOf_cons]
    constructor
    · intro e
      rw [e]; simp
    · intro e
      rw [← e]; simp [← hy]
  · refine ENNReal.tsum_eq_zero.2 fun l => if_neg fun e => h ?_
    simp [e, classOf_cons]

theorem sum_heads [Fintype α] [DecidableEq α] [Fintype G] [DecidableEq G] (cls : α → G)
    (y : G → List α) (hy : ∀ g, ∀ c ∈ y g, cls c = g) :
    (∑ a, if (y (cls a)).head? = some a then (y (cls a)).length else 0) = ∑ g, (y g).length := by
  have h1 : ∀ a, (if (y (cls a)).head? = some a then (y (cls a)).length else 0) =
      ∑ g, if cls a = g ∧ (y g).head? = some a then (y g).length else 0 := fun a => by
    simp only [ite_and, sum_ite_eq, mem_univ, if_true]
  simp only [h1]
  rw [sum_comm]
  refine sum_congr rfl fun g _ => ?_
  cases h : y g with
  | nil => simp
  | cons c t =>
    have hc : cls c = g := hy g c (by simp [h])
    rw [sum_eq_single c (fun a _ ha => if_neg fun h' => ha (by simpa using h'.2.symm)) (by simp)]
    simp [hc]

/-- The classes of `n` independent events: the probability of finding the lists `y`. -/
theorem draws_classOf [Fintype α] [Fintype G] [DecidableEq G] (q : PMF α) (cls : α → G) (n : ℕ)
    (y : G → List α) :
    (draws q n).map (classOf cls) y = if ∑ g, (y g).length = n then
      ((n ! : ℕ) : ℝ≥0∞) * ∏ g, listWeight (fun c => if cls c = g then q c else 0) (y g) else 0 := by
  classical
  induction n generalizing y with
  | zero =>
    have h : ∑ g, (y g).length = 0 ↔ y = fun _ => [] := by simp [funext_iff]
    simp only [draws, PMF.pure_map, PMF.pure_apply, h, show classOf cls [] = fun _ => [] from rfl]
    split_ifs with hy
    · simp [hy]
    · rfl
  | succ n ih =>
    set W : ℝ≥0∞ := ∏ g, listWeight (fun c => if cls c = g then q c else 0) (y g) with hW
    have step : ∀ a, q a * ((draws q n).map (a :: ·)).map (classOf cls) y =
        if ∑ g, (y g).length = n + 1 then ((n ! : ℕ) : ℝ≥0∞) *
          (W * ((if (y (cls a)).head? = some a then (y (cls a)).length else 0 : ℕ) : ℝ≥0∞)) else 0 := by
      intro a
      rw [map_classOf_cons, ih]
      by_cases h : (y (cls a)).head? = some a
      · obtain ⟨t, ht⟩ : ∃ t, y (cls a) = a :: t := by
          cases hc : y (cls a) with
          | nil => simp [hc] at h
          | cons b t => exact ⟨t, by simp_all⟩
        have hsum : ∑ g, (Function.update y (cls a) t g).length + 1 = ∑ g, (y g).length := by
          rw [← add_sum_erase univ _ (mem_univ (cls a)),
            ← add_sum_erase univ (fun g => (y g).length) (mem_univ (cls a))]
          rw [sum_congr rfl fun g hg => by rw [Function.update_of_ne (ne_of_mem_erase hg)]]
          simp only [Function.update_self, ht, List.length_cons]
          ring
        have hprod : q a * ∏ g, listWeight (fun c => if cls c = g then q c else 0)
            (Function.update y (cls a) t g) = W * ((y (cls a)).length : ℕ) := by
          rw [hW, ← mul_prod_erase univ _ (mem_univ (cls a)),
            ← mul_prod_erase univ (fun g => listWeight _ (y g)) (mem_univ (cls a))]
          rw [prod_congr rfl fun g hg => by rw [Function.update_of_ne (ne_of_mem_erase hg)]]
          have := listWeight_cons (fun c => if cls c = cls a then q c else 0) a t
          simp only [if_true] at this
          simp only [Function.update_self, ht, ← mul_assoc, this, List.length_cons]
          ring
        simp only [ht, List.head?_cons, if_true, List.tail_cons, ← hsum, Nat.add_right_cancel_iff]
        split_ifs
        · rw [mul_left_comm, hprod, ht]
        · simp
      · simp [h]
    rw [draws, PMF.map_bind, PMF.bind_apply, tsum_fintype]
    simp only [step]
    split_ifs with hn
    · rw [← mul_sum, ← mul_sum, ← Nat.cast_sum]
      by_cases h0 : W = 0
      · simp [h0]
      · rw [sum_heads cls y fun g c hc => ?_, hn, Nat.factorial_succ, Nat.cast_mul]
        · ring
        · have h1 := listWeight_ne_zero (prod_ne_zero_iff.1 h0 g (mem_univ g)) c hc
          by_contra h2
          simp [h2] at h1
    · simp

/-- **Splitting.** Sort the fault events into classes, by any rule `cls`. The classes are independent of
each other, and the events of class `g`, in their order, are a stream with the rates of the columns in
`g`. (`indep` is the law of independent components, see `Law.lean`.) -/
theorem events_split [Fintype α] [Fintype G] [DecidableEq G] (rate : α → ℝ≥0) (cls : α → G) :
    (events rate).map (classOf cls) =
      indep fun g => events fun c => if cls c = g then rate c else 0 := by
  classical
  ext y
  have hΛ : ∏ g, ENNReal.ofReal (Real.exp (-(∑ c, if cls c = g then rate c else 0 : ℝ≥0))) =
      ENNReal.ofReal (Real.exp (-(∑ c, rate c : ℝ≥0))) := by
    rw [← ENNReal.ofReal_prod_of_nonneg fun _ _ => (Real.exp_pos _).le, ← Real.exp_sum, sum_neg_distrib,
      ← NNReal.coe_sum, sum_comm]
    simp
  have hW : ∀ g, listWeight (fun c => ((if cls c = g then rate c else 0 : ℝ≥0) : ℝ≥0∞)) (y g) =
      listWeight (fun c => if cls c = g then (rate c : ℝ≥0∞) else 0) (y g) := fun g => by
    congr 1; funext c; split_ifs <;> simp
  simp only [indep_apply, events_apply, prod_mul_distrib, hΛ, hW]
  unfold events
  split_ifs with h
  · have hr : ∀ c, rate c = 0 := fun c => (sum_eq_zero_iff.1 h) c (mem_univ c)
    simp only [PMF.pure_map, PMF.pure_apply, hr, show classOf cls [] = fun _ => [] from rfl]
    split_ifs with hy
    · simp [hy]
    · obtain ⟨g, hg⟩ := Function.ne_iff.1 hy
      obtain ⟨c, hc⟩ := List.exists_mem_of_ne_nil _ hg
      rw [prod_eq_zero (mem_univ g), mul_zero]
      by_contra h0
      simpa using listWeight_ne_zero h0 c hc
  · rw [PMF.map_bind, PMF.bind_apply, tsum_eq_single (∑ g, (y g).length) fun n hn => by
      rw [draws_classOf, if_neg hn.symm, mul_zero]]
    rw [draws_classOf, if_pos rfl, poisson_apply]
    have : ∀ g, listWeight (fun c => if cls c = g then (rate c : ℝ≥0∞) else 0) (y g) =
        ((∑ c, rate c : ℝ≥0) : ℝ≥0∞) ^ (y g).length *
          listWeight (fun c => if cls c = g then eventLaw rate h c else 0) (y g) := fun g => by
      rw [listWeight_scale]
      congr 1; funext c
      split_ifs
      · rw [mul_eventLaw]
      · simp
    simp only [this, prod_mul_distrib, prod_pow_eq_pow_sum]
    rw [show ∀ a b c d e : ℝ≥0∞, a * b * c * (d * e) = a * (b * e) * (c * d) by intros; ring,
      ENNReal.inv_mul_cancel (by simp [Nat.factorial_ne_zero]) (by simp), mul_one]

end ScalerProb
