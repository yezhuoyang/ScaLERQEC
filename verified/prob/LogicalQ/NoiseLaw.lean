import LogicalQ.Noise
/-!
# Promises about noise and inequalities between numbers

`Noise.lean` says what a promise means, for noise of every kind.  Here is what it is for independent places: something happens at a place with
the probability `1 − ∏ (1 − c)`, where `c` are the numbers of its channels.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb
open scoped ENNReal

section Prob
variable {α β ι : Type*} [Fintype ι]

theorem prob_nonneg (P : PMF α) (A : Set α) : 0 ≤ prob P A := ENNReal.toReal_nonneg

theorem prob_ne_top (P : PMF α) (A : Set α) : P.toOuterMeasure A ≠ ⊤ :=
  ne_top_of_le_ne_top ENNReal.one_ne_top <| by
    rw [PMF.toOuterMeasure_apply]
    exact (ENNReal.tsum_le_tsum fun _ => Set.indicator_le_self _ _ _).trans P.tsum_coe.le

theorem prob_compl (P : PMF α) (a : α) : prob P {x | x ≠ a} = 1 - (P a).toReal := by
  have h : P.toOuterMeasure {x | x ≠ a} + P a = 1 := by
    rw [← P.toOuterMeasure_apply_singleton a, PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, ← ENNReal.tsum_add, ← P.tsum_coe]
    refine tsum_congr fun x => ?_
    by_cases hx : x = a <;> simp [hx]
  have := congrArg ENNReal.toReal h
  rw [ENNReal.toReal_add (prob_ne_top _ _) (P.apply_ne_top a), ENNReal.toReal_one] at this
  unfold prob
  linarith

open Classical in
/-- What happens at one place of an independent family. -/
theorem prob_indep (P : ι → PMF α) (i : ι) (A : Set α) : prob (indep P) {f | f i ∈ A} = prob (P i) A := by
  unfold prob
  congr 1
  rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply]
  have h : ∀ f : ι → α, ({f | f i ∈ A} : Set (ι → α)).indicator (indep P) f =
      ∏ j, (if j = i then A.indicator (P j) (f j) else P j (f j)) := fun f => by
    by_cases hf : f i ∈ A
    · rw [Set.indicator_of_mem (by exact hf), indep_apply]
      refine Finset.prod_congr rfl fun j _ => ?_
      split_ifs with hj
      · subst hj; rw [Set.indicator_of_mem hf]
      · rfl
    · rw [Set.indicator_of_notMem (by exact hf)]
      exact (Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hf])).symm
  rw [tsum_congr h, tsum_prod fun j a => if j = i then A.indicator (P j) a else P j a, Finset.prod_eq_single i]
  · simp
  · intro j _ hj; simp [hj]
  · simp

theorem indep_support {P : ι → PMF α} {f : ι → α} (h : indep P f ≠ 0) (i : ι) : P i (f i) ≠ 0 :=
  fun h0 => h (by rw [indep_apply]; exact Finset.prod_eq_zero (Finset.mem_univ i) h0)

theorem indep_pure (f : ι → α) : (indep fun i => PMF.pure (f i)) = PMF.pure f := by
  classical
  ext g
  rw [indep_apply, PMF.pure_apply]
  split_ifs with h
  · subst h; simp
  · obtain ⟨i, hi⟩ := Function.ne_iff.1 h
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [PMF.pure_apply, hi])
end Prob

namespace Choice
variable {c : Choice}

open Classical in
/-- The probability that something happens: an outcome that is no event does not count. -/
noncomputable def some (c : Choice) : ℝ := (c.outcomes.map fun o => if o.1 = [] then 0 else o.2).sum

theorem some_le_sum (h : c.Valid) : c.some ≤ c.sum :=
  List.sum_le_sum fun o ho => by split_ifs; exacts [h.1 o ho, le_rfl]

theorem some_nonneg (h : c.Valid) : 0 ≤ c.some :=
  List.sum_nonneg fun x hx => by
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
    split_ifs; exacts [le_rfl, h.1 o ho]

theorem some_le_one (h : c.Valid) : c.some ≤ 1 := (some_le_sum h).trans h.2.1

theorem law_of (h : c.Valid) : c.law = (PMF.ofFintype (fun i : Option (Fin c.outcomes.length) =>
    i.elim (.ofReal (1 - c.sum)) fun i => .ofReal c.outcomes[i].2) h.total).map fun i => i.elim [] fun i => c.outcomes[i].1 := by
  rw [law, dif_pos h]

/-- What can happen is one of the outcomes, or nothing. -/
theorem law_support {e : Event} (he : c.law e ≠ 0) (hne : e ≠ []) : c.Valid ∧ ∃ o ∈ c.outcomes, o.1 = e ∧ o.2 ≠ 0 := by
  by_cases h : c.Valid
  · refine ⟨h, ?_⟩
    rw [law_of h, ← PMF.mem_support_iff, PMF.support_map] at he
    obtain ⟨i, hi, rfl⟩ := he
    match i with
    | none => exact absurd rfl hne
    | .some i =>
      refine ⟨_, List.getElem_mem i.2, rfl, fun h0 => ?_⟩
      rw [PMF.mem_support_iff, PMF.ofFintype_apply] at hi
      exact hi (by simp [h0])
  · rw [law, dif_neg h, PMF.pure_apply, if_neg hne] at he
    exact absurd rfl he

/-- Nothing happens with the probability `1 − some`. -/
theorem law_nil (h : c.Valid) : (c.law []).toReal = 1 - c.some := by
  classical
  have h1 : prob c.law {e | e ≠ []} = c.some := by
    have h0 : ∀ i ∈ Finset.univ, (0 : ℝ) ≤ if c.outcomes[(i : Fin c.outcomes.length)].1 = [] then 0 else c.outcomes[i].2 := fun i _ => by
      split_ifs; exacts [le_rfl, h.1 _ (List.getElem_mem _)]
    have hs : ∑ i : Fin c.outcomes.length, (if c.outcomes[i].1 = [] then 0 else c.outcomes[i].2) = c.some :=
      Fin.sum_univ_fun_getElem c.outcomes fun o => if o.1 = [] then 0 else o.2
    unfold prob
    rw [law_of h, PMF.toOuterMeasure_map_apply, PMF.toOuterMeasure_apply_fintype, Fintype.sum_option, ← hs,
      ← ENNReal.toReal_ofReal (Finset.sum_nonneg h0), ENNReal.ofReal_sum_of_nonneg h0]
    congr 1
    simp only [Set.indicator, PMF.ofFintype_apply]
    simp only [Set.mem_preimage, Option.elim, Set.mem_setOf_eq, ne_eq, not_true_eq_false, if_false, zero_add]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hi : c.outcomes[(i : ℕ)].1 = [] <;> simp [hi]
  rw [prob_compl] at h1
  linarith

theorem law_of_zero (h : c.Valid) (h0 : c.some = 0) : c.law = PMF.pure [] := by
  classical
  have h1 : c.law [] = 1 := by
    have := law_nil h
    rw [h0, sub_zero] at this
    rw [← ENNReal.ofReal_toReal (c.law.apply_ne_top []), this, ENNReal.ofReal_one]
  have h2 := (PMF.apply_eq_one_iff c.law []).1 h1
  ext e
  rw [PMF.pure_apply]
  split_ifs with he
  · rw [he, h1]
  · by_contra h3
    have : e ∈ c.law.support := h3
    rw [h2] at this
    exact he this
end Choice

/-! ## Several channels at one place -/

theorem law_support {cs : List Choice} {e : Event} (he : law cs e ≠ 0) :
    ∀ a ∈ e, ∃ c ∈ cs, ∃ o ∈ c.outcomes, a ∈ o.1 ∧ o.2 ≠ 0 := by
  induction cs generalizing e with
  | nil =>
    rw [law, PMF.pure_apply] at he
    have : e = [] := by by_contra h; exact he (if_neg h)
    subst this; simp
  | cons c cs ih =>
    rw [law, ← PMF.mem_support_iff, PMF.mem_support_bind_iff] at he
    obtain ⟨x, hx, he⟩ := he
    rw [PMF.support_map] at he
    obtain ⟨y, hy, rfl⟩ := he
    intro a ha
    rcases List.mem_append.1 ha with ha | ha
    · obtain ⟨_, o, ho, rfl, h0⟩ := Choice.law_support (PMF.mem_support_iff _ _ |>.1 hx) (List.ne_nil_of_mem ha)
      exact ⟨c, by simp, o, ho, ha, h0⟩
    · obtain ⟨d, hd, h⟩ := ih ((PMF.mem_support_iff _ _).1 hy) a ha
      exact ⟨d, by simp [hd], h⟩

theorem law_nil {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) : (law cs []).toReal = (cs.map fun c => 1 - c.some).prod := by
  classical
  induction cs with
  | nil => simp [law]
  | cons c cs ih =>
    have h1 : law (c :: cs) [] = c.law [] * law cs [] := by
      rw [law, PMF.bind_apply, tsum_eq_single []]
      · congr 1
        rw [PMF.map_apply, tsum_eq_single []]
        · simp
        · intro e he; simp [Ne.symm he]
      · intro e he
        rw [PMF.map_apply]
        have : ∀ x : Event, ([] = e ++ x) = False := fun x => by simp [he, eq_comm]
        simp [this]
    rw [h1, ENNReal.toReal_mul, Choice.law_nil (h c (by simp)), ih fun d hd => h d (by simp [hd]), List.map_cons, List.prod_cons]

theorem law_of_zero {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) (h0 : ∀ c ∈ cs, c.some = 0) : law cs = PMF.pure [] := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [law, Choice.law_of_zero (h c (by simp)) (h0 c (by simp)), PMF.pure_bind,
      ih (fun d hd => h d (by simp [hd])) fun d hd => h0 d (by simp [hd]), PMF.pure_map, List.nil_append]

/-- The probability that something happens, if these are the channels. -/
noncomputable def any (cs : List Choice) : ℝ := 1 - (cs.map fun c => 1 - c.some).prod

/-! ## Reports -/

section Reports
open Classical

instance (e : Event) : Decidable (Quiet e) := by unfold Quiet; infer_instance

theorem prob_add (P : PMF Event) (A : Set Event) : prob P A + prob P Aᶜ = 1 := by
  have h : P.toOuterMeasure A + P.toOuterMeasure Aᶜ = 1 := by
    rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, ← ENNReal.tsum_add, ← P.tsum_coe]
    refine tsum_congr fun x => ?_
    by_cases hx : x ∈ A <;> simp [hx]
  have := congrArg ENNReal.toReal h
  rwa [ENNReal.toReal_add (prob_ne_top _ _) (prob_ne_top _ _), ENNReal.toReal_one] at this

/-- The probability that there is a report. -/
noncomputable def Choice.loud (c : Choice) : ℝ := (c.outcomes.map fun o => if Quiet o.1 then 0 else o.2).sum

theorem Choice.loud_nonneg {c : Choice} (h : c.Valid) : 0 ≤ c.loud :=
  List.sum_nonneg fun x hx => by
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
    split_ifs; exacts [le_rfl, h.1 o ho]

theorem quiet_nil : Quiet [] := fun a ha => by cases ha

theorem Choice.loud_le_some {c : Choice} (h : c.Valid) : c.loud ≤ c.some :=
  List.sum_le_sum fun o ho => by
    by_cases h1 : o.1 = []
    · simp [h1, quiet_nil]
    · rw [if_neg h1]; split_ifs; exacts [h.1 o ho, le_rfl]

theorem Choice.prob_quiet {c : Choice} (h : c.Valid) : prob c.law {e | Quiet e} = 1 - c.loud := by
  have h1 : prob c.law {e | Quiet e}ᶜ = c.loud := by
    have h0 : ∀ i ∈ Finset.univ, (0 : ℝ) ≤ if Quiet c.outcomes[(i : Fin c.outcomes.length)].1 then 0 else c.outcomes[i].2 := fun i _ => by
      split_ifs; exacts [le_rfl, h.1 _ (List.getElem_mem _)]
    have hs : ∑ i : Fin c.outcomes.length, (if Quiet c.outcomes[i].1 then 0 else c.outcomes[i].2) = c.loud :=
      Fin.sum_univ_fun_getElem c.outcomes fun o => if Quiet o.1 then 0 else o.2
    unfold prob
    rw [law_of h, PMF.toOuterMeasure_map_apply, PMF.toOuterMeasure_apply_fintype, Fintype.sum_option, ← hs,
      ← ENNReal.toReal_ofReal (Finset.sum_nonneg h0), ENNReal.ofReal_sum_of_nonneg h0]
    congr 1
    simp only [Set.indicator, PMF.ofFintype_apply]
    simp only [Set.mem_preimage, Option.elim, Set.mem_compl_iff, Set.mem_setOf_eq, quiet_nil, not_true_eq_false, if_false, zero_add]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hi : Quiet c.outcomes[(i : ℕ)].1 <;> simp [hi]
  linarith [prob_add c.law {e | Quiet e}]

theorem quiet_append {a b : Event} : Quiet (a ++ b) ↔ Quiet a ∧ Quiet b := by
  simp only [Quiet, List.mem_append, or_imp, forall_and]

/-- There is no report if none of the channels has one. -/
theorem prob_quiet {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) : prob (law cs) {e | Quiet e} = (cs.map fun c => 1 - c.loud).prod := by
  induction cs with
  | nil =>
    unfold prob
    rw [law, PMF.toOuterMeasure_pure_apply, if_pos (show [] ∈ {e | Quiet e} from quiet_nil)]
    simp
  | cons c cs ih =>
    have h1 : (law (c :: cs)).toOuterMeasure {e | Quiet e} = c.law.toOuterMeasure {e | Quiet e} * (law cs).toOuterMeasure {e | Quiet e} := by
      rw [law, PMF.toOuterMeasure_bind_apply, PMF.toOuterMeasure_apply, ← ENNReal.tsum_mul_right]
      refine tsum_congr fun a => ?_
      rw [PMF.toOuterMeasure_map_apply]
      by_cases ha : Quiet a
      · rw [Set.indicator_of_mem (by exact ha)]
        congr 2
        ext b
        simp [quiet_append, ha]
      · rw [Set.indicator_of_notMem (by exact ha), zero_mul]
        have : (a ++ ·) ⁻¹' {e : Event | Quiet e} = ∅ := by
          ext b
          simp [quiet_append, ha]
        rw [this]; simp
    have h2 : prob (law (c :: cs)) {e | Quiet e} = prob c.law {e | Quiet e} * prob (law cs) {e | Quiet e} := by
      unfold prob; rw [h1, ENNReal.toReal_mul]
    rw [h2, Choice.prob_quiet (h c List.mem_cons_self), ih fun d hd => h d (List.mem_cons_of_mem c hd), List.map_cons, List.prod_cons]

/-- The probability that something happens, and that nobody gets a report, if these are the channels. -/
noncomputable def silent (cs : List Choice) : ℝ := (cs.map fun c => 1 - c.loud).prod - (cs.map fun c => 1 - c.some).prod

theorem prob_silent {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) : prob (law cs) {e | e ≠ [] ∧ Quiet e} = silent cs := by
  have h1 : (law cs).toOuterMeasure {e | e ≠ [] ∧ Quiet e} + law cs [] = (law cs).toOuterMeasure {e | Quiet e} := by
    rw [← (law cs).toOuterMeasure_apply_singleton [], PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply, ← ENNReal.tsum_add]
    refine tsum_congr fun x => ?_
    by_cases hx : x = []
    · simp [hx, quiet_nil]
    · by_cases hq : Quiet x <;> simp [hx, hq]
  have h2 := congrArg ENNReal.toReal h1
  rw [ENNReal.toReal_add (prob_ne_top _ _) (PMF.apply_ne_top _ _), law_nil h] at h2
  have h3 := prob_quiet h
  unfold silent
  unfold prob at h3 ⊢
  linarith

/-- The sum of the numbers without a report is large enough. -/
theorem silent_le_sum {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) : silent cs ≤ (cs.map fun c => c.some - c.loud).sum := by
  unfold silent
  suffices 0 ≤ (cs.map fun c => 1 - c.some).prod ∧ (cs.map fun c => 1 - c.some).prod ≤ (cs.map fun c => 1 - c.loud).prod ∧ (cs.map fun c => 1 - c.loud).prod ≤ 1 ∧
      (cs.map fun c => 1 - c.loud).prod - (cs.map fun c => 1 - c.some).prod ≤ (cs.map fun c => c.some - c.loud).sum from this.2.2.2
  induction cs with
  | nil => simp
  | cons c cs ih =>
    obtain ⟨h1, h2, h3, h4⟩ := ih fun d hd => h d (List.mem_cons_of_mem c hd)
    have h5 := Choice.loud_nonneg (h c List.mem_cons_self)
    have h6 := Choice.loud_le_some (h c List.mem_cons_self)
    have h7 := Choice.some_le_one (h c List.mem_cons_self)
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    generalize (cs.map fun c => 1 - c.some).prod = x at *
    generalize (cs.map fun c => 1 - c.loud).prod = y at *
    refine ⟨mul_nonneg (by linarith) h1, mul_le_mul (by linarith) h2 h1 (by linarith), mul_le_one₀ (by linarith) (h1.trans h2) h3, ?_⟩
    nlinarith [mul_nonneg h5 (sub_nonneg.2 h2), mul_nonneg (sub_nonneg.2 h6) (h1.trans h2), mul_nonneg (sub_nonneg.2 h6) (sub_nonneg.2 (h2.trans h3)),
      mul_nonneg h5 (sub_nonneg.2 h4), mul_nonneg (h5.trans h6) (sub_nonneg.2 h2)]
end Reports

/-! ## A product, and a sum that is a little larger -/

theorem any_cons (c : Choice) (cs : List Choice) : any (c :: cs) = c.some + (1 - c.some) * any cs := by
  simp only [any, List.map_cons, List.prod_cons]; ring

theorem any_mem {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) : any cs ∈ Set.Icc (0 : ℝ) 1 := by
  induction cs with
  | nil => simp [any]
  | cons c cs ih =>
    obtain ⟨h1, h2⟩ := ih fun d hd => h d (List.mem_cons_of_mem c hd)
    have h3 := Choice.some_nonneg (h c List.mem_cons_self)
    have h4 := Choice.some_le_one (h c List.mem_cons_self)
    rw [any_cons]
    constructor <;> nlinarith [mul_nonneg (sub_nonneg.2 h4) h1, mul_nonneg (sub_nonneg.2 h4) (sub_nonneg.2 h2)]

theorem some_le_any {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) {c : Choice} (hc : c ∈ cs) : c.some ≤ any cs := by
  induction cs with
  | nil => simp at hc
  | cons d cs ih =>
    have h1 := any_mem fun d' hd => h d' (List.mem_cons_of_mem d hd)
    have h3 := Choice.some_nonneg (h d List.mem_cons_self)
    have h4 := Choice.some_le_one (h d List.mem_cons_self)
    rw [any_cons]
    rcases List.mem_cons.1 hc with rfl | hc
    · nlinarith [mul_nonneg (sub_nonneg.2 h4) h1.1]
    · nlinarith [ih (fun d' hd => h d' (List.mem_cons_of_mem d hd)) hc, mul_nonneg h3 (sub_nonneg.2 h1.2)]

/-- The sum of the numbers is large enough, too. -/
theorem any_le_sum {cs : List Choice} (h : ∀ c ∈ cs, c.Valid) : any cs ≤ (cs.map Choice.some).sum := by
  induction cs with
  | nil => simp [any]
  | cons c cs ih =>
    have h1 := any_mem fun d hd => h d (List.mem_cons_of_mem c hd)
    have h2 := ih fun d hd => h d (List.mem_cons_of_mem c hd)
    have h3 := Choice.some_nonneg (h c List.mem_cons_self)
    rw [any_cons, List.map_cons, List.sum_cons]
    nlinarith [mul_nonneg h3 h1.1]

/-! ## The promises -/

section Promises
variable {S : List Site} {cs : Fin S.length → List Choice}

theorem prob_any (h : ∀ i, ∀ c ∈ cs i, c.Valid) (i : Fin S.length) : prob (indep fun i => law (cs i)) {f | f i ≠ []} = any (cs i) := by
  rw [show {f : Fin S.length → Event | f i ≠ []} = {f | f i ∈ ({e | e ≠ []} : Set Event)} from rfl, prob_indep, prob_compl, law_nil (h i), any]

theorem independent_of (cs : Fin S.length → List Choice) : Noise.Independent (S := S) fun _ => indep fun i => law (cs i) := ⟨_, fun _ => rfl⟩

/-- `each ≤ e` is one inequality for each place. -/
theorem each_iff (h : ∀ i, ∀ c ∈ cs i, c.Valid) (e : ℕ → ℝ) :
    Noise.Each (S := S) (fun _ => indep fun i => law (cs i)) e ↔ ∀ i, any (cs i) ≤ e S[i].qubits.length := by
  constructor
  · intro H i; rw [← prob_any h]; exact H [] i
  · intro H _ i; rw [prob_any h]; exact H i

/-- `unreported ≤ e` is one inequality for each place, too. -/
theorem unreported_iff (h : ∀ i, ∀ c ∈ cs i, c.Valid) (e : ℕ → ℝ) :
    Noise.Unreported (S := S) (fun _ => indep fun i => law (cs i)) e ↔ ∀ i, silent (cs i) ≤ e S[i].qubits.length := by
  have key : ∀ i : Fin S.length, prob (indep fun i => law (cs i)) {f | f i ≠ [] ∧ Quiet (f i)} = silent (cs i) := fun i => by
    rw [show {f : Fin S.length → Event | f i ≠ [] ∧ Quiet (f i)} = {f | f i ∈ ({e | e ≠ [] ∧ Quiet e} : Set Event)} from rfl, prob_indep, prob_silent (h i)]
  constructor
  · intro H i; rw [← key]; exact H [] i
  · intro H _ i; rw [key]; exact H i

/-- `total ≤ e` is one inequality for the circuit. -/
theorem total_iff (h : ∀ i, ∀ c ∈ cs i, c.Valid) (e : ℝ) :
    Noise.Total (S := S) (fun _ => indep fun i => law (cs i)) e ↔ ∑ i, any (cs i) ≤ e := by
  constructor
  · intro H; have := H []; simpa only [prob_any h] using this
  · intro H _; simpa only [prob_any h] using H

theorem local_of (H : ∀ i, ∀ c ∈ cs i, ∀ o ∈ c.outcomes, ∀ a ∈ o.1, ∀ q ∈ a.qubits, q ∈ S[i].qubits) :
    Noise.Local (S := S) fun _ => indep fun i => law (cs i) := fun _ f hf i a ha q hq => by
  obtain ⟨c, hc, o, ho, hao, _⟩ := law_support (indep_support hf i) a ha
  exact H i c hc o ho a hao q hq

theorem pauli_of (H : ∀ i, ∀ c ∈ cs i, ∀ o ∈ c.outcomes, ∀ a ∈ o.1, a.isPauli) :
    Noise.Pauli (S := S) fun _ => indep fun i => law (cs i) := fun _ f hf i a ha => by
  obtain ⟨c, hc, o, ho, hao, _⟩ := law_support (indep_support hf i) a ha
  exact H i c hc o ho a hao

/-- `ideal`: every channel does nothing. -/
theorem ideal_iff (h : ∀ i, ∀ c ∈ cs i, c.Valid) :
    Noise.Ideal (S := S) (fun _ => indep fun i => law (cs i)) ↔ ∀ i, any (cs i) = 0 := by
  constructor
  · intro H i
    rw [← prob_any h i, show indep (fun i => law (cs i)) = PMF.pure fun _ => [] from H []]
    unfold prob
    rw [PMF.toOuterMeasure_pure_apply]
    simp
  · intro H _
    have h1 : ∀ i, ∀ c ∈ cs i, c.some = 0 := fun i c hc => by
      have h2 := H i
      unfold any at h2
      linarith [some_le_any (h i) hc, Choice.some_nonneg (h i c hc), H i]
    rw [show (fun i => law (cs i)) = fun _ => PMF.pure [] from funext fun i => law_of_zero (h i) (h1 i)]
    exact indep_pure _
end Promises

end LogicalQ.Noise
