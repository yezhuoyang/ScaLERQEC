import ScalerProb.Shots
import ScalerCore.Model

/-!
# Exclusive groups, and the law of a fault table

Some channels are not products of independent faults. Their outcomes form a *group* of columns, of which
only the first event of a shot counts (`Model.keepFirst`, the kernel `dedupe`). Here we show that this gives
every outcome its probability (`exclusive_rates`), and that groups and ordinary columns, although they
share one stream of events, are independent of each other (`events_table`): a shot has the law that
`faults.hpp` promises. Only the total rate of each set of flipped bits in each group matters (`FaultTable.groupLaw_congr`).
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore
open scoped ENNReal NNReal

variable {β ι κ α : Type*}

/-- **The rates of an exclusive group.** Outcome `c` shall have probability `q c`, and "nothing" the
probability `q0`. With the rates `-ln q0 · q c / (1 - q0)`, the first event of the group is `c` with
probability `q c`, and there is no event with probability `q0`. -/
theorem exclusive_rates [Fintype ι] {q0 : ℝ} (h0 : 0 < q0) (h1 : q0 < 1) (q : ι → ℝ≥0)
    (hq : ∑ c, (q c : ℝ) = 1 - q0) (rate : ι → ℝ≥0)
    (hrate : ∀ c, (rate c : ℝ) = -Real.log q0 * q c / (1 - q0)) :
    (events rate).map List.head? none = ENNReal.ofReal q0 ∧
      ∀ c, (events rate).map List.head? (some c) = q c := by
  have h2 : 1 - q0 ≠ 0 := by linarith
  have h3 : Real.log q0 ≠ 0 := (Real.log_neg h0 h1).ne
  have hΛ : ((∑ c, rate c : ℝ≥0) : ℝ) = -Real.log q0 := by
    rw [NNReal.coe_sum]
    simp only [hrate]
    rw [← sum_div, ← mul_sum, hq]
    field_simp
  have hexp : Real.exp (-(∑ c, rate c : ℝ≥0)) = q0 := by rw [hΛ, neg_neg, Real.exp_log h0]
  have hΛ0 : (∑ c, rate c : ℝ≥0) ≠ 0 := fun h => h3 (by simpa [h] using hΛ.symm)
  refine ⟨by rw [events_head_none, hexp], fun c => ?_⟩
  rw [events_head_some, hexp, ← ENNReal.coe_div hΛ0, ← ENNReal.ofReal_coe_nnreal,
    ← ENNReal.ofReal_mul (by linarith), ← ENNReal.ofReal_coe_nnreal (p := q c)]
  congr 1
  rw [NNReal.coe_div, hΛ, hrate]
  field_simp

/-! ### What `keepFirst` leaves over -/

/-- The flip of bit `b` by the first event of a group; nothing if there is none. -/
def firstFlip (f : α → Bool) (o : Option α) : Bool := o.elim false f

theorem firstFlip_map {β : Type*} (f : β → Bool) (g : α → β) (o : Option α) :
    firstFlip f (o.map g) = firstFlip (fun a => f (g a)) o := by cases o <;> rfl

theorem sgn_keepFirst (grp : ℕ → ℕ) (null : ℕ) (f : ℕ → Bool) (hnull : f null = false) (R : Finset ℕ)
    (h0 : 0 ∉ R) (l : List ℕ) (hR : ∀ c ∈ l, grp c ≠ 0 → grp c ∈ R) (seen : List ℕ) :
    sgn (xorList f (Model.keepFirst grp null seen l)) = sgn (xorList f (l.filter fun c => grp c = 0)) *
      ∏ g ∈ R with g ∉ seen, sgn (firstFlip f (l.filter fun c => grp c = g).head?) := by
  induction l generalizing seen with
  | nil => simp [Model.keepFirst, sgn_xorList, firstFlip]
  | cons c l ih =>
    have ih := ih fun c hc => hR c (List.mem_cons_of_mem _ hc)
    have hother : ∀ g, g ≠ grp c → ((c :: l).filter fun c => grp c = g) = l.filter fun c => grp c = g :=
      fun g hg => by simp [hg.symm]
    rw [Model.keepFirst]
    by_cases hg : grp c = 0
    · rw [if_neg (by simp [hg]), sgn_xorList, List.map_cons, List.prod_cons, ← sgn_xorList, ih]
      rw [List.filter_cons_of_pos (by simpa using hg), sgn_xorList f (c :: _), List.map_cons, List.prod_cons,
        ← sgn_xorList, mul_assoc]
      congr 2
      have : (R.filter fun g => g ∉ grp c :: seen) = R.filter fun g => g ∉ seen :=
        filter_congr fun g hgR => by
          have : g ≠ grp c := fun h => h0 (hg ▸ h ▸ hgR)
          simp [this]
      rw [this]
      refine prod_congr rfl fun g hgR => ?_
      rw [hother g fun h => h0 (hg ▸ h ▸ (mem_filter.1 hgR).1)]
    · have hzero : ((c :: l).filter fun c => grp c = 0) = l.filter fun c => grp c = 0 := hother 0 (Ne.symm hg)
      by_cases hs : grp c ∈ seen
      · rw [if_pos ⟨hg, hs⟩, sgn_xorList, List.map_cons, List.prod_cons, ← sgn_xorList, ih, hnull, sgn_false,
          one_mul, hzero]
        congr 1
        refine prod_congr rfl fun g hgR => ?_
        rw [hother g fun h => (mem_filter.1 hgR).2 (h ▸ hs)]
      · rw [if_neg fun h => hs h.2, sgn_xorList, List.map_cons, List.prod_cons, ← sgn_xorList, ih, hzero]
        have hmem : grp c ∈ R.filter fun g => g ∉ seen := mem_filter.2 ⟨hR c List.mem_cons_self hg, hs⟩
        rw [← mul_prod_erase _ _ hmem, mul_left_comm]
        congr 1
        have : (R.filter fun g => g ∉ grp c :: seen) = (R.filter fun g => g ∉ seen).erase (grp c) := by
          ext g
          simp only [mem_filter, mem_erase, List.mem_cons, not_or]
          tauto
        rw [this]
        congr 1
        · simp [firstFlip]
        · refine prod_congr rfl fun g hgR => ?_
          rw [hother g (ne_of_mem_erase hgR)]

/-- After `dedupe`, a shot is flipped by all of its events without a group, and by the first event of each
group. -/
theorem xorList_keepFirst (grp : ℕ → ℕ) (null : ℕ) (f : ℕ → Bool) (hnull : f null = false) (G : ℕ)
    (l : List ℕ) (hG : ∀ c ∈ l, grp c ≤ G) :
    xorList f (Model.keepFirst grp null [] l) = (xorList f (l.filter fun c => grp c = 0) ^^
      xorAll fun g : Fin G => firstFlip f (l.filter fun c => grp c = g + 1).head?) := by
  apply sgn_injective
  rw [sgn_keepFirst grp null f hnull ((range G).map ⟨(· + 1), Nat.succ_injective⟩) (by simp) l
    (fun c hc h => by
      have := hG c hc
      simp only [mem_map, mem_range, Function.Embedding.coeFn_mk]
      exact ⟨grp c - 1, by omega, by omega⟩), sgn_xor, sgn_xorAll]
  simp only [List.not_mem_nil, not_false_eq_true, filter_true, prod_map, Function.Embedding.coeFn_mk]
  rw [Fin.prod_univ_eq_prod_range (fun g => sgn (firstFlip f (l.filter fun c => grp c = g + 1).head?)) G]

/-! ### The law of a fault table -/

/-- The columns of a fault table, `FaultTable` in `faults.hpp`: `C` columns with their rates, their groups
(0 is "no group", the others are `1, …, G`) and the output bits that they flip. -/
structure FaultTable (C G : ℕ) (β : Type*) where
  rate : Fin C → ℝ≥0
  group : Fin C → Fin (G + 1)
  flips : Fin C → β → Bool

/-- The rates of the columns in group `g`. -/
def FaultTable.rateOf {C G : ℕ} (T : FaultTable C G β) (g : Fin (G + 1)) (c : Fin C) : ℝ≥0 :=
  if T.group c = g then T.rate c else 0

/-- The flips by the first events of the groups, which are independent of each other. -/
noncomputable def FaultTable.groupLaw {C G : ℕ} (T : FaultTable C G β) : PMF (β → Bool) :=
  (indep fun g : Fin G => (events (T.rateOf g.succ)).map List.head?).map fun first b =>
    xorAll fun g => firstFlip (fun c => T.flips c b) (first g)

/-- **The law of `faults.hpp`** for the flips of one shot by the columns. The columns without a group are independent
faults; of every group only the first event counts, and the groups are independent of each other and of the rest. -/
noncomputable def FaultTable.law {C G : ℕ} (T : FaultTable C G β) : PMF (β → Bool) :=
  conv (noise (fun c => flipLaw (T.rateOf 0 c)) T.flips) T.groupLaw

/-- `faults.hpp` with coins and constant flips: the whole law of one shot. -/
noncomputable def FaultTable.shot {C G K : ℕ} (T : FaultTable C G β) (coin : Fin K → β → Bool) (constant : β → Bool) :
    PMF (β → Bool) := conv T.law (conv (coins coin) (PMF.pure constant))

/-- **Groups.** Draw one Poisson stream of events from all columns of the table, keep of every group only
the first event, and XOR the columns: the result has the law of the fault table. -/
theorem events_table {C G : ℕ} (T : FaultTable C G β) :
    (events T.rate).map (fun l b => xorList (fun c => T.flips c b) (l.filter fun c => T.group c = 0) ^^
      xorAll fun g : Fin G => firstFlip (fun c => T.flips c b) (l.filter fun c => T.group c = g.succ).head?) =
      T.law := by
  have h := congrArg (PMF.map fun (y : Fin (G + 1) → List (Fin C)) b =>
    xorList (fun c => T.flips c b) (y 0) ^^
      xorAll fun g : Fin G => firstFlip (fun c => T.flips c b) (y g.succ).head?) (events_split T.rate T.group)
  rw [PMF.map_comp] at h
  refine Eq.trans ?_ (h.trans ?_)
  · rfl
  · rw [indep_succ, PMF.map_bind, FaultTable.law, FaultTable.groupLaw, conv, ← events_noise, PMF.bind_map]
    congr 1
    funext u
    simp only [PMF.map_comp, Function.comp_def, push_zero, push_succ]
    rw [← indep_map, PMF.map_comp]
    rfl

/-- Groups in which all rates are 0 do nothing. -/
theorem FaultTable.groupLaw_zero {C G : ℕ} (T : FaultTable C G β) (h : ∀ c, T.group c ≠ 0 → T.rate c = 0) :
    T.groupLaw = PMF.pure fun _ => false := by
  have h0 : ∀ g : Fin G, (events (T.rateOf g.succ)).map List.head? = PMF.pure none := fun g => by
    have : T.rateOf g.succ = fun _ => 0 := funext fun c => by
      unfold FaultTable.rateOf
      split_ifs with hc
      · exact h c (hc ▸ Fin.succ_ne_zero g)
      · rfl
    rw [events, dif_pos (by simp [this]), PMF.pure_map]; rfl
  have h1 := indep_map (fun _ : Fin G => (PMF.pure () : PMF Unit)) fun _ _ => (none : Option (Fin C))
  simp only [PMF.pure_map] at h1
  rw [FaultTable.groupLaw]
  simp only [h0]
  rw [← h1, PMF.map_comp]
  refine (PMF.map_const _ _).trans ?_
  congr 1
  funext b
  simp [xorAll, firstFlip]

/-! ### Rearranging a fault table -/

section Total

variable [Fintype β] {C C' G : ℕ}

/-- The total rate of the columns in group `g` that flip exactly the bits `s`. -/
def FaultTable.total (T : FaultTable C G β) (g : ℕ) (s : β → Bool) : ℝ≥0 :=
  ∑ c with T.flips c = s ∧ (T.group c : ℕ) = g, T.rate c

theorem FaultTable.sum_rateOf (T : FaultTable C G β) (g : Fin (G + 1)) (s : β → Bool) :
    ∑ c with T.flips c = s, T.rateOf g c = T.total g s := by
  simp only [FaultTable.total, FaultTable.rateOf, sum_filter, ite_and, Fin.ext_iff]

/-- Only the total rate of every set of flipped bits matters in a group. So columns of the same group with equal
symptoms can be merged, columns with rate 0 can be dropped, and the order of the columns is irrelevant. -/
theorem FaultTable.groupLaw_congr [DecidableEq β] (T : FaultTable C G β) (T' : FaultTable C' G β)
    (h : ∀ g : ℕ, g ≠ 0 → ∀ s, T.total g s = T'.total g s) : T.groupLaw = T'.groupLaw := by
  have key : ∀ {C : ℕ} (T : FaultTable C G β), T.groupLaw =
      (indep fun g : Fin G => (events fun s => T.total (g + 1) s).map List.head?).map
        fun first b => xorAll fun g => firstFlip (fun s => s b) (first g) := fun T => by
    have hg : ∀ g : Fin G, (events fun s => T.total (g + 1) s).map List.head? =
        ((events (T.rateOf g.succ)).map List.head?).map (Option.map T.flips) := fun g => by
      rw [show (fun s => T.total (g + 1) s) = fun s => ∑ c with T.flips c = s, T.rateOf g.succ c from
        funext fun s => (T.sum_rateOf g.succ s).symm, ← events_map, PMF.map_comp, PMF.map_comp]
      congr 1
      funext l
      exact List.head?_map
    simp only [hg]
    rw [FaultTable.groupLaw, ← indep_map (fun g : Fin G => (events (T.rateOf g.succ)).map List.head?)
      fun _ o => o.map T.flips, PMF.map_comp]
    congr 1
    funext first b
    simp only [Function.comp_apply, firstFlip_map]
  rw [key, key]
  simp only [fun (g : Fin G) s => h (g + 1) (Nat.succ_ne_zero _) s]

end Total

end ScalerProb
