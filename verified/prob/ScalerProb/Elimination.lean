import ScalerProb.Engine

/-!
# Exact logical error rates of circuits whose detectors discard shots

`src/scalerqec/rare/elimination.py` calculates the logical error rate after post-selection without random numbers. It adds the
faults one after the other to a table with the probabilities of all patterns of some *rows*. A row is a detector, an observable,
or the XOR of some of them. A detector that discards a shot is dropped as soon as the last fault that can flip it has been added:
only the patterns in which it has the right value go on. So the table has numbers only for the rows that are *open* at that time.

* `table_law`: at every time, the number of a pattern is the probability that all rows closed so far have their values, and that
  the open rows have this pattern.
* `law_faults`: the faults of a fault table, with its exclusive groups and coins, added in this way, have the law of the table.
* `Plan.postselected`: so sums over the final table are the share of the shots that are kept, and the logical error rate among them.
  The rows may be any invertible sums of the outputs, and the decoder may be any function.
* `quantum_to_postselected`: these are the values that quantum mechanics predicts for the noisy circuit.

The numbers here are exact. The program calculates with double precision (`QEPG/engine/mixer.cpp`), and which bit of an index
belongs to which row is not a subject of this file. How the order and the rows are found (`orders.py`) does not matter: `Plan` says
what they have to satisfy.
-/

namespace ScalerProb.Elimination

open Finset ProbabilityTheory ScalerCore ScalerCore.Clifford
open scoped ENNReal NNReal

variable {β ρ : Type*}

/-! ### The method -/

/-- One fault, or several that exclude each other. Member `(m, p)` of the list happens with probability `p`, and then the rows `m`
are flipped. At most one member happens. -/
structure Fault (β : Type*) where
  members : List ((β → Bool) × ℝ≥0)
  le_one : (members.map (·.2)).sum ≤ 1

/-- The probability that no member happens. -/
def Fault.rest (F : Fault β) : ℝ≥0 := 1 - (F.members.map (·.2)).sum

/-- A fault that has only one member. -/
def Fault.single (m : β → Bool) (p : ℝ≥0) (h : p ≤ 1) : Fault β := ⟨[(m, p)], by simpa using h⟩

/-- What the program stores: which rows are open, and a number for every pattern of the open rows. For `k` open rows these are `2^k`
numbers. (`ℝ≥0∞` are the numbers from 0 on, with infinity, as for probabilities in Mathlib.) -/
structure State (β : Type*) where
  rows : Finset β
  table : (rows → Bool) → ℝ≥0∞

/-- No row is open, and the only pattern has probability 1. -/
def start : State β := ⟨∅, fun _ => 1⟩

/-- The steps of the calculation. -/
inductive Step (β : Type*)
  /-- Open row `r`. No fault has flipped it so far, so it is 0. (`Mixer::grow`) -/
  | grow (r : β)
  /-- Add a fault. (`Mixer::mix`, and `Mixer::choose` for faults that exclude each other) -/
  | mix (F : Fault β)
  /-- Keep only the patterns in which row `r` is `v`, and forget the row. (`Mixer::close`) -/
  | close (r : β) (v : Bool)

/-- What a step does to the table `t`.

* `grow`: the new number of a pattern is 0 if the new row is 1, else the old number.
* `mix`: `t'(w) = (1 - Σ p) t(w) + Σ p t(w ⊕ m)`, where the sums are over the members `(m, p)` of the fault. See `mix_single`.
* `close`: `t'(w) = t(w, with v in row r)`. -/
noncomputable def Step.apply [DecidableEq β] : Step β → State β → State β
  | .grow r, σ => ⟨insert r σ.rows, fun w =>
      if w ⟨r, mem_insert_self r _⟩ then 0 else σ.table fun s => w ⟨s, mem_insert_of_mem s.2⟩⟩
  | .mix F, σ => ⟨σ.rows, fun w =>
      F.rest * σ.table w + (F.members.map fun m => m.2 * σ.table fun s => w s ^^ m.1 s).sum⟩
  | .close r v, σ => ⟨σ.rows.erase r, fun w =>
      σ.table fun s => if h : (s : β) = r then v else w ⟨s, mem_erase.2 ⟨h, s.2⟩⟩⟩

/-- The whole calculation: one step after the other. -/
noncomputable def run [DecidableEq β] (steps : List (Step β)) (σ : State β := start) : State β :=
  steps.foldl (fun σ s => s.apply σ) σ

/-- For a single fault that flips the rows `m` with probability `p`, a step is `t'(w) = (1 - p) t(w) + p t(w ⊕ m)`. -/
theorem mix_single [DecidableEq β] (σ : State β) (m : β → Bool) (p : ℝ≥0) (h : p ≤ 1) :
    ((Step.mix (.single m p h)).apply σ).table = fun w => (1 - p : ℝ≥0) * σ.table w + p * σ.table fun r => w r ^^ m r := by
  funext w
  simp [Step.apply, Fault.single, Fault.rest]

/-- The conditions for a calculation in which the rows `opened` are open and the rows `closed` have been closed: a fault flips only
rows that are open, only an open row is closed, and a row is opened at most once. So no fault flips a row after it was closed. -/
def Allowed [DecidableEq β] : List (Step β) → (opened closed : Finset β) → Prop
  | [], _, _ => True
  | .grow r :: l, S, C => r ∉ S ∧ r ∉ C ∧ Allowed l (insert r S) C
  | .mix F :: l, S, C => (∀ m ∈ F.members, ∀ r, m.1 r = true → r ∈ S) ∧ Allowed l S C
  | .close r _ :: l, S, C => r ∈ S ∧ Allowed l (S.erase r) (insert r C)

/-- The faults of a calculation, in their order. -/
def faultsOf (steps : List (Step β)) : List (Fault β) :=
  steps.filterMap fun | .mix F => some F | _ => none

/-! ### The law of the faults -/

/-- The law of the rows that a fault flips: those of the member that happens, or none. -/
noncomputable def Fault.law (F : Fault β) : PMF (β → Bool) :=
  (PMF.ofFintype (fun o : Option (Fin F.members.length) => o.elim (F.rest : ℝ≥0∞) fun i => (F.members.get i).2) (by
    rw [Fintype.sum_option]
    simp only [Option.elim]
    rw [← ENNReal.coe_finset_sum, ← ENNReal.coe_add, ENNReal.coe_eq_one, Fault.rest]
    have : ∑ i : Fin F.members.length, (F.members.get i).2 = (F.members.map (·.2)).sum := by
      rw [← List.sum_ofFn]
      congr 1
      exact List.ext_get (by simp) (by simp)
    rw [this]
    exact tsub_add_cancel_of_le F.le_one)).map fun o b => firstFlip (fun i => (F.members.get i).1 b) o

/-- The law of the rows that all faults flip together. The faults are independent, and what they flip is added (XOR). See also
`law_eq_indep`. -/
noncomputable def law : List (Fault β) → PMF (β → Bool)
  | [] => PMF.pure fun _ => false
  | F :: l => conv F.law (law l)

theorem sum_members (F : Fault β) (g : (β → Bool) × ℝ≥0 → ℝ≥0∞) :
    ∑ i : Fin F.members.length, g (F.members.get i) = (F.members.map g).sum := by
  rw [← List.sum_ofFn]
  congr 1
  exact List.ext_get (by simp) (by simp)

theorem prob_map {α γ : Type*} (P : PMF α) (f : α → γ) (A : Set γ) :
    (P.map f).toOuterMeasure A = P.toOuterMeasure (f ⁻¹' A) := PMF.toOuterMeasure_map_apply ..

/-- The mean of a function of what a fault flips. -/
theorem prob_bind_fault {γ : Type*} (F : Fault β) (f : (β → Bool) → PMF γ) (A : Set γ) :
    (F.law.bind f).toOuterMeasure A =
      F.rest * (f fun _ => false).toOuterMeasure A + (F.members.map fun m => m.2 * (f m.1).toOuterMeasure A).sum := by
  rw [Fault.law, PMF.bind_map, PMF.toOuterMeasure_bind_apply, tsum_fintype, Fintype.sum_option,
    ← sum_members F fun m => m.2 * (f m.1).toOuterMeasure A]
  rfl

theorem conv_comm (P Q : PMF (β → Bool)) : conv P Q = conv Q P := by
  simp only [conv, ← PMF.bind_pure_comp]
  rw [PMF.bind_comm]
  simp only [Function.comp_def, Bool.xor_comm]

theorem conv_assoc (P Q R : PMF (β → Bool)) : conv (conv P Q) R = conv P (conv Q R) := by
  simp only [conv, PMF.bind_bind, PMF.bind_map, PMF.map_bind, PMF.map_comp, Function.comp_def, Bool.xor_assoc]

theorem conv_zero (P : PMF (β → Bool)) : conv P (PMF.pure fun _ => false) = P := by
  rw [conv_pure]
  simp only [Bool.xor_false]
  exact PMF.map_id P

theorem prob_conv_fault (F : Fault β) (P : PMF (β → Bool)) (A : Set (β → Bool)) :
    (conv F.law P).toOuterMeasure A = F.rest * P.toOuterMeasure A +
      (F.members.map fun m => m.2 * P.toOuterMeasure {y | (fun b => m.1 b ^^ y b) ∈ A}).sum := by
  rw [conv, prob_bind_fault]
  simp only [prob_map, Bool.false_xor]
  rfl

/-! ### The table is right at every time -/

/-- The table is right for the faults so far. `P` is the law of what they flip, `C` are the rows that have been closed, and `K` says
that these have their values. -/
structure Holds [DecidableEq β] (σ : State β) (P : PMF (β → Bool)) (C : Finset β) (K : Set (β → Bool)) : Prop where
  table : ∀ w, σ.table w = P.toOuterMeasure {y | y ∈ K ∧ ∀ r : σ.rows, y r = w r}
  only : ∀ y z : β → Bool, (∀ r ∈ C, y r = z r) → y ∈ K → z ∈ K
  fresh : ∀ y ∈ P.support, ∀ r, r ∉ σ.rows → r ∉ C → y r = false
  apart : ∀ r ∈ σ.rows, r ∉ C

theorem prob_congr {α : Type*} (P : PMF α) {A B : Set α} (h : ∀ x ∈ P.support, x ∈ A ↔ x ∈ B) :
    P.toOuterMeasure A = P.toOuterMeasure B :=
  P.toOuterMeasure_apply_eq_of_inter_support_eq (Set.ext fun x =>
    ⟨fun hx => ⟨(h x hx.2).1 hx.1, hx.2⟩, fun hx => ⟨(h x hx.2).2 hx.1, hx.2⟩⟩)

section Proof

variable [DecidableEq β] {σ : State β} {P : PMF (β → Bool)} {C : Finset β} {K : Set (β → Bool)}

theorem Holds.grow (h : Holds σ P C K) {r : β} (h1 : r ∉ σ.rows) (h2 : r ∉ C) : Holds ((Step.grow r).apply σ) P C K where
  table w := by
    simp only [Step.apply]
    split_ifs with hw
    · refine ((P.toOuterMeasure_apply_eq_zero_iff _).2 (Set.disjoint_left.2 fun y hy hA => ?_)).symm
      have := hA.2 ⟨r, mem_insert_self r _⟩
      rw [hw, h.fresh y hy r h1 h2] at this
      cases this
    · rw [h.table]
      refine prob_congr P fun y hy => and_congr_right fun _ => ⟨fun ha s => ?_, fun ha s => ha ⟨s, mem_insert_of_mem s.2⟩⟩
      obtain ⟨s, hs⟩ := s
      rcases mem_insert.1 hs with rfl | hs'
      · rw [h.fresh y hy _ h1 h2]; simpa using hw
      · exact ha ⟨s, hs'⟩
  only := h.only
  fresh y hy s hs := h.fresh y hy s fun h' => hs (mem_insert_of_mem h')
  apart s hs := by
    rcases mem_insert.1 hs with rfl | hs
    · exact h2
    · exact h.apart s hs

theorem Holds.mix (h : Holds σ P C K) {F : Fault β} (hF : ∀ m ∈ F.members, ∀ r, m.1 r = true → r ∈ σ.rows) :
    Holds ((Step.mix F).apply σ) (conv F.law P) C K where
  table w := by
    have none : ∀ m ∈ F.members, ∀ r, r ∉ σ.rows → m.1 r = false := fun m hm r hr => by
      by_contra hc
      exact hr (hF m hm r (by simpa using hc))
    simp only [Step.apply]
    rw [prob_conv_fault, h.table]
    congr 2
    refine List.map_congr_left fun m hm => ?_
    rw [h.table]
    congr 2
    ext y
    refine and_congr ⟨h.only _ _ fun r hr => ?_, h.only _ _ fun r hr => ?_⟩ (forall_congr' fun r => ?_)
    · simp [none m hm r fun h' => h.apart r h' hr]
    · simp [none m hm r fun h' => h.apart r h' hr]
    · exact (by decide : ∀ a b c : Bool, b = (a ^^ c) ↔ (c ^^ b) = a) _ _ _
  only := h.only
  fresh y hy r h1 h2 := by
    rw [conv, PMF.mem_support_bind_iff] at hy
    obtain ⟨x, hx, hy⟩ := hy
    rw [PMF.mem_support_map_iff] at hy
    obtain ⟨z, hz, rfl⟩ := hy
    rw [Fault.law, PMF.mem_support_map_iff] at hx
    obtain ⟨o, _, rfl⟩ := hx
    change (firstFlip (fun i => (F.members.get i).1 r) o ^^ z r) = false
    rw [h.fresh z hz r h1 h2, Bool.xor_false]
    cases o with
    | none => rfl
    | some i =>
      by_contra hc
      exact h1 (hF _ (List.get_mem _ i) r (by simpa [firstFlip] using hc))
  apart := h.apart

theorem Holds.close (h : Holds σ P C K) {r : β} (v : Bool) (hr : r ∈ σ.rows) :
    Holds ((Step.close r v).apply σ) P (insert r C) (K ∩ {y | y r = v}) where
  table w := by
    simp only [Step.apply]
    rw [h.table]
    congr 1
    ext y
    simp only [Set.mem_setOf_eq, Set.mem_inter_iff, and_assoc]
    refine and_congr_right fun _ => ⟨fun ha => ⟨by simpa using ha ⟨r, hr⟩, fun s => ?_⟩, fun ha s => ?_⟩
    · have := ha ⟨s, mem_of_mem_erase s.2⟩
      rwa [dif_neg (ne_of_mem_erase s.2)] at this
    · split_ifs with hs
      · rw [hs]; exact ha.1
      · exact ha.2 ⟨s, mem_erase.2 ⟨hs, s.2⟩⟩
  only y z hyz hy := ⟨h.only y z (fun s hs => hyz s (mem_insert_of_mem hs)) hy.1, by
    rw [Set.mem_setOf_eq, ← hyz r (mem_insert_self r C)]; exact hy.2⟩
  fresh y hy s h1 h2 := h.fresh y hy s
    (fun h' => h1 (mem_erase.2 ⟨fun e => h2 (e ▸ mem_insert_self r C), h'⟩)) fun h' => h2 (mem_insert_of_mem h')
  apart s hs := by
    rw [mem_insert, not_or]
    exact ⟨ne_of_mem_erase hs, h.apart s (mem_of_mem_erase hs)⟩

theorem Holds.run (steps : List (Step β)) {σ : State β} {P : PMF (β → Bool)} {C : Finset β} {K : Set (β → Bool)}
    (h : Holds σ P C K) (ha : Allowed steps σ.rows C) :
    ∃ C', Holds (run steps σ) (conv (law (faultsOf steps)) P) C' (K ∩ {y | ∀ r v, .close r v ∈ steps → y r = v}) := by
  induction steps generalizing σ P C K with
  | nil =>
    refine ⟨C, ?_⟩
    rw [faultsOf, List.filterMap_nil, law, conv_comm, conv_zero]
    simpa [Elimination.run] using h
  | cons s l ih =>
    cases s with
    | grow r =>
      obtain ⟨C', h'⟩ := ih (h.grow ha.1 ha.2.1) ha.2.2
      exact ⟨C', by simpa [Elimination.run, faultsOf] using h'⟩
    | mix F =>
      obtain ⟨C', h'⟩ := ih (h.mix ha.1) ha.2
      rw [← conv_assoc, conv_comm (law _)] at h'
      exact ⟨C', by simpa [Elimination.run, faultsOf, law] using h'⟩
    | close r v =>
      obtain ⟨C', h'⟩ := ih (h.close v ha.1) ha.2
      refine ⟨C', ?_⟩
      have : (K ∩ {y | ∀ r' v', Step.close r' v' ∈ Step.close r v :: l → y r' = v'}) =
          K ∩ {y | y r = v} ∩ {y | ∀ r v, .close r v ∈ l → y r = v} := by
        ext y
        simp only [Set.mem_inter_iff, Set.mem_setOf_eq, List.mem_cons, Step.close.injEq, and_assoc]
        refine and_congr_right fun _ => ⟨fun h => ⟨h r v (.inl ⟨rfl, rfl⟩), fun r v hm => h r v (.inr hm)⟩, ?_⟩
        rintro ⟨h1, h2⟩ r' v' (⟨rfl, rfl⟩ | hm)
        exacts [h1, h2 r' v' hm]
      rw [this]
      simpa [Elimination.run, faultsOf] using h'

end Proof

/-- **The table is right.** After any allowed steps, the number of the pattern `w` is the probability that every row that was closed
has the value with which it was closed, and that the open rows have the pattern `w`. Here every fault of the calculation happens
independently of the others, with its own probability. (This holds at every time, because the steps so far are a calculation,
too.) -/
theorem table_law [DecidableEq β] (steps : List (Step β)) (h : Allowed steps ∅ ∅) (w : (run steps).rows → Bool) :
    (run steps).table w = (law (faultsOf steps)).toOuterMeasure
      {y | (∀ r v, .close r v ∈ steps → y r = v) ∧ ∀ r : (run steps).rows, y r = w r} := by
  have h0 : Holds (start : State β) (PMF.pure fun _ => false) ∅ Set.univ := by
    refine ⟨fun w => ?_, by simp, fun y hy r _ _ => ?_, by simp [start]⟩
    · rw [PMF.toOuterMeasure_pure_apply, if_pos ⟨trivial, fun r => absurd r.2 (notMem_empty _)⟩]; rfl
    · rw [PMF.mem_support_pure_iff] at hy; rw [hy]
  obtain ⟨C, h'⟩ := h0.run steps h
  rw [h'.table, conv_zero, Set.univ_inter]
  rfl

/-! ### The faults of a fault table -/

theorem prob_fault (F : Fault β) (A : Set (β → Bool)) :
    F.law.toOuterMeasure A = F.rest * (PMF.pure fun _ => false).toOuterMeasure A +
      (F.members.map fun m => m.2 * (PMF.pure m.1).toOuterMeasure A).sum := by
  have := prob_bind_fault F PMF.pure A
  rwa [PMF.bind_pure] at this

theorem rest_add (F : Fault β) : (F.rest : ℝ≥0∞) + (F.members.map fun m => (m.2 : ℝ≥0∞)).sum = 1 := by
  have := prob_fault F Set.univ
  simpa [PMF.toOuterMeasure_pure_apply, (PMF.toOuterMeasure_apply_eq_one_iff _ _).2 (Set.subset_univ _)] using this.symm

theorem sum_filter_finRange {M : Type*} [AddCommMonoid M] {n : ℕ} (p : Fin n → Prop) [DecidablePred p] (f : Fin n → M) :
    (((List.finRange n).filter fun c => p c).map f).sum = ∑ c with p c, f c := by
  rw [← List.sum_toFinset f ((List.nodup_finRange n).filter _), List.toFinset_filter, List.toFinset_finRange]
  simp

theorem prod_filter_finRange {M : Type*} [CommMonoid M] {n : ℕ} (p : Fin n → Prop) [DecidablePred p] (f : Fin n → M) :
    (((List.finRange n).filter fun c => p c).map f).prod = ∏ c with p c, f c := by
  rw [← List.prod_toFinset f ((List.nodup_finRange n).filter _), List.toFinset_filter, List.toFinset_finRange]
  simp

section Table

variable {C G K : ℕ}

/-- The probability that the first event of group `g` is column `c`: `(1 - exp (-Λ)) · rate c / Λ`, where `Λ` is the sum of the
rates in the group. -/
noncomputable def _root_.ScalerProb.FaultTable.chance (T : FaultTable C G β) (g : Fin (G + 1)) (c : Fin C) : ℝ≥0 :=
  (1 - Real.exp (-(∑ c, T.rateOf g c : ℝ≥0))).toNNReal * (T.rateOf g c / ∑ c, T.rateOf g c)

/-- The columns of an exclusive group, as faults that exclude each other. -/
noncomputable def _root_.ScalerProb.FaultTable.groupFault (T : FaultTable C G β) (g : Fin (G + 1)) : Fault β where
  members := ((List.finRange C).filter fun c => T.group c = g).map fun c => (T.flips c, T.chance g c)
  le_one := by
    rw [List.map_map, sum_filter_finRange (fun c => T.group c = g)]
    refine (sum_le_univ_sum_of_nonneg fun _ => zero_le _).trans ?_
    simp only [Function.comp_apply, FaultTable.chance]
    rw [← mul_sum, ← sum_div]
    refine mul_le_one' ?_ (div_self_le_one _)
    rw [Real.toNNReal_le_one]
    linarith [Real.exp_pos (-(∑ c, T.rateOf g c : ℝ≥0))]

/-- The faults of a fault table: a column without a group happens with probability `(1 - exp (-2 rate)) / 2`, of every group at most
one column happens (`chance`), and a coin happens with probability 1/2. (If all rates are multiplied by a noise scale, take the
table with these rates.) -/
noncomputable def _root_.ScalerProb.FaultTable.faults (T : FaultTable C G β) (coin : Fin K → β → Bool) : List (Fault β) :=
  (((List.finRange C).filter fun c => T.group c = 0).map fun c =>
      .single (T.flips c) (flipProb (T.rate c)) (flipProb_le_one _)) ++
    ((List.finRange G).map fun g => T.groupFault g.succ) ++
    (List.finRange K).map fun k => .single (coin k) (1 / 2) (by norm_num)

theorem chance_eq (T : FaultTable C G β) (g : Fin (G + 1)) (c : Fin C) :
    (T.chance g c : ℝ≥0∞) = (events (T.rateOf g)).map List.head? (some c) := by
  rw [events_head_some, FaultTable.chance, ENNReal.coe_mul]
  by_cases h : ∑ c, T.rateOf g c = 0
  · simp [h]
  · rw [ENNReal.coe_div h]; rfl

/-- A group flips what its first event flips. -/
theorem law_groupFault (T : FaultTable C G β) (g : Fin (G + 1)) :
    (T.groupFault g).law = ((events (T.rateOf g)).map List.head?).map fun o b => firstFlip (fun c => T.flips c b) o := by
  have other : ∀ c, T.group c ≠ g → (T.chance g c : ℝ≥0∞) = 0 := fun c hc => by
    simp [FaultTable.chance, FaultTable.rateOf, hc]
  have members : ∀ f : (β → Bool) → ℝ≥0∞, ((T.groupFault g).members.map fun m => m.2 * f m.1).sum =
      ∑ c, (events (T.rateOf g)).map List.head? (some c) * f (T.flips c) := fun f => by
    rw [FaultTable.groupFault, List.map_map, sum_filter_finRange (fun c => T.group c = g), sum_filter]
    refine sum_congr rfl fun c _ => ?_
    rw [← chance_eq]
    split_ifs with hc
    · rfl
    · rw [other c hc, zero_mul]
  have rest : ((T.groupFault g).rest : ℝ≥0∞) = (events (T.rateOf g)).map List.head? none := by
    have h1 := rest_add (T.groupFault g)
    have h2 := ((events (T.rateOf g)).map List.head?).tsum_coe
    rw [tsum_fintype, Fintype.sum_option] at h2
    have h3 := members fun _ => 1
    simp only [mul_one] at h3
    rw [h3] at h1
    refine (ENNReal.add_left_inj (ne_top_of_le_ne_top ENNReal.one_ne_top ?_)).1 (h1.trans h2.symm)
    exact h2 ▸ le_add_self
  refine PMF.toOuterMeasure_injective (MeasureTheory.OuterMeasure.ext fun A => ?_)
  rw [prob_fault, members fun m => (PMF.pure m).toOuterMeasure A, rest,
    ← PMF.bind_pure_comp (fun o b => firstFlip (fun c => T.flips c b) o), PMF.toOuterMeasure_bind_apply, tsum_fintype,
    Fintype.sum_option]
  rfl

theorem char_fault [Fintype β] [DecidableEq β] (F : Fault β) (a : β → Bool) :
    char F.law a = F.rest + (F.members.map fun m => (m.2 : ℝ) * chi a m.1).sum := by
  rw [char, Fault.law, sum_map _ _ (chi a), Fintype.sum_option]
  have h : (F.members.map fun m => (m.2 : ℝ) * chi a m.1).sum =
      ∑ i : Fin F.members.length, ((F.members.get i).2 : ℝ) * chi a (F.members.get i).1 := by
    rw [← List.sum_ofFn]
    congr 1
    exact (List.ext_get (by simp) (by simp)).symm
  rw [h]
  congr 1
  simp [firstFlip]

theorem char_single [Fintype β] [DecidableEq β] (m : β → Bool) (p : ℝ≥0) (h : p ≤ 1) (a : β → Bool) :
    char (Fault.single m p h).law a = 1 - p + p * chi a m := by
  rw [char_fault]
  simp [Fault.single, Fault.rest, NNReal.coe_sub h]

theorem char_law [Fintype β] [DecidableEq β] (l : List (Fault β)) (a : β → Bool) :
    char (law l) a = (l.map fun F => char F.law a).prod := by
  induction l with
  | nil => simp [law, char_pure]
  | cons F l ih => rw [law, char_conv, ih, List.map_cons, List.prod_cons]

theorem law_perm {l l' : List (Fault β)} (h : l.Perm l') : law l = law l' := by
  induction h with
  | nil => rfl
  | cons F _ ih => rw [law, law, ih]
  | swap F F' l => rw [law, law, law, law, ← conv_assoc, ← conv_assoc, conv_comm F'.law]
  | trans _ _ h1 h2 => rw [h1, h2]

/-- The same law, written with one independent draw for every fault. -/
theorem law_eq_indep [Fintype β] [DecidableEq β] (l : List (Fault β)) :
    law l = (indep fun i : Fin l.length => (l.get i).law).map fun y b => xorAll fun i => y i b := by
  refine char_injective fun a => ?_
  rw [char_law, char_xorAll, ← List.prod_ofFn]
  congr 1
  exact (List.ext_get (by simp) (by simp)).symm

/-- **The faults of a fault table**, each added once and independently, flip the outputs with the law that `faults.hpp` gives to the
table and its coins. -/
theorem law_faults [Fintype β] [DecidableEq β] (T : FaultTable C G β) (coin : Fin K → β → Bool) :
    law (T.faults coin) = conv T.law (coins coin) := by
  refine char_injective fun a => ?_
  have groups : char T.groupLaw a = ∏ g : Fin G, char (T.groupFault g.succ).law a := by
    simp only [law_groupFault]
    rw [← char_xorAll, ← indep_map (fun g : Fin G => (events (T.rateOf g.succ)).map List.head?)
      fun _ o b => firstFlip (fun c => T.flips c b) o, PMF.map_comp]
    rfl
  have uniform : ∀ b, (PMF.uniformOfFintype Bool b).toReal = 1 / 2 := fun b => by simp
  rw [char_law, FaultTable.faults, FaultTable.law, char_conv, char_conv, groups, coins, char_noise_eq_prod, char_noise_eq_prod]
  simp only [List.map_append, List.prod_append, List.map_map, Function.comp_def, char_single, uniform]
  congr 1
  · congr 1
    rw [prod_filter_finRange (fun c => T.group c = 0), prod_filter]
    refine prod_congr rfl fun c _ => ?_
    rw [FaultTable.rateOf]
    split_ifs with hc
    · rw [flipLaw, PMF.bernoulli_apply, PMF.bernoulli_apply, cond_false, cond_true, ENNReal.coe_toReal, ENNReal.coe_toReal,
        NNReal.coe_sub (flipProb_le_one _), NNReal.coe_one]
    · simp [toReal_flipLaw]
  · rw [← List.prod_ofFn, List.ofFn_eq_map]
    congr 2
    funext k
    push_cast
    ring

end Table

/-! ### Sums of outputs -/

/-- The rows that belong to the outputs `z`, if row `r` is the XOR of the outputs `b` with `m r b`. -/
def sums [Fintype β] (m : ρ → β → Bool) (z : β → Bool) (r : ρ) : Bool := xorAll fun b => m r b && z b

section Sums

variable [Fintype β]

theorem sums_xor (m : ρ → β → Bool) (x y : β → Bool) :
    sums m (fun b => x b ^^ y b) = fun r => sums m x r ^^ sums m y r := by
  funext r
  apply sgn_injective
  simp only [sums, sgn_xor, sgn_xorAll, Bool.and_xor_distrib_left, prod_mul_distrib]

theorem sums_zero (m : ρ → β → Bool) : sums m (fun _ => false) = fun _ => false := by
  funext r; simp [sums, xorAll]

theorem sums_congr {m : ρ → β → Bool} {x y : β → Bool} {r : ρ} (h : ∀ b, m r b = true → x b = y b) :
    sums m x r = sums m y r := by
  unfold sums
  congr 1
  funext b
  cases hb : m r b
  · rfl
  · rw [h b hb]

/-- A fault that flips outputs, as a fault that flips rows. -/
def Fault.through (row : ρ → β → Bool) (F : Fault β) : Fault ρ :=
  ⟨F.members.map fun m => (sums row m.1, m.2), by rw [List.map_map]; exact F.le_one⟩

theorem law_through (row : ρ → β → Bool) (F : Fault β) : (F.through row).law = F.law.map (sums row) := by
  refine PMF.toOuterMeasure_injective (MeasureTheory.OuterMeasure.ext fun A => ?_)
  rw [prob_fault, prob_map, prob_fault, ← sums_zero row]
  simp only [← prob_map, PMF.pure_map]
  congr 1
  · congr 2
    rw [Fault.rest, Fault.rest, Fault.through, List.map_map]; rfl
  · rw [Fault.through, List.map_map]; rfl

theorem law_map_through (row : ρ → β → Bool) (l : List (Fault β)) :
    law (l.map (.through row)) = (law l).map (sums row) := by
  induction l with
  | nil => rw [List.map_nil, law, law, PMF.pure_map, sums_zero]
  | cons F l ih =>
    rw [List.map_cons, law, law, ih, law_through]
    simp only [conv, PMF.map_bind, PMF.bind_map, PMF.map_comp, Function.comp_def, sums_xor]

/-- The rows can be the outputs themselves. -/
theorem sums_self [DecidableEq β] (z : β → Bool) : sums (fun r b => decide (r = b)) z = z := by
  funext r
  apply sgn_injective
  rw [sums, sgn_xorAll, prod_eq_single r (fun b _ hb => by simp [hb.symm]) (by simp)]
  simp

theorem through_self [DecidableEq β] (F : Fault β) : F.through (fun r b => decide (r = b)) = F := by
  simp [Fault.through, sums_self]

end Sums

/-- The probability of an event is a sum over patterns. -/
theorem sum_patterns {α γ : Type*} [Fintype γ] (P : PMF α) (K : Set α) (pattern : α → γ) (g : γ → Bool) :
    ∑ w with g w, P.toOuterMeasure {x | x ∈ K ∧ pattern x = w} = P.toOuterMeasure {x | x ∈ K ∧ g (pattern x)} := by
  classical
  simp only [PMF.toOuterMeasure_apply]
  refine (Summable.tsum_finsetSum fun _ _ => ENNReal.summable).symm.trans (tsum_congr fun x => ?_)
  simp only [Set.indicator_apply, Set.mem_setOf_eq]
  by_cases hx : x ∈ K
  · simp only [hx, true_and, sum_ite_eq, mem_filter, mem_univ]
  · simp [hx]

/-! ### From the table to the logical error rate -/

section Plan

variable [Fintype β] [Fintype ρ] [DecidableEq ρ] {C G K : ℕ}

/-- **What the program has to calculate, and how.** The fault table `T`, the coins and the constant flips give the outputs of a
shot. A shot is discarded unless each output `b` with `discard b` has the value `right b`. (For detectors this is 0. An observable
can discard shots, too.) The calculation `steps` works with rows: row `r` is the XOR of the outputs `b` with `row r b`. -/
structure Plan (T : FaultTable C G β) (coin : Fin K → β → Bool) (constant discard right : β → Bool) (steps : List (Step ρ))
    (row : ρ → β → Bool) (back : β → ρ → Bool) : Prop where
  /-- A fault flips only rows that are open, and no row is opened twice. -/
  allowed : Allowed steps ∅ ∅
  /-- Every fault of the table is added once. The order does not matter. -/
  faults : (faultsOf steps).Perm ((T.faults coin).map (.through row))
  /-- The change from outputs to rows can be undone: output `b` is the XOR of the rows `r` with `back b r`. -/
  inverse : ∀ z, sums back (sums row z) = z
  /-- Only sums of outputs that discard are closed, with the value that they have in a shot that is kept. (The faults have to flip
  the constant flips back.) -/
  closed : ∀ r v, .close r v ∈ steps → (∀ b, row r b = true → discard b = true) ∧
    v = sums row (fun b => right b ^^ constant b) r
  /-- Every output that discards is a sum of rows that are closed. -/
  discards : ∀ b, discard b = true → ∀ r, back b r = true → ∃ v, .close r v ∈ steps
  /-- All other rows that are needed are open at the end. -/
  others : ∀ b r, back b r = true → r ∉ (run steps).rows → ∃ v, .close r v ∈ steps

/-- The outputs of a shot that is kept, from the pattern `w` of the rows that stay: put in the values of the closed rows, change
back from rows to outputs, and add the constant flips. -/
def outputsAt (constant right : β → Bool) (row : ρ → β → Bool) (back : β → ρ → Bool) {S : Finset ρ} (w : S → Bool) (b : β) :
    Bool :=
  sums back (fun r => if h : r ∈ S then w ⟨r, h⟩ else sums row (fun b => right b ^^ constant b) r) b ^^ constant b

variable {T : FaultTable C G β} {coin : Fin K → β → Bool} {constant discard right : β → Bool} {steps : List (Step ρ)}
  {row : ρ → β → Bool} {back : β → ρ → Bool}

/-- The probability that a shot is kept and has a property `A` is the sum of the table over the patterns of outputs with this
property. -/
theorem Plan.prob [DecidableEq β] (plan : Plan T coin constant discard right steps row back) (A : (β → Bool) → Bool) :
    (T.shot coin constant).toOuterMeasure {z | (∀ b, discard b = true → z b = right b) ∧ A z = true} =
      ∑ w with A (outputsAt constant right row back w), (run steps).table w := by
  have shot : T.shot coin constant = (law (T.faults coin)).map fun x b => x b ^^ constant b := by
    rw [FaultTable.shot, ← conv_assoc, ← law_faults, conv_pure]
  have rows : law (faultsOf steps) = (law (T.faults coin)).map (sums row) := by
    rw [law_perm plan.faults, law_map_through]
  -- the closed rows have their values exactly if the outputs that discard have theirs
  have kept : ∀ x : β → Bool, (∀ r v, .close r v ∈ steps → sums row x r = v) ↔
      ∀ b, discard b = true → (x b ^^ constant b) = right b := fun x => by
    refine ⟨fun h b hb => ?_, fun h r v hr => ?_⟩
    · have : x b = (right b ^^ constant b) := by
        rw [← congrFun (plan.inverse x) b, ← congrFun (plan.inverse fun b => right b ^^ constant b) b]
        refine sums_congr fun r hr => ?_
        obtain ⟨v, hv⟩ := plan.discards b hb r hr
        rw [h r v hv, (plan.closed r v hv).2]
      rw [this, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
    · rw [(plan.closed r v hr).2]
      refine sums_congr fun b hb => ?_
      rw [← h b ((plan.closed r v hr).1 b hb), Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
  -- then the outputs follow from the rows that stay
  have outputs : ∀ x : β → Bool, (∀ r v, .close r v ∈ steps → sums row x r = v) →
      outputsAt constant right row back (fun r : (run steps).rows => sums row x r) = fun b => x b ^^ constant b := fun x h => by
    funext b
    rw [outputsAt]
    congr 1
    refine Eq.trans (sums_congr fun r hr => ?_) (congrFun (plan.inverse x) b)
    split_ifs with hs
    · rfl
    · obtain ⟨v, hv⟩ := plan.others b r hr hs
      rw [h r v hv, (plan.closed r v hv).2]
  simp only [table_law steps plan.allowed, rows, prob_map]
  rw [shot, prob_map]
  refine Eq.trans ?_ (sum_patterns (law (T.faults coin)) {x | ∀ r v, .close r v ∈ steps → sums row x r = v}
    (fun x (r : (run steps).rows) => sums row x r) fun w => A (outputsAt constant right row back w)).symm |>.trans ?_
  · congr 1
    ext x
    simp only [Set.preimage_setOf_eq, Set.mem_setOf_eq]
    rw [kept]
    refine and_congr_right fun h => ?_
    rw [outputs x ((kept x).2 h)]
  · refine sum_congr rfl fun w _ => ?_
    congr 1
    ext x
    simp only [Set.preimage_setOf_eq, Set.mem_setOf_eq, funext_iff]

/-- **The logical error rate after post-selection.** A shot is kept if all outputs that discard are right, and if it passes a
further test `keeps`. (Take `fun _ => true` if there is none.) `fails` says for which outputs a shot counts as a failure, for
example if the decoder does not find the observables from the other detectors. Both may be any functions. Then

* the share of the shots that are kept is the sum of the final table over all patterns that are kept, and
* the logical error rate, that is the share of failures among the shots that are kept, is the sum over the patterns that fail,
  divided by the sum over all patterns that are kept.

(If no shot is kept, then the quotient is 0 / 0, which is 0 in Lean and "not a number" in the program.) -/
theorem Plan.postselected [DecidableEq β] (plan : Plan T coin constant discard right steps row back)
    (keeps fails : (β → Bool) → Bool) :
    let P := T.shot coin constant
    let read := outputsAt (S := (run steps).rows) constant right row back
    let kept := {z | (∀ b, discard b = true → z b = right b) ∧ keeps z = true}
    P.toOuterMeasure kept = ∑ w with keeps (read w), (run steps).table w ∧
    P.toOuterMeasure (kept ∩ {z | fails z = true}) / P.toOuterMeasure kept =
      (∑ w with keeps (read w) && fails (read w), (run steps).table w) / ∑ w with keeps (read w), (run steps).table w := by
  intro P read kept
  have h1 := plan.prob keeps
  have h2 := plan.prob fun z => keeps z && fails z
  refine ⟨h1, ?_⟩
  rw [← h1, ← h2]
  congr 2
  ext z
  simp only [kept, Set.mem_inter_iff, Set.mem_setOf_eq, Bool.and_eq_true, and_assoc]

/-- Two fault tables have the same law if every set of outputs has the same total rate in every group, and if their coins have the
same law (`coins_span`). So columns that flip the same outputs can be merged. -/
theorem shot_congr [DecidableEq β] {C' K' : ℕ} (T : FaultTable C G β) (T' : FaultTable C' G β) {coin : Fin K → β → Bool}
    {coin' : Fin K' → β → Bool} (total : ∀ g s, (g = 0 → s ≠ fun _ => false) → T.total g s = T'.total g s)
    (span : coins coin = coins coin') (constant : β → Bool) : T.shot coin constant = T'.shot coin' constant := by
  rw [FaultTable.shot, FaultTable.shot, FaultTable.law, FaultTable.law, span,
    FaultTable.groupLaw_congr _ _ fun g hg s => total g s fun h => absurd h hg]
  congr 2
  exact noise_merge _ _ _ _ fun s hs => by rw [FaultTable.sum_rateOf, FaultTable.sum_rateOf]; exact total 0 s fun _ => hs

/-- **From quantum mechanics to the logical error rate after post-selection.** Quantum mechanics (state vectors, Born's
rule), averaged over the random faults, predicts the law `Q` for the outputs of a noisy circuit, first the detectors and then
the observables. Let the fault table `T` describe the circuit (`circuit_law`).

* Outputs that nobody looks at can be left out: `seen` are the others, and `T'` is a table for them. (Drop the outputs with
  `FaultTable.shot_at`, and merge the columns that now flip the same with `shot_congr`.)
* As in Stim, detectors and observables are compared with those of a noiseless reference sample `o`: `flips y i` says whether they
  differ.
* A shot is discarded unless every output `i` with `discard i` has `flips y i = right i`, which is 0 for detectors, and unless it
  passes the test `keeps`.

Let `steps` be a plan for `T'`. Then its final table gives exactly the share of the shots that are kept, and the logical error rate
among them, for every decoder (`fails`). -/
theorem quantum_to_postselected [DecidableEq β] {D C' G' K' : ℕ} {T : FaultTable C G (Fin D)} {coin : Fin K → Fin D → Bool}
    {constant : Fin D → Bool} {o : ℕ → Bool} {n : ℕ} {c : List Op} {μ : PMF (Fin (faults c) → Bool)} {Q : PMF (Fin D → Bool)}
    (h : Describes T coin constant id o n c μ) (hQ : ∀ y, (Q y).toReal = quantum n D c μ y)
    {seen : β → Fin D} {T' : FaultTable C' G' β} {coin' : Fin K' → β → Bool} {constant' : β → Bool}
    (same : T'.shot coin' constant' = (T.shot coin constant).map fun x i => x (seen i))
    (plan : Plan T' coin' constant' discard right steps row back) (keeps fails : (β → Bool) → Bool) :
    let flips := fun (y : Fin D → Bool) (i : β) => y (seen i) ^^ o (seen i)
    let read := outputsAt (S := (run steps).rows) constant' right row back
    let kept := {y | (∀ i, discard i = true → flips y i = right i) ∧ keeps (flips y) = true}
    Q.toOuterMeasure kept = ∑ w with keeps (read w), (run steps).table w ∧
    Q.toOuterMeasure (kept ∩ {y | fails (flips y) = true}) / Q.toOuterMeasure kept =
      (∑ w with keeps (read w) && fails (read w), (run steps).table w) / ∑ w with keeps (read w), (run steps).table w := by
  intro flips read kept
  have twice : ∀ z, flips (outputsOf id o z) = fun i => z (seen i) := fun z => by funext i; simp [flips, outputsOf]
  have := plan.postselected keeps fails
  simp only [same, prob_map, Set.preimage_inter, Set.preimage_setOf_eq] at this
  rw [← h.law hQ, prob_map, prob_map]
  simpa only [kept, Set.preimage_inter, Set.preimage_setOf_eq, twice] using this

end Plan

/-! ### Examples -/

section Example

/-- `R 0`, `X_ERROR(p₀) 0`, `M 0`, `DETECTOR rec[-1]`, `X_ERROR(p₁) 0`, `M 0`, `OBSERVABLE_INCLUDE(0) rec[-1]`. -/
def twice : List Op := [.reset ⟨0, false, true⟩, .error [⟨0, true, false⟩], .measure false [⟨0, false, true⟩], .detector [1],
  .error [⟨0, true, false⟩], .measure false [⟨0, false, true⟩], .observable 0 [1] []]

/-- Both errors flip the observable (output 1), and the first one also flips the detector (output 0). -/
def flipped (c i : Fin 2) : Bool := c = 0 || i = 1

theorem flipped_eq (f : Fin (faults twice)) (i : Fin 2) : symptoms twice f i = flipped f i := by
  have h : ∀ (f i : Fin 2), symptoms twice f i = flipped f i := by decide +kernel
  exact h f i

/-- Each error is a channel of its own. -/
def place : Fin (faults twice) ≃ (Fin 2 ⊕ Fin 0) × Unit where
  toFun f := (.inl f, ())
  invFun a := a.1.elim id Fin.elim0
  left_inv _ := rfl
  right_inv | (.inl _, _) => rfl

/-- The errors happen independently, with the probabilities `flipProb (rate 0)` and `flipProb (rate 1)`. -/
noncomputable def errors (rate : Fin 2 → ℝ≥0) : PMF (Fin (faults twice) → Bool) :=
  faultLaw place fun j => indep fun _ => flipLaw (j.elim rate Fin.elim0)

/-- Its fault table. -/
def twiceTable (rate : Fin 2 → ℝ≥0) : FaultTable 2 0 (Fin 2) := ⟨rate, fun _ => 0, flipped⟩

/-- The table describes the circuit, by `circuit_law`. -/
theorem describes (rate : Fin 2 → ℝ≥0) {o : ℕ → Bool} (ho : Possible 1 (ideal twice) o) :
    Describes (K := 0) (twiceTable rate) Fin.elim0 (fun _ => false) id o 1 twice (errors rate) := by
  intro y
  refine circuit_law (cert := (ideal twice).map .op) (by decide +kernel) rfl (by decide +kernel) ho
    (rate := fun j s => if s = flipped j then rate j else 0) (channelCoin := fun _ => (Fin.elim0 : Fin 0 → Fin 2 → Bool))
    (always := fun _ _ => false) ⟨fun j => ?_, fun s hs => ?_, fun g => g.elim0⟩ _
    (coins_span _ _ (fun k => k.elim0) fun k => k.elim (fun k => k.elim0) fun a => a.2.elim0) _ (by simp [xorAll]) y
  · have h : channelLaw place (fun j => indep fun _ => flipLaw (j.elim rate Fin.elim0)) (fun f (i : Fin 2) => symptoms twice f i)
        (.inl j) = noise (fun _ : Unit => flipLaw (rate j)) fun _ => flipped j := by
      simp only [flipped_eq]; rfl
    rw [h, noise_merge _ _ (fun s : Fin 2 → Bool => if s = flipped j then rate j else 0) (fun s => s) fun s _ => by
      by_cases hs : flipped j = s
      · simp [hs, filter_eq']
      · simp [hs, filter_eq']]
    exact char_injective fun a => by simp [char_conv, char_coins, char_pure]
  · simp [FaultTable.total, FaultTable.at, twiceTable, sum_filter, eq_comm]

/-- Row 0 is the detector, and row 1 is the XOR of the detector and the observable. -/
def row (r i : Fin 2) : Bool := i ≤ r

/-- With these rows, only one is open at any time: the first error flips row 0, the second one row 1. -/
noncomputable def calculation (rate : Fin 2 → ℝ≥0) : List (Step (Fin 2)) :=
  [.grow 0, .mix (.single (fun r => r = 0) (flipProb (rate 0)) (flipProb_le_one _)), .close 0 false,
    .grow 1, .mix (.single (fun r => r = 1) (flipProb (rate 1)) (flipProb_le_one _))]

theorem rows_eq (rate : Fin 2 → ℝ≥0) : (run (calculation rate)).rows = {1} := by
  simp [run, calculation, Step.apply, start]

/-- The conditions of a plan hold. -/
theorem plan (rate : Fin 2 → ℝ≥0) : Plan (K := 0) (twiceTable rate) Fin.elim0 (fun _ => false) (fun i => i = 0)
    (fun _ => false) (calculation rate) row (fun i r => r ≤ i) where
  allowed := by simp [Allowed, calculation, Fault.single]
  faults := by
    have h : ∀ c : Fin 2, sums row (flipped c) = fun r => decide (r = c) := by decide
    have : (((twiceTable rate).faults (K := 0) Fin.elim0).map (.through row)) = faultsOf (calculation rate) := by
      have h0 : ∀ c : Fin 2, ((Fault.single (flipped c) (flipProb (rate c)) (flipProb_le_one _)).through row) =
          Fault.single (fun r => decide (r = c)) (flipProb (rate c)) (flipProb_le_one _) := fun c => by
        rw [← h c]; rfl
      simp [FaultTable.faults, twiceTable, List.finRange_succ, h0, faultsOf, calculation]
    rw [this]
  inverse := by decide
  closed r v h := by
    obtain ⟨rfl, rfl⟩ : r = 0 ∧ v = false := by simpa [calculation] using h
    decide
  discards i hi r hr := by
    obtain rfl : i = 0 := by simpa using hi
    obtain rfl : r = 0 := by simpa using hr
    exact ⟨false, by simp [calculation]⟩
  others i r _ hr := by
    rw [rows_eq] at hr
    obtain rfl : r = 0 := by revert i r; decide
    exact ⟨false, by simp [calculation]⟩

theorem table_value (rate : Fin 2 → ℝ≥0) (w : (run (calculation rate)).rows → Bool) :
    (run (calculation rate)).table w = (1 - flipProb (rate 0) : ℝ≥0) *
      if w ⟨1, by simp [rows_eq]⟩ then (flipProb (rate 1) : ℝ≥0∞) else (1 - flipProb (rate 1) : ℝ≥0) := by
  simp only [run, calculation, List.foldl_cons, List.foldl_nil, mix_single]
  simp only [Step.apply, start]
  obtain ⟨b, hb⟩ : ∃ b, b = w ⟨1, by simp [rows_eq]⟩ := ⟨_, rfl⟩
  have hb' : ∀ h, w (⟨1, h⟩ : {x : Fin 2 // x ∈ insert 1 ((insert 0 ∅ : Finset (Fin 2)).erase 0)}) = b := fun _ => hb.symm
  simp only [hb']
  cases b <;> simp [Fault.single, Fault.rest, mul_comm]

theorem sum_one {S : Finset (Fin 2)} (h : S = {1}) (F : Bool → ℝ≥0∞) :
    ∑ w : S → Bool, F (w ⟨1, by simp [h]⟩) = F false + F true := by
  subst h
  haveI : Unique ({1} : Finset (Fin 2)) := ⟨⟨⟨1, by simp⟩⟩, fun x => Subtype.ext (mem_singleton.1 x.2)⟩
  rw [← (Equiv.funUnique _ Bool).symm.sum_comp, Fintype.sum_bool, add_comm]; rfl

theorem read_one {S : Finset (Fin 2)} (h : S = {1}) (w : S → Bool) :
    outputsAt (fun _ => false) (fun _ => false) row (fun i r => r ≤ i) w 1 = w ⟨1, by simp [h]⟩ := by
  have h2 : ∀ f : Fin 2 → Bool, sums (fun i r : Fin 2 => decide (r ≤ i)) f 1 = (f 0 ^^ f 1) := by decide
  subst h
  simp [outputsAt, h2, sums_zero]

/-- A shot is kept if the first error does not happen. Then only the second one can make it fail. -/
example (rate : Fin 2 → ℝ≥0) {o : ℕ → Bool} (ho : Possible 1 (ideal twice) o) {Q : PMF (Fin 2 → Bool)}
    (hQ : ∀ y, (Q y).toReal = quantum 1 2 twice (errors rate) y) :
    let kept := {y | (y 0 ^^ o 0) = false}
    Q.toOuterMeasure kept = (1 - flipProb (rate 0) : ℝ≥0) ∧
      Q.toOuterMeasure (kept ∩ {y | (y 1 ^^ o 1) = true}) / Q.toOuterMeasure kept = flipProb (rate 1) := by
  intro kept
  have h := quantum_to_postselected (describes rate ho) hQ (seen := id) (PMF.map_id _).symm (plan rate) (fun _ => true) fun x => x 1
  have hk : kept = {y : Fin 2 → Bool | (∀ i, decide (i = 0) = true → (y i ^^ o i) = false) ∧ True} := by
    ext y; simp [kept]
  have hp : (1 - flipProb (rate 0) : ℝ≥0) ≠ 0 := by
    have : flipProb (rate 0) < 1 := by
      rw [← NNReal.coe_lt_coe]
      have := Real.exp_pos (-2 * rate 0)
      simp only [flipProb, NNReal.coe_mk, NNReal.coe_one]
      linarith
    exact (tsub_pos_of_lt this).ne'
  have hs : (flipProb (rate 1) : ℝ≥0∞) + (1 - flipProb (rate 1) : ℝ≥0) = 1 := by
    rw [← ENNReal.coe_add, add_tsub_cancel_of_le (flipProb_le_one _), ENNReal.coe_one]
  simp only [read_one (rows_eq rate), table_value, sum_filter, Bool.true_and, if_true] at h
  rw [sum_one (rows_eq rate) fun b => (1 - flipProb (rate 0) : ℝ≥0) *
      if b then (flipProb (rate 1) : ℝ≥0∞) else (1 - flipProb (rate 1) : ℝ≥0),
    sum_one (rows_eq rate) fun b => if b then (1 - flipProb (rate 0) : ℝ≥0) *
      (if b then (flipProb (rate 1) : ℝ≥0∞) else (1 - flipProb (rate 1) : ℝ≥0)) else 0] at h
  simp only [if_true, Bool.false_eq_true, if_false, zero_add, ← mul_add, add_comm ((1 - flipProb (rate 1) : ℝ≥0) : ℝ≥0∞), hs,
    mul_one] at h
  rw [hk]
  refine ⟨h.1, h.2.trans ?_⟩
  rw [mul_comm, ENNReal.mul_div_cancel_right (by exact_mod_cast hp) ENNReal.coe_ne_top]

/-- Two columns that exclude each other: the first flips output 0, the second both outputs. -/
def groupTable (rate : Fin 2 → ℝ≥0) : FaultTable 2 1 (Fin 2) := ⟨rate, fun _ => 1, fun c i => i ≤ c⟩

/-- A plan with an exclusive group, a coin that flips output 1, constant flips, and the outputs themselves as rows. -/
example (rate : Fin 2 → ℝ≥0) :
    Plan (groupTable rate) (fun (_ : Fin 1) i => i = 1) (fun _ => true) (fun i => i = 0) (fun _ => false)
      [.grow 0, .grow 1, .mix ((groupTable rate).groupFault 1), .close 0 true,
        .mix (.single (fun i => i = 1) (1 / 2) (by norm_num))]
      (fun r i => r = i) (fun i r => i = r) where
  allowed := by
    have all : ∀ r : Fin 2, r ∈ (insert 1 (insert 0 ∅) : Finset (Fin 2)) := by decide
    exact ⟨by simp, by simp, by simp, by simp, fun _ _ r _ => all r, by simp, by simp [Fault.single], trivial⟩
  faults := by
    simp [FaultTable.faults, groupTable, List.finRange_succ, faultsOf, through_self]
  inverse z := by rw [sums_self, sums_self]
  closed r v h := by
    obtain ⟨rfl, rfl⟩ : r = 0 ∧ v = true := by simpa using h
    decide
  discards i hi r hr := by
    obtain rfl : i = 0 := by simpa using hi
    obtain rfl : 0 = r := by simpa using hr
    exact ⟨true, by simp⟩
  others i r _ hr := by
    obtain rfl | rfl := (by decide : ∀ r : Fin 2, r = 0 ∨ r = 1) r
    · exact ⟨true, by simp⟩
    · simp [run, Step.apply, start] at hr

end Example

end ScalerProb.Elimination
