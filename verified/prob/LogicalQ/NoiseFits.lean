import LogicalQ.NoiseLaw
import LogicalQ.NoiseCases
import LogicalQ.NoiseStim
/-!
# The check that a circuit has the noise of a model

`Model.fits` is a computation with the text of the model and the lines of the circuit: it finds the rule for every place, and compares the sources of
errors one by one.  `fits_right` says that the noise is right for all values of the parameters, if this computation ends with `true`.

This page does not have to be read: Lean checks it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb
open scoped ENNReal

/-! ## Sums of independent errors -/

section Total
variable {A : Type*} [AddCommMonoid A]

noncomputable def plus (P Q : PMF A) : PMF A := P.bind fun a => Q.map (a + ·)

theorem plus_eq (P Q : PMF A) : plus P Q = P.bind fun a => Q.bind fun b => PMF.pure (a + b) := by
  unfold plus; congr 1

theorem plus_comm (P Q : PMF A) : plus P Q = plus Q P := by
  rw [plus_eq, plus_eq, PMF.bind_comm]
  simp only [add_comm]

theorem plus_assoc (P Q R : PMF A) : plus (plus P Q) R = plus P (plus Q R) := by
  simp only [plus_eq, PMF.bind_bind, PMF.pure_bind, add_assoc]

/-- The law of the sum. -/
noncomputable def total (l : List (PMF A)) : PMF A := l.foldr plus (PMF.pure 0)

@[simp] theorem total_nil : total ([] : List (PMF A)) = PMF.pure 0 := rfl
@[simp] theorem total_cons (P : PMF A) (l : List (PMF A)) : total (P :: l) = plus P (total l) := rfl

theorem zero_plus (P : PMF A) : plus (PMF.pure 0) P = P := by simp [plus_eq]

theorem total_append (l l' : List (PMF A)) : total (l ++ l') = plus (total l) (total l') := by
  induction l with
  | nil => simp [zero_plus]
  | cons P l ih => rw [List.cons_append, total_cons, total_cons, ih, plus_assoc]

theorem total_perm {l l' : List (PMF A)} (h : l.Perm l') : total l = total l' := by
  induction h with
  | nil => rfl
  | cons P _ ih => rw [total_cons, total_cons, ih]
  | swap P Q l => rw [total_cons, total_cons, total_cons, total_cons, ← plus_assoc, ← plus_assoc, plus_comm P Q]
  | trans _ _ h h' => exact h.trans h'

theorem total_flatMap {ι : Type*} (l : List ι) (f : ι → List (PMF A)) : total (l.flatMap f) = total (l.map fun i => total (f i)) := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [List.flatMap_cons, total_append, List.map_cons, total_cons, ih]

theorem sum_indep {n : ℕ} (P : Fin n → PMF A) : (indep P).map (fun f => ∑ i, f i) = total (List.ofFn P) := by
  induction n with
  | zero =>
    have : (fun f : Fin 0 → A => ∑ i, f i) = Function.const _ 0 := by funext f; simp
    rw [this, PMF.map_const]; rfl
  | succ n ih =>
    rw [indep_succ, PMF.map_bind, List.ofFn_succ, total_cons, ← ih, plus]
    congr 1
    funext a
    rw [PMF.map_comp, PMF.map_comp]
    congr 1
    funext f
    simp [Fin.sum_univ_succ]
end Total

/-! ## Outcomes with the probability 0 and their order do not matter -/

section Congr
variable {A : Type*}

theorem sum_filter {M : Type*} [AddCommMonoid M] (l : List (A × ℝ)) (g : A × ℝ → M) (h : ∀ o, o.2 = 0 → g o = 0) :
    ((l.filter (fun o => decide (o.2 ≠ 0))).map g).sum = (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons o l ih =>
    rw [List.filter_cons]
    split_ifs with h0
    · rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ih]
    · rw [List.map_cons, List.sum_cons, h o (by simpa using h0), zero_add, ih]

open Classical in
theorem Choice.map_apply {c : Choice} (h : c.Valid) (φ : Event → A) (a : A) :
    (c.law.map φ) a = (if a = φ [] then ENNReal.ofReal (1 - c.sum) else 0) +
      (c.outcomes.map fun o => if a = φ o.1 then ENNReal.ofReal o.2 else 0).sum := by
  rw [law_of h, PMF.map_comp, PMF.map_apply, tsum_fintype, Fintype.sum_option]
  simp only [PMF.ofFintype_apply, Function.comp_apply, Option.elim]
  congr 1
  exact Fin.sum_univ_fun_getElem c.outcomes fun o => if a = φ o.1 then ENNReal.ofReal o.2 else 0

theorem Choice.law_congr {c c' : Choice} {φ φ' : Event → A} (h0 : φ [] = φ' []) (hm : c.most = c'.most)
    (h : ((c.outcomes.map fun o => (φ o.1, o.2)).filter (fun o => decide (o.2 ≠ 0))).Perm
      ((c'.outcomes.map fun o => (φ' o.1, o.2)).filter (fun o => decide (o.2 ≠ 0)))) : c.law.map φ = c'.law.map φ' := by
  classical
  have hs : ∀ (c : Choice) (φ : Event → A), c.sum = (((c.outcomes.map fun o => (φ o.1, o.2)).filter (fun o => decide (o.2 ≠ 0))).map (·.2)).sum := fun c φ => by
    rw [sum_filter _ _ fun _ h => h, List.map_map]; rfl
  have hp : ∀ (c : Choice) (φ : Event → A), (∀ o ∈ c.outcomes, 0 ≤ o.2) ↔
      ∀ o ∈ (c.outcomes.map fun o => (φ o.1, o.2)).filter (fun o => decide (o.2 ≠ 0)), 0 ≤ o.2 := fun c φ => by
    constructor
    · intro h o ho
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 (List.mem_filter.1 ho).1
      exact h x hx
    · intro h o ho
      by_cases h1 : o.2 = 0
      · exact h1.ge
      · exact h (φ o.1, o.2) (List.mem_filter.2 ⟨List.mem_map.2 ⟨o, ho, rfl⟩, by simpa using h1⟩)
  have h1 : c.sum = c'.sum := by rw [hs c φ, hs c' φ']; exact (h.map _).sum_eq
  have h2 : c.Valid ↔ c'.Valid := by
    unfold Valid
    rw [hp c φ, hp c' φ', h1, hm]
    exact and_congr_left fun _ => ⟨fun H o ho => H o (h.mem_iff.2 ho), fun H o ho => H o (h.mem_iff.1 ho)⟩
  by_cases hv : c.Valid
  · ext a
    rw [map_apply hv, map_apply (h2.1 hv), h0, h1]
    congr 1
    have := (h.map fun o : A × ℝ => if a = o.1 then ENNReal.ofReal o.2 else 0).sum_eq
    rw [sum_filter _ _ fun o h => by simp [h], sum_filter _ _ fun o h => by simp [h], List.map_map, List.map_map] at this
    exact this
  · rw [law, law, dif_neg hv, dif_neg (mt h2.2 hv), PMF.pure_map, PMF.pure_map, h0]
end Congr

/-! ## Errors of events -/

namespace Placed
variable (s : Placed)

@[simp] theorem errors_nil : s.errors [] = 0 := rfl
theorem errors_cons (a : Act) (e : Event) : s.errors (a :: e) = s.act a + s.errors e := by simp [errors]
theorem errors_append (e e' : Event) : s.errors (e ++ e') = s.errors e + s.errors e' := by simp [errors]

/-- The place for the errors on this side. -/
def gap : Side → Gap
  | .before => s.before
  | _ => s.after

theorem errors_put (side : Side) (w : List Letter) (qs : List ℕ) : s.errors (put side w qs) = wordErrors (s.gap side) w qs := by
  unfold errors put wordErrors
  generalize w.zip qs = l
  induction l with
  | nil => rfl
  | cons x l ih =>
    obtain ⟨p, q⟩ := x
    rw [List.filter_cons]
    split_ifs with h
    · simp only [List.map_cons, List.sum_cons, ih]
      cases side <;> rfl
    · obtain rfl : p = .I := by simpa using h
      rw [ih]; simp [Letter.errors]

theorem errors_mixed (side : Side) (w : List Letter) (qs : List ℕ) :
    s.errors (put side w qs ++ [.report side]) = wordErrors (s.gap side) w qs + Pi.single (.report (s.gap side) (s.site.qubits.headD 0)) 1 := by
  rw [errors_append, errors_put, errors_cons, errors_nil, add_zero]
  cases side <;> rfl

theorem law_errors (cs : List Choice) : (law cs).map s.errors = total (cs.map fun c => c.law.map s.errors) := by
  induction cs with
  | nil => rw [law, PMF.pure_map]; rfl
  | cons c cs ih =>
    rw [law, PMF.map_bind, List.map_cons, total_cons, ← ih, plus, PMF.bind_map]
    congr 1
    funext e
    rw [PMF.map_comp, Function.comp_apply, PMF.map_comp]
    congr 1
    funext e'
    exact s.errors_append e e'

/-- All errors of independent places. -/
theorem all_law (S : List Placed) (f : Site → List Choice) :
    (indep fun i : Fin (sites S).length => law (f (sites S)[i])).map (all S) = total (S.flatMap fun s => (f s.site).map fun c => c.law.map s.errors) := by
  have h : all S = (fun g => ∑ i, g i) ∘ fun e (i : Fin (sites S).length) => (S[i.1]'(by simpa [sites] using i.2)).errors (e i) := rfl
  rw [h, ← PMF.map_comp, indep_map, sum_indep, total_flatMap]
  congr 1
  apply List.ext_getElem
  · simp [sites]
  · intro i h1 h2
    simp only [List.getElem_ofFn, List.getElem_map]
    have h3 : i < S.length := by simpa using h2
    exact (congrArg (fun s => (law (f s)).map S[i].errors) (List.getElem_map ..)).trans (law_errors S[i] (f S[i].site))
end Placed

/-! ## Rates and conditions at one place, still as they are written -/

section Put
variable (D : Data) (names : List String) (qs : List ℕ)

def Qubit.put : Qubit → Qubit
  | name x => match (names.zip qs).lookup x with
    | some n => num n
    | none => name x
  | num n => num n
  | entry t q => match put q with
    | num n => match (D.turns.lookup t).bind (·.lookup n) with
      | some m => num m
      | none => entry t (num n)
    | q' => entry t q'

/-- `g(a, b)` becomes `g(3, 4)`. -/
def Rate.put : Rate → Rate
  | num n d => num n d
  | name x => name x
  | entry t ps => entry t (ps.map (·.put D names qs))
  | neg a => neg a.put
  | add a b => add a.put b.put
  | sub a b => sub a.put b.put
  | mul a b => mul a.put b.put
  | div a b => div a.put b.put
  | pow a b => pow a.put b.put
  | sqrt a => sqrt a.put
  | exp a => exp a.put
  | max a b => max a.put b.put
  | min a b => min a.put b.put
  | same a => same a.put

def numbers : List Qubit → Option (List ℕ)
  | [] => some []
  | .num n :: l => (numbers l).map (n :: ·)
  | _ :: _ => none

/-- Whether a condition is true.  `none`: it is about rates. -/
def Cond.decide : Cond → Option Bool
  | is a b => match a.put D names qs, b.put D names qs with
    | .num m, .num n => some (m == n)
    | _, _ => none
  | isnt a b => match a.put D names qs, b.put D names qs with
    | .num m, .num n => some (m != n)
    | _, _ => none
  | mem ps s => match numbers (ps.map (·.put D names qs)), D.sets.lookup s with
    | some ns, some rows => some (ns ∈ rows)
    | _, _ => none
  | out ps s => match numbers (ps.map (·.put D names qs)), D.sets.lookup s with
    | some ns, some rows => some (ns ∉ rows)
    | _, _ => none
  | not c => c.decide.map (!·)
  | and c d => match c.decide, d.decide with
    | some a, some b => some (a && b)
    | _, _ => none
  | or c d => match c.decide, d.decide with
    | some a, some b => some (a || b)
    | _, _ => none
  | same c => c.decide
  | _ => none

variable {D names qs} {W : Values}

theorem lookup_mem {α β : Type*} [BEq α] [LawfulBEq α] {l : List (α × β)} {a : α} {b : β} (h : l.lookup a = some b) : (a, b) ∈ l := by
  induction l with
  | nil => simp at h
  | cons x l ih =>
    obtain ⟨a', b'⟩ := x
    rw [List.lookup_cons] at h
    split at h
    · rename_i h1
      simp only [Option.some.injEq] at h
      rw [← eq_of_beq h1, h]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)

theorem Qubit.put_right (hD : D.Fits W) (q : Qubit) : (q.put D names qs).at W = q.at (W.bind names qs) := by
  induction q with
  | name x =>
    simp only [put, Qubit.at, Values.bind]
    split <;> rename_i h <;> simp [h, Qubit.at]
  | num n => rfl
  | entry t q ih =>
    have e : (Qubit.entry t q).at (W.bind names qs) = W.turn t ((q.put D names qs).at W) := by rw [ih]; rfl
    rw [e, put]
    split
    · rename_i n h
      rw [h]
      split
      · rename_i m h1
        obtain ⟨row, h2, h3⟩ := Option.bind_eq_some_iff.1 h1
        exact (hD.2 _ (lookup_mem h2) _ (lookup_mem h3)).symm
      · rfl
    · rfl

theorem Rate.put_right (hD : D.Fits W) (r : Rate) : (r.put D names qs).at W = r.at (W.bind names qs) := by
  induction r with
  | entry t ps =>
    simp only [put, Rate.at, List.map_map, Values.bind]
    congr 1
    exact List.map_congr_left fun q _ => Qubit.put_right hD q
  | _ => simp_all [put, Rate.at, Values.bind]

theorem numbers_right {ps : List Qubit} {ns : List ℕ} (h : numbers ps = some ns) : ps.map (·.at W) = ns := by
  induction ps generalizing ns with
  | nil => simp_all [numbers]
  | cons p ps ih =>
    cases p with
    | num n =>
      simp only [numbers, Option.map_eq_some_iff] at h
      obtain ⟨l, h1, rfl⟩ := h
      simp [ih h1, Qubit.at]
    | _ => simp [numbers] at h

theorem set_right (hD : D.Fits W) {ps : List Qubit} {s : String} {ns : List ℕ} {rows : List (List ℕ)} (h : numbers (ps.map (·.put D names qs)) = some ns)
    (h' : D.sets.lookup s = some rows) : ps.map (·.at (W.bind names qs)) ∈ (W.bind names qs).set s ↔ ns ∈ rows := by
  have h1 := numbers_right (W := W) h
  rw [List.map_map] at h1
  have h2 : ps.map (·.at (W.bind names qs)) = ns := by
    rw [← h1]; exact List.map_congr_left fun q _ => (Qubit.put_right hD q).symm
  rw [h2]
  show ns ∈ W.set s ↔ _
  rw [hD.1 _ (lookup_mem h')]; rfl

theorem Cond.decide_right (hD : D.Fits W) (c : Cond) {b : Bool} (h : c.decide D names qs = some b) : c.at (W.bind names qs) ↔ b = true := by
  induction c generalizing b with
  | is x y =>
    simp only [decide] at h
    split at h
    · rename_i m n h1 h2
      simp only [Option.some.injEq] at h
      rw [Cond.at, ← Qubit.put_right hD x, ← Qubit.put_right hD y, h1, h2, ← h]; simp [Qubit.at]
    · cases h
  | isnt x y =>
    simp only [decide] at h
    split at h
    · rename_i m n h1 h2
      simp only [Option.some.injEq] at h
      rw [Cond.at, ← Qubit.put_right hD x, ← Qubit.put_right hD y, h1, h2, ← h]; simp [Qubit.at]
    · cases h
  | mem ps s =>
    simp only [decide] at h
    split at h
    · rename_i ns rows h1 h2
      simp only [Option.some.injEq] at h
      rw [Cond.at, set_right hD h1 h2, ← h]; simp
    · cases h
  | out ps s =>
    simp only [decide] at h
    split at h
    · rename_i ns rows h1 h2
      simp only [Option.some.injEq] at h
      rw [Cond.at, set_right hD h1 h2, ← h]; simp
    · cases h
  | not c ih =>
    simp only [decide, Option.map_eq_some_iff] at h
    obtain ⟨a, h1, rfl⟩ := h
    rw [Cond.at, ih h1]; simp
  | and c d ih ih' =>
    simp only [decide] at h
    split at h
    · rename_i a a' h1 h2
      simp only [Option.some.injEq] at h
      rw [Cond.at, ih h1, ih' h2, ← h]; simp
    · cases h
  | or c d ih ih' =>
    simp only [decide] at h
    split at h
    · rename_i a a' h1 h2
      simp only [Option.some.injEq] at h
      rw [Cond.at, ih h1, ih' h2, ← h]; simp
    · cases h
  | same c ih => exact ih h
  | _ => simp [decide] at h
end Put

/-! ## The sources of errors at a place -/

/-- What a channel is for Stim. -/
def Channel.sources (D : Data) (s : Placed) (basis : Letter) (names : List String) (side : Side) : Channel → Option (List Source)
  | depolarize r => some (s.site.qubits.map fun q => .fault (s.gap side) [q] (3, 4) ((errors 1).map (·, .div (r.put D names s.site.qubits) (.num 3 0))))
  | depolarize₂ r => some [.fault (s.gap side) s.site.qubits (15, 16) ((errors 2).map (·, .div (r.put D names s.site.qubits) (.num 15 0)))]
  | flip r => some (s.site.qubits.map fun q => .fault (s.gap side) [q] (1, 1) [([basis], r.put D names s.site.qubits)])
  | wrong r => match s.result with
    | .result line group => some [.wrong line group (r.put D names s.site.qubits)]
    | _ => none
  | uniform r => match s.result with
    | .result line group => some [.pair s.after s.site.qubits line group (r.put D names s.site.qubits)]
    | _ => none
  | choice parts others =>
    let rated := fun ws : List (List Letter × Rate) => ws.map fun x => (x.1, x.2.put D names s.site.qubits)
    some (if alone names parts then s.site.qubits.map fun q => .fault (s.gap side) [q] (1, 1) (rated (words [""] parts others))
      else [.fault (s.gap side) s.site.qubits (1, 1) (rated (words names parts others))])
  | erase r parts others => some [.erased (s.gap side) s.site.qubits (r.put D names s.site.qubits)
      ((words (wordNames names parts) parts others).map fun x => (x.1, x.2.put D names s.site.qubits))]

theorem fault_right {W : Values} {s : Placed} {side : Side} {qs : List ℕ} {most : ℕ × ℕ} {c : Choice} {ws : List (List Letter × Rate)}
    (hm : c.most = most.1 / most.2) (h : c.outcomes = ws.map fun x => (put side x.1 qs, x.2.at W)) :
    (Source.fault (s.gap side) qs most ws).law W = c.law.map s.errors := by
  refine Choice.law_congr rfl hm.symm (List.Perm.of_eq ?_)
  congr 1
  rw [h, List.map_map, List.map_map]
  refine List.map_congr_left fun x _ => ?_
  simp only [Function.comp_apply, Placed.errors_put]
  rfl

theorem Channel.sources_right {D : Data} {W : Values} (hD : D.Fits W) {s : Placed} {basis : Letter} (hb : basis ≠ .I) {names : List String} {side : Side} {c : Channel}
    {l : List Source} (h : c.sources D s basis names side = some l) :
    l.map (·.law W) = (c.choices (W.bind names s.site.qubits) basis names s.site.qubits side).map fun c => c.law.map s.errors := by
  have hp : ∀ r : Rate, (r.put D names s.site.qubits).at W = r.at (W.bind names s.site.qubits) := Rate.put_right hD
  cases c with
  | depolarize r =>
    simp only [sources, Option.some.injEq] at h
    subst h
    simp only [choices, List.map_map]
    refine List.map_congr_left fun q _ => fault_right (by norm_num) ?_
    simp [List.map_map, Function.comp_def, Rate.at, hp]
  | depolarize₂ r =>
    simp only [sources, Option.some.injEq] at h
    subst h
    simp only [choices, List.map_cons, List.map_nil, List.cons.injEq, and_true]
    refine fault_right (by norm_num) ?_
    simp [List.map_map, Function.comp_def, Rate.at, hp]
  | flip r =>
    simp only [sources, Option.some.injEq] at h
    subst h
    simp only [choices, List.map_map]
    refine List.map_congr_left fun q _ => fault_right (by norm_num) ?_
    simp [put, hb, hp]
  | wrong r =>
    simp only [sources] at h
    split at h
    · rename_i line group h1
      simp only [Option.some.injEq] at h
      subst h
      simp only [choices, List.map_cons, List.map_nil, List.cons.injEq, and_true, Source.law, hp]
      refine Choice.law_congr rfl rfl (List.Perm.of_eq ?_)
      simp [Placed.errors, Placed.act, h1]
    · cases h
  | uniform r =>
    simp only [sources] at h
    split at h
    · rename_i line group h1
      simp only [Option.some.injEq] at h
      subst h
      simp only [choices, List.map_cons, List.map_nil, List.cons.injEq, and_true, Source.law, hp]
      refine Choice.law_congr rfl rfl (List.Perm.of_eq ?_)
      congr 1
      simp only [List.map_append, List.map_map]
      congr 1 <;> refine List.map_congr_left fun w _ => ?_
      · simp only [Function.comp_apply, Placed.errors_put]; rfl
      · simp only [Function.comp_apply, Placed.errors_cons, Placed.errors_put, Placed.act, h1]; rfl
    · cases h
  | choice parts others =>
    simp only [sources, Option.some.injEq] at h
    subst h
    simp only [choices]
    split_ifs
    · simp only [List.map_map]
      refine List.map_congr_left fun q _ => fault_right (by simp [choose]) ?_
      simp [choose, List.map_map, Function.comp_def, hp]
    · simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true]
      refine fault_right (by simp [choose]) ?_
      simp [choose, List.map_map, Function.comp_def, hp]
  | erase r parts others =>
    simp only [sources, Option.some.injEq] at h
    subst h
    simp only [choices, List.map_cons, List.map_nil, List.cons.injEq, and_true, Source.law, hp]
    refine Choice.law_congr rfl rfl (List.Perm.of_eq ?_)
    congr 1
    simp only [mixed, choose, List.map_append, List.map_map]
    congr 1 <;> refine List.map_congr_left fun w _ => ?_
    · simp only [Function.comp_apply, Placed.errors_mixed]; rfl
    · simp only [Function.comp_apply, Placed.errors_put, hp]; rfl

/-- All lists together, if none is missing. -/
def gather {α β : Type*} (f : α → Option (List β)) : List α → Option (List β)
  | [] => some []
  | a :: l => match f a, gather f l with
    | some x, some y => some (x ++ y)
    | _, _ => none

theorem gather_right {α β γ : Type*} {f : α → Option (List β)} {g : α → List γ} {φ : β → γ} {l : List α} {y : List β} (h : gather f l = some y)
    (hf : ∀ a ∈ l, ∀ x, f a = some x → x.map φ = g a) : y.map φ = l.flatMap g ∧ ∀ a ∈ l, (f a).isSome := by
  induction l generalizing y with
  | nil => simp_all [gather]
  | cons a l ih =>
    rw [gather] at h
    split at h
    · rename_i x z h1 h2
      simp only [Option.some.injEq] at h
      obtain ⟨h3, h4⟩ := ih h2 fun a ha => hf a (List.mem_cons_of_mem _ ha)
      subst h
      refine ⟨by rw [List.map_append, h3, hf a List.mem_cons_self x h1, List.flatMap_cons], fun b hb => ?_⟩
      rcases List.mem_cons.1 hb with rfl | hb
      · simp [h1]
      · exact h4 b hb
    · cases h

/-- The sources of errors for one question, if the operation has a rule and as many qubits as it can have. -/
def Model.sourcesOf (M : Model) (D : Data) (s : Placed) (a : Ask) : Option (List Source) := match pick (fun names c => c.decide D names s.site.qubits) s.site.qubits.length a M.rules with
  | none => none
  | some none => match a with
    | .op .. => none
    | _ => some []
  | some (some r) =>
    let own := r.happens.filter (·.counts r.spot.names a)
    if own.all (·.channel.possible a r.qubits s.site.qubits.length) && (match a with | .op g _ => g.takes s.site.qubits.length | _ => true)
    then gather (fun h : Happens => h.channel.sources D s a.basis r.qubits h.side) own else none

def Model.sources (M : Model) (D : Data) (S : List Placed) : Option (List Source) :=
  gather (fun s => if s.site.qubits = [] || M.unknown s.site then none else gather (M.sourcesOf D s) s.site.asks) S

theorem Ask.basis_ne (a : Ask) : a.basis ≠ .I := by
  unfold basis
  split
  · split_ifs <;> simp
  · simp

theorem Model.sourcesOf_right {M : Model} {D : Data} {V : Values} (hD : D.Fits (M.values V)) {s : Placed} {a : Ask} {l : List Source}
    (h : M.sourcesOf D s a = some l) : l.map (·.law (M.values V)) = (M.answer V s.site.qubits a).map (fun c => c.law.map s.errors) ∧
      (∀ g h, a = .op g h → g.takes s.site.qubits.length ∧ (M.first V s.site.qubits a).isSome) ∧
      ∀ r ∈ M.first V s.site.qubits a, ∀ h ∈ r.happens, h.counts r.spot.names a → h.channel.possible a r.qubits s.site.qubits.length := by
  unfold sourcesOf at h
  split at h
  · cases h
  · rename_i h1
    have h2 := pick_right (fun _ c _ h => Cond.decide_right hD c h) h1
    unfold answer
    rw [h2]
    split at h
    · cases h
    · rename_i hn
      simp only [Option.some.injEq] at h
      subst h
      exact ⟨rfl, fun g h hg => absurd hg (hn g h), by simp⟩
  · rename_i r h1
    have h2 := pick_right (fun _ c _ h => Cond.decide_right hD c h) h1
    unfold answer
    rw [h2]
    simp only at h
    split_ifs at h with h3
    rw [Bool.and_eq_true] at h3
    obtain ⟨h4, -⟩ := gather_right (g := fun h : Happens => (h.channel.choices ((M.values V).bind r.qubits s.site.qubits) a.basis r.qubits s.site.qubits h.side).map
      fun c => c.law.map s.errors) (φ := (·.law (M.values V))) h fun b _ x hx => Channel.sources_right hD a.basis_ne hx
    refine ⟨by rw [h4, List.map_flatMap], fun g h hg => ?_, ?_⟩
    · subst hg; exact ⟨h3.2, rfl⟩
    · intro r' hr b hb hc
      obtain rfl : r = r' := by simpa using hr
      exact List.all_eq_true.1 h3.1 b (List.mem_filter.2 ⟨hb, hc⟩)

theorem Model.values_fits {M : Model} {D : Data} {V : Values} (hD : D.Fits V) : D.Fits (M.values V) := by
  unfold values
  generalize M.lets = l
  induction l generalizing V with
  | nil => exact hD
  | cons x l ih => exact ih hD

theorem Model.sources_right {M : Model} {D : Data} {V : Values} (hD : D.Fits V) {S : List Placed} {l : List Source} (h : M.sources D S = some l) :
    M.Accepts V (Placed.sites S) ∧ ∀ results, total (l.map (·.law (M.values V))) = (M.noise V (Placed.sites S) results).map (Placed.all S) := by
  have hW := values_fits (M := M) hD
  have one : ∀ s : Placed, ∀ x, (if s.site.qubits = [] || M.unknown s.site then none else gather (M.sourcesOf D s) s.site.asks) = some x →
      x.map (·.law (M.values V)) = (M.choices V s.site).map fun c => c.law.map s.errors := fun s x hx => by
    split_ifs at hx
    rw [(gather_right (g := fun a => (M.answer V s.site.qubits a).map fun c => c.law.map s.errors) (φ := (·.law (M.values V))) hx
      fun a _ y hy => (sourcesOf_right hW hy).1).1, choices, List.map_flatMap]
  obtain ⟨h1, h2⟩ := gather_right (g := fun s : Placed => (M.choices V s.site).map fun c => c.law.map s.errors) (φ := (·.law (M.values V))) h fun s _ => one s
  constructor
  · intro s hs
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hs
    have h3 := h2 p hp
    split_ifs at h3 with h4
    · simp at h3
    · simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Bool.not_eq_true] at h4
      refine ⟨⟨h4.1, unknown_right h4.2⟩, fun a ha => ?_⟩
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.1 h3
      have h5 := (gather_right (g := fun a => (M.answer V p.site.qubits a).map fun c => c.law.map p.errors) (φ := (·.law (M.values V))) hx
        fun a _ y hy => (sourcesOf_right hW hy).1).2 a ha
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.1 h5
      exact (sourcesOf_right hW hy).2
  · intro results
    rw [h1]
    exact (Placed.all_law S (M.choices V)).symm

/-! ## The comparison -/

def Letter.number : Letter → ℕ | I => 0 | X => 1 | Y => 2 | Z => 3
def number (w : List Letter) : ℕ := w.foldl (fun n p => 4 * n + p.number) 0

/-- The outcomes in one order, without those that never happen. -/
def tidied (outcomes : List (List Letter × Rate)) : List (List Letter × Rate) :=
  (outcomes.filter fun x => x.2 ≠ .num 0 0).insertionSort fun x y => number x.1 ≤ number y.1

def Source.tidy : Source → Source
  | fault gap qs most outcomes => fault gap qs most (tidied outcomes)
  | erased gap qs p outcomes => erased gap qs p (tidied outcomes)
  | s => s

theorem tidied_right (V : Values) {A : Type*} (φ : List Letter → A) (outcomes : List (List Letter × Rate)) :
    (((tidied outcomes).map fun x => (φ x.1, x.2.at V)).filter fun o => decide (o.2 ≠ 0)).Perm
      ((outcomes.map fun x => (φ x.1, x.2.at V)).filter fun o => decide (o.2 ≠ 0)) := by
  refine (((List.perm_insertionSort _ _).map _).filter _).trans (List.Perm.of_eq ?_)
  induction outcomes with
  | nil => rfl
  | cons x l ih =>
    rw [List.filter_cons]
    split_ifs with h
    · rw [List.map_cons, List.filter_cons, List.map_cons, List.filter_cons, ih]
    · have : x.2.at V = 0 := by rw [show x.2 = .num 0 0 by simpa using h]; simp [Rate.at]
      rw [ih, List.map_cons, List.filter_cons]
      simp [this]

theorem Source.tidy_law (V : Values) (s : Source) : s.tidy.law V = s.law V := by
  cases s with
  | wrong => rfl
  | pair => rfl
  | fault gap qs most outcomes =>
    refine Choice.law_congr rfl rfl ?_
    simp only [List.map_map]
    exact tidied_right V (fun w => Placed.errors ⟨⟨[], qs⟩, gap, gap, .result 0 0⟩ (put .there w qs)) outcomes
  | erased gap qs p outcomes =>
    refine Choice.law_congr rfl rfl ?_
    simp only [List.map_append, List.filter_append, List.map_map]
    exact (tidied_right V (fun w => Placed.errors ⟨⟨[], qs⟩, gap, gap, .result 0 0⟩ (put .there w qs)) outcomes).append_left _

/-- **The check.** -/
def Model.fits (M : Model) (D : Data) (resting : List ℕ) (circuit : List Noisy) : Bool :=
  ((clean circuit).all (fun l => l.Apart) && decide (Reported circuit)) && match M.sources D (placed resting (clean circuit)) with
    | some l => ((Noise.sources circuit).map (·.tidy)).isPerm (l.map (·.tidy))
    | none => false

theorem stim_eq (V : Values) (circuit : List Noisy) : stim V circuit = total ((sources circuit).map (·.law V)) := by
  unfold stim
  rw [sum_indep]
  congr 1
  apply List.ext_getElem <;> simp

/-- **If it says yes, the circuit has the noise of the model.** -/
theorem Model.fits_right {M : Model} {D : Data} {resting : List ℕ} {circuit : List Noisy} (h : M.fits D resting circuit = true) :
    M.IsNoiseOf D resting circuit := by
  unfold fits at h
  rw [Bool.and_eq_true] at h
  obtain ⟨h1, h2⟩ := h
  rw [Bool.and_eq_true] at h1
  refine ⟨⟨fun l hl => by simpa using List.all_eq_true.1 h1.1 l hl, of_decide_eq_true h1.2⟩, fun V hD => ?_⟩
  split at h2
  · rename_i l hl
    obtain ⟨h3, h4⟩ := sources_right hD hl
    refine ⟨h3, fun results => ?_⟩
    rw [← h4 results, stim_eq]
    have h5 := (List.isPerm_iff.1 h2).map (·.law (M.values V))
    simp only [List.map_map, Function.comp_def, Source.tidy_law] at h5
    exact total_perm h5
  · cases h2

end LogicalQ.Noise
