import LogicalQ.NoiseLaw
/-!
# From a noise model to finitely many inequalities

A model is about every circuit, but its rules know only finitely many cases: which operation it is, on how many qubits, and which of the
conditions are true.  `Model.cases` finds them, `cases_complete` says that there are no others, and each promise is one inequality for each
case.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-! ## The first rule that fits -/

abbrev Known := List (List String × Cond × Bool)

/-- What is known about the conditions if this rule is the first that fits. -/
def branches : List Rule → List (Known × Option Rule)
  | [] => [([], none)]
  | r :: rs => match r.cond with
    | none => [([], some r)]
    | some c => ([(r.qubits, c, true)], some r) :: (branches rs).map fun x => ((r.qubits, c, false) :: x.1, x.2)

def Holds (V : Values) (qs : List ℕ) (known : Known) : Prop := ∀ x ∈ known, x.2.1.at (V.bind x.1 qs) ↔ x.2.2 = true

open Classical in
theorem branches_mem (V : Values) (qs : List ℕ) (rules : List Rule) :
    ∃ x ∈ branches rules, Holds V qs x.1 ∧ x.2 = rules.find? fun r => ∀ c ∈ r.cond, c.at (V.bind r.qubits qs) := by
  induction rules with
  | nil => exact ⟨([], none), by simp [branches], by simp [Holds], rfl⟩
  | cons r rs ih =>
    cases hc : r.cond with
    | none => exact ⟨([], some r), by simp [branches, hc], by simp [Holds], by simp [hc]⟩
    | some c =>
      by_cases h : c.at (V.bind r.qubits qs)
      · exact ⟨([(r.qubits, c, true)], some r), by simp [branches, hc], by simpa [Holds] using h, by simp [hc, h]⟩
      · obtain ⟨x, hx, h1, h2⟩ := ih
        refine ⟨((r.qubits, c, false) :: x.1, x.2), by simp only [branches, hc]; exact List.mem_cons_of_mem _ (List.mem_map.2 ⟨x, hx, rfl⟩), ?_, ?_⟩
        · intro y hy
          rcases List.mem_cons.1 hy with rfl | hy
          · simpa using h
          · exact h1 y hy
        · simp [hc, h, h2]

namespace Model
variable (M : Model)

/-- The rules about such a place. -/
def about (a : Ask) (w : ℕ) : List Rule := M.rules.filter (·.about a w)

theorem first_eq (V : Values) (qs : List ℕ) (a : Ask) :
    ∃ x ∈ branches (M.about a qs.length), Holds (M.values V) qs x.1 ∧ x.2 = M.first V qs a := by
  classical
  obtain ⟨x, hx, h1, h2⟩ := branches_mem (M.values V) qs (M.about a qs.length)
  refine ⟨x, hx, h1, h2.trans ?_⟩
  unfold first about Fits
  rw [List.find?_filter]
  congr 1
  funext r
  simp [Bool.decide_and]
end Model

/-! ## What a rule does -/

/-- A channel of a rule at a place. -/
structure Does where
  names : List String
  basis : Letter
  side : Side
  channel : Channel
deriving DecidableEq

noncomputable def Does.choices (d : Does) (V : Values) (qs : List ℕ) : List Choice :=
  d.channel.choices (V.bind d.names qs) d.basis d.names qs d.side

def Rule.does (r : Rule) (a : Ask) : List Does :=
  (r.happens.filter (·.counts r.spot.names a)).map fun h => ⟨r.qubits, a.basis, h.side, h.channel⟩

def Rule.possible (r : Rule) (a : Ask) (w : ℕ) : Bool :=
  (r.happens.filter (·.counts r.spot.names a)).all (·.channel.possible a r.qubits w)

def doing (a : Ask) (r : Option Rule) : List Does := (r.map (·.does a)).getD []

theorem Model.answer_eq (M : Model) (V : Values) (qs : List ℕ) (a : Ask) :
    M.answer V qs a = (doing a (M.first V qs a)).flatMap (·.choices (M.values V) qs) := by
  unfold answer doing Rule.does Does.choices
  cases M.first V qs a <;> simp [List.flatMap_map]

/-! ## The numbers of a channel -/

/-- The numbers of a channel: the probability that something happens, the sum of its rates, and the rates.  `each`: there is one such channel
for every qubit. -/
structure Hit where
  names : List String
  each : Bool
  some : Rate
  sum : Rate
  rates : List Rate
  most : ℕ × ℕ
deriving DecidableEq

def Rate.total : List Rate → Rate
  | [] => .num 0 0
  | [a] => a
  | a :: as => .add a (total as)

theorem Rate.total_at (V : Values) (l : List Rate) : (total l).at V = (l.map (·.at V)).sum := by
  induction l with
  | nil => simp [total, Rate.at]
  | cons a as ih => cases as with
    | nil => simp [total]
    | cons b bs => rw [total, Rate.at, ih]; · simp
                   · simp

/-- `k` times a rate -/
def Rate.times (k : ℕ) (r : Rate) : Rate := .mul (.num k 0) r

/-- The rates of a choice, where equal ones of `others` are counted. -/
def grouped (names : List String) (parts : List (Operator × Rate)) (others : Option Rate) (all : Bool) : Rate :=
  let named := parts.map fun x => (x.1.word names, x.2)
  .total ((named.filter fun x => all || x.1.any (· ≠ .I)).map (·.2) ++ match others with
    | some r => [.times ((errors names.length).filter (· ∉ named.map (·.1))).length r]
    | none => [])

def Does.hit (d : Does) (w : ℕ) : Hit := match d.channel with
  | .depolarize r => ⟨d.names, true, r, r, [r], (3, 4)⟩
  | .depolarize₂ r => ⟨d.names, false, r, r, [r], (15, 16)⟩
  | .flip r => ⟨d.names, true, r, r, [r], (1, 1)⟩
  | .wrong r => ⟨d.names, false, r, r, [r], (1, 1)⟩
  | .uniform r => ⟨d.names, false, .mul (.div (.num (2 * 4 ^ w - 1) 0) (.num (2 * 4 ^ w) 0)) r, r, [r], (1, 1)⟩
  | .choice parts others =>
    let names := if alone d.names parts then [""] else d.names
    ⟨d.names, alone d.names parts, grouped names parts others false, grouped names parts others true,
      parts.map (·.2) ++ others.toList, (1, 1)⟩

/-- So many equal channels. -/
def Hit.times (h : Hit) (w : ℕ) : ℕ := if h.each then w else 1

/-- The numbers are probabilities. -/
def Hit.Valid (h : Hit) (V : Values) : Prop :=
  (∀ r ∈ h.rates, 0 ≤ r.at V) ∧ h.sum.at V ≤ 1 ∧ h.sum.at V ≤ h.most.1 / h.most.2

theorem put_nil {side : Side} {w : List Letter} {qs : List ℕ} (hw : w.length = qs.length) :
    put side w qs = [] ↔ w.any (· ≠ .I) = false := by
  unfold put
  rw [List.map_eq_nil_iff, List.filter_eq_nil_iff]
  constructor
  · intro h
    rw [List.any_eq_false]
    intro p hp
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hp
    have := h (w[i], qs[i]'(hw ▸ hi)) (by rw [← List.getElem_zip (h := by simp [← hw, hi])]; exact List.getElem_mem _)
    simpa using this
  · intro h x hx
    have := List.any_eq_false.1 h x.1 (List.of_mem_zip hx).1
    simpa using this

theorem letters_length {n : ℕ} : ∀ w ∈ letters n, w.length = n := by
  induction n with
  | zero => simp [letters]
  | succ n ih =>
    intro w hw
    simp only [letters, List.mem_flatMap, List.mem_map] at hw
    obtain ⟨p, _, v, hv, rfl⟩ := hw
    simp [ih v hv]

theorem errors_mem {n : ℕ} {w : List Letter} (h : w ∈ errors n) : w.length = n ∧ w.any (· ≠ .I) = true := by
  obtain ⟨h1, h2⟩ := List.mem_filter.1 h
  exact ⟨letters_length w h1, h2⟩

theorem words_length (names : List String) (parts : List (Operator × Rate)) (others : Option Rate) :
    ∀ x ∈ words names parts others, x.1.length = names.length := by
  intro x hx
  unfold words at hx
  rcases List.mem_append.1 hx with hx | hx
  · obtain ⟨y, _, rfl⟩ := List.mem_map.1 hx
    simp [Operator.word]
  · cases others with
    | none => simp at hx
    | some r =>
      obtain ⟨w, hw, rfl⟩ := List.mem_map.1 hx
      exact (errors_mem (List.mem_filter.1 hw).1).1

section Choose
variable {V : Values} {side : Side} {qs : List ℕ} {names : List String} {parts : List (Operator × Rate)} {others : Option Rate}

theorem choose_sum :
    (choose V side qs (words names parts others)).sum = (grouped names parts others true).at V := by
  unfold choose Choice.sum grouped words
  rw [Rate.total_at]
  cases others with
  | none => simp [Function.comp_def]
  | some r => simp [Function.comp_def, Rate.times, Rate.at, List.map_const']

theorem choose_some (h : names.length = qs.length) :
    (choose V side qs (words names parts others)).some = (grouped names parts others false).at V := by
  classical
  have key : ∀ ws : List (List Letter × Rate), (∀ x ∈ ws, x.1.length = qs.length) →
      (choose V side qs ws).some = ((ws.filter fun x => x.1.any (· ≠ .I)).map (·.2.at V)).sum := fun ws hw => by
    unfold choose Choice.some
    induction ws with
    | nil => simp
    | cons x ws ih =>
      have h1 := put_nil (side := side) (hw x (by simp))
      have h2 := ih fun y hy => hw y (by simp [hy])
      simp only [List.map_cons, List.sum_cons, List.filter_cons, h1, h2]
      by_cases h3 : x.1.any (· ≠ .I) = true
      · simp only [h3, Bool.true_eq_false, if_false, if_true, List.map_cons, List.sum_cons]
      · simp only [Bool.not_eq_true] at h3
        simp only [h3, Bool.false_eq_true, if_false, if_true, zero_add]
  rw [key _ fun x hx => (words_length names parts others x hx).trans h]
  unfold grouped words
  rw [Rate.total_at]
  cases others with
  | none => simp [Function.comp_def]
  | some r =>
    have h4 : ∀ l : List (List Letter), (∀ w ∈ l, w.any (· ≠ .I) = true) →
        (l.map (·, r)).filter (fun x => x.1.any (· ≠ .I)) = l.map (·, r) := fun l hl => by
      rw [List.filter_eq_self]
      intro x hx
      obtain ⟨w, hw, rfl⟩ := List.mem_map.1 hx
      exact hl w hw
    simp only [List.filter_append, List.map_append, List.sum_append, Bool.false_or]
    rw [h4 _ fun w hw => (errors_mem (List.mem_filter.1 hw).1).2]
    simp [Function.comp_def, Rate.times, Rate.at, List.map_const']
end Choose

theorem errors_one : errors 1 = [[.X], [.Y], [.Z]] := by decide
theorem errors_two : errors 2 = [[.I, .X], [.I, .Y], [.I, .Z], [.X, .I], [.X, .X], [.X, .Y], [.X, .Z], [.Y, .I], [.Y, .X], [.Y, .Y], [.Y, .Z],
  [.Z, .I], [.Z, .X], [.Z, .Y], [.Z, .Z]] := by decide

/-- **The numbers of a channel are right.** -/
theorem Does.hit_right (d : Does) (V : Values) (qs : List ℕ) (a : Ask) (hp : d.channel.possible a d.names qs.length)
    (hn : d.names = [] ∨ d.names.length = qs.length) :
    ((d.hit qs.length).Valid (V.bind d.names qs) → ∀ c ∈ d.choices V qs, c.Valid) ∧
    (d.choices V qs).map Choice.some = List.replicate ((d.hit qs.length).times qs.length) ((d.hit qs.length).some.at (V.bind d.names qs)) := by
  obtain ⟨names, basis, side, channel⟩ := d
  simp only at hp hn
  unfold Does.choices
  generalize V.bind names qs = W
  cases channel with
  | depolarize r =>
    simp only [Channel.choices, hit, errors_one, Hit.times, if_true, List.map_map]
    refine ⟨fun h c hc => ?_, ?_⟩
    · obtain ⟨q, _, rfl⟩ := List.mem_map.1 hc
      have h0 := h.1 r (by simp)
      have h1 := h.2
      simp only at h1
      norm_num at h1
      refine ⟨by simp only [List.map_cons, List.map_nil, List.mem_cons]; rintro o (rfl | rfl | rfl | h) <;> first | positivity | simp at h, ?_, ?_⟩ <;>
        simp only [Choice.sum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;> linarith
    · rw [← List.map_const']
      refine List.map_congr_left fun q _ => ?_
      simp [Choice.some, put]; ring
  | depolarize₂ r =>
    simp only [Channel.possible, beq_iff_eq] at hp
    obtain ⟨x, y, rfl⟩ := List.length_eq_two.1 hp
    simp only [Channel.choices, hit, errors_two, Hit.times]
    refine ⟨fun h c hc => ?_, ?_⟩
    · obtain rfl := List.mem_singleton.1 hc
      have h0 := h.1 r (by simp)
      have h1 := h.2
      simp only at h1
      norm_num at h1
      refine ⟨fun o ho => ?_, ?_, ?_⟩
      · obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
        positivity
      all_goals simp only [Choice.sum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; linarith
    · simp [Choice.some, put]; ring
  | flip r =>
    simp only [Channel.choices, hit, Hit.times, if_true]
    refine ⟨fun h c hc => ?_, ?_⟩
    · obtain ⟨q, _, rfl⟩ := List.mem_map.1 hc
      have h0 := h.1 r (by simp)
      have h1 := h.2
      simp only at h1
      norm_num at h1
      exact ⟨by simpa using h0, by simpa [Choice.sum] using h1, by simpa [Choice.sum] using h1⟩
    · rw [← List.map_const', List.map_map]
      exact List.map_congr_left fun q _ => by simp [Choice.some]
  | wrong r =>
    simp only [Channel.choices, hit, Hit.times]
    refine ⟨fun h c hc => ?_, by simp [Choice.some]⟩
    obtain rfl := List.mem_singleton.1 hc
    have h0 := h.1 r (by simp)
    have h1 := h.2
    simp only at h1
    norm_num at h1
    exact ⟨by simpa using h0, by simpa [Choice.sum] using h1, by simpa [Choice.sum] using h1⟩
  | uniform r =>
    have hw : qs.length ≤ 2 := by
      unfold Channel.possible at hp
      cases a <;> simp at hp
      exact hp.2
    simp only [Channel.choices, hit, Hit.times]
    refine ⟨fun h c hc => ?_, ?_⟩
    · obtain rfl := List.mem_singleton.1 hc
      have h0 := h.1 r (by simp)
      have h1 := h.2
      simp only at h1
      norm_num at h1
      have h2 : ∀ (f g : List Letter → Event) (x : ℝ), ((((letters qs.length).map fun w => (f w, x)) ++ (letters qs.length).map fun w => (g w, x)).map
          (·.2)).sum = 2 * 4 ^ qs.length * x := fun f g x => by
        have : (letters qs.length).length = 4 ^ qs.length := by interval_cases qs.length <;> rfl
        rw [List.map_append, List.sum_append]
        simp only [List.map_map, Function.comp_def, List.map_const', List.sum_replicate, this, nsmul_eq_mul]
        push_cast; ring
      have h3 : (2 * 4 ^ qs.length * (r.at W / (2 * 4 ^ qs.length)) : ℝ) = r.at W := by field_simp
      refine ⟨fun o ho => ?_, ?_, ?_⟩
      · rcases List.mem_append.1 ho with ho | ho <;> obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho <;> positivity
      all_goals simp only [Choice.sum]; rw [h2, h3]; exact h1
    · match qs, hw with
      | [], _ => simp [Choice.some, letters, put, Rate.at]; ring
      | [q], _ => simp [Choice.some, letters, put, Rate.at]; ring
      | [q, q'], _ => simp [Choice.some, letters, put, Rate.at]; ring
  | choice parts others =>
    simp only [Channel.choices, hit]
    have hv : ∀ (qs : List ℕ) (names : List String), names.length = qs.length →
        Hit.Valid ⟨names, true, grouped names parts others false, grouped names parts others true, parts.map (·.2) ++ others.toList, (1, 1)⟩ W →
        (choose W side qs (words names parts others)).Valid := fun qs names hn h => by
      have h1 := h.2
      simp only at h1
      norm_num at h1
      refine ⟨fun o ho => ?_, by rw [choose_sum]; exact h1, by rw [choose_sum]; exact h1⟩
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ho
      refine h.1 x.2 ?_
      unfold words at hx
      rcases List.mem_append.1 hx with hx | hx
      · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
        exact List.mem_append.2 (.inl (List.mem_map.2 ⟨y, hy, rfl⟩))
      · cases others with
        | none => simp at hx
        | some r =>
          obtain ⟨w, _, rfl⟩ := List.mem_map.1 hx
          simp
    cases ha : alone names parts with
    | true =>
      simp only [if_true, Hit.times]
      refine ⟨fun h c hc => ?_, ?_⟩
      · obtain ⟨q, _, rfl⟩ := List.mem_map.1 hc
        exact hv [q] [""] rfl h
      · rw [← List.map_const', List.map_map]
        exact List.map_congr_left fun q _ => choose_some rfl
    | false =>
      have hn : names.length = qs.length := hn.resolve_left fun h => by simp [alone, h] at ha
      simp only [Hit.times]
      refine ⟨fun h c hc => ?_, by simp [choose_some hn]⟩
      obtain rfl := List.mem_singleton.1 hc
      exact hv qs names hn h

end LogicalQ.Noise
