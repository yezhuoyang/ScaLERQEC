import LogicalQ.NoiseCases
/-!
# A false promise has a small example

`Model.small`: if a model does not keep its promises, then a circuit with at most three lines shows it, for some values of the parameters.  (`total ≤ e`
is a promise about one circuit, so it is not meant here.)  So nothing true is out of reach because a circuit is large: what is left is a finite list of
inequalities between numbers.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-! ## Where a place comes from -/

theorem mem_sites {resting : List ℕ} {c : List Line} {l : Line} (hl : l ∈ c) {s : Site} (hs : s ∈ l.sites) : ∀ step, s ∈ sites resting c step := by
  induction c with
  | nil => cases hl
  | cons l' c ih =>
    intro step
    rcases List.mem_cons.1 hl with rfl | h
    · cases l with
      | tick => simp [Line.sites] at hs
      | _ => exact List.mem_append_left _ hs
    · cases l' <;> exact List.mem_append_right _ (ih h _)

theorem of_sites {resting : List ℕ} {c : List Line} {s : Site} : ∀ step, s ∈ sites resting c step →
    (∃ l ∈ c, s ∈ l.sites) ∨ ∃ step', (∀ l ∈ step', l ∈ step ∨ l ∈ c) ∧ s ∈ rest resting step' := by
  induction c with
  | nil => intro step hs; simp [sites] at hs
  | cons l c ih =>
    intro step hs
    have go : ∀ step', (∀ l' ∈ step', l' ∈ step ∨ l' = l) → s ∈ sites resting c step' →
        (∃ l' ∈ l :: c, s ∈ l'.sites) ∨ ∃ step', (∀ l' ∈ step', l' ∈ step ∨ l' ∈ l :: c) ∧ s ∈ rest resting step' := fun step' h h' => by
      rcases ih step' h' with ⟨l', hl, h1⟩ | ⟨step'', h1, h2⟩
      · exact .inl ⟨l', List.mem_cons_of_mem _ hl, h1⟩
      · refine .inr ⟨step'', fun l' hl => ?_, h2⟩
        rcases h1 l' hl with h3 | h3
        · exact (h l' h3).imp id fun h => List.mem_cons.2 (.inl h)
        · exact .inr (List.mem_cons_of_mem _ h3)
    cases l with
    | tick =>
      rcases List.mem_append.1 hs with hs | hs
      · exact .inr ⟨step, fun _ h => .inl h, hs⟩
      · exact go [] (by simp) hs
    | _ =>
      rcases List.mem_append.1 hs with hs | hs
      · exact .inl ⟨_, List.mem_cons_self, hs⟩
      · exact go _ (fun l' h => (List.mem_append.1 h).imp id List.mem_singleton.1) hs

theorem op_of {l : Line} {x : Gate × ℕ} (hx : x ∈ l.during) : ∃ groups qs, l = .op x.1 groups false ∧ qs ∈ groups ∧ x.2 = qs.length := by
  match l with
  | .op g groups false =>
    obtain ⟨qs, hqs, rfl⟩ := List.mem_map.1 hx
    exact ⟨groups, qs, rfl, hqs, rfl⟩
  | .op _ _ true | .tick | .mark _ _ | .note => simp [Line.during] at hx

namespace Model
variable {M : Model} {V : Values}

/-! ## Places for which the rules say the same -/

/-- The same question, or two time steps in which the same rule counts for idle qubits. -/
def Same (M : Model) (V : Values) (qs : List ℕ) (a a' : Ask) : Prop :=
  a = a' ∨ ∃ l l', a = .idle l ∧ a' = .idle l' ∧ M.first V qs a = M.first V qs a'

theorem Same.answer {qs : List ℕ} {a a' : Ask} (h : M.Same V qs a a') : M.answer V qs a = M.answer V qs a' := by
  rcases h with rfl | ⟨l, l', rfl, rfl, h⟩
  · rfl
  · rw [answer_eq, answer_eq, h]
    cases M.first V qs (.idle l') <;> rfl

/-- What `Accepts` says about one question. -/
def Fine' (M : Model) (V : Values) (qs : List ℕ) (a : Ask) : Prop :=
  (∀ g h, a = .op g h → g.takes qs.length ∧ (M.first V qs a).isSome) ∧
  ∀ r ∈ M.first V qs a, ∀ h ∈ r.happens, h.counts r.spot.names a → h.channel.possible a r.qubits qs.length

theorem Same.fine {qs : List ℕ} {a a' : Ask} (h : M.Same V qs a a') (hf : M.Fine' V qs a) : M.Fine' V qs a' := by
  rcases h with rfl | ⟨l, l', rfl, rfl, h⟩
  · exact hf
  · refine ⟨fun _ _ h => (nomatch h), fun r hr b hb hc => ?_⟩
    have := hf.2 r (h ▸ hr) b hb rfl
    revert this
    cases b.channel <;> exact id

/-- A small circuit with a place for which the rules say the same. -/
def Small (M : Model) (V : Values) (s : Site) : Prop := ∃ resting c, resting.length ≤ 1 ∧ c.length ≤ 3 ∧ M.Accepts V (sites resting c) ∧
  ∃ s' ∈ sites resting c, s'.qubits = s.qubits ∧ M.choices V s' = M.choices V s

theorem small_line {S : List Site} (hA : M.Accepts V S) {s : Site} {l : Line} (hs : s ∈ l.sites) (hl : ∀ t ∈ l.sites, t ∈ S) : M.Small V s := by
  have h : ∀ t, t ∈ sites [] [l] ↔ t ∈ l.sites := fun t => by cases l <;> simp [sites, Line.sites, rest]
  exact ⟨[], [l], by simp, by simp, fun t ht => hA t (hl t ((h t).1 ht)), s, (h s).2 hs, rfl, rfl⟩

/-- A qubit that rests, in a time step with one operation or two. -/
theorem small_rest {S : List Site} (hA : M.Accepts V S) {s : Site} (hs : s ∈ S) {q : ℕ} (hq : s.qubits = [q]) {step : List Line} (hstep : step.length ≤ 2)
    (hline : ∀ l ∈ step, ∀ t ∈ l.sites, t ∈ S) (hnot : ∀ l ∈ step, l ≠ .tick) {asks : List Ask} (hr : rest [q] step = [⟨asks, [q]⟩])
    (hsame : List.Forall₂ (M.Same V [q]) s.asks asks) : M.Small V s := by
  have key : ∀ (c : List Line) (st : List Line), (∀ l ∈ c, l ≠ .tick) → sites [q] (c ++ [.tick]) st = c.flatMap Line.sites ++ rest [q] (st ++ c) := fun c => by
    induction c with
    | nil => intro st _; simp [sites]
    | cons l c ih =>
      intro st h
      have h1 := ih (st ++ [l]) fun l' hl => h l' (List.mem_cons_of_mem _ hl)
      cases l with
      | tick => exact absurd rfl (h _ List.mem_cons_self)
      | _ => simp only [List.cons_append, sites, h1, List.flatMap_cons, List.append_assoc, List.nil_append]
  have hall : sites [q] (step ++ [.tick]) = step.flatMap Line.sites ++ [⟨asks, [q]⟩] := by rw [key step [] hnot, List.nil_append, hr]
  have hf := hA s hs
  rw [hq] at hf
  refine ⟨[q], step ++ [.tick], by simp, by rw [List.length_append, List.length_singleton]; omega, ?_, ⟨asks, [q]⟩, by rw [hall]; simp, hq.symm, ?_⟩
  · rw [hall]
    intro t ht
    rcases List.mem_append.1 ht with ht | ht
    · obtain ⟨l, hl, h⟩ := List.mem_flatMap.1 ht
      exact hA t (hline l hl t h)
    · obtain rfl := List.mem_singleton.1 ht
      have h2 : ∀ a ∈ asks, ∃ a' ∈ s.asks, M.Same V [q] a' a := fun a ha => by
        obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ha
        exact ⟨s.asks[i]'(hsame.length_eq ▸ hi), List.getElem_mem _, hsame.get (hsame.length_eq ▸ hi) hi⟩
      refine ⟨⟨by simp, fun name hn => ?_⟩, fun a ha => ?_⟩
      · obtain ⟨a', ha', h3⟩ := h2 _ hn
        rcases h3 with rfl | ⟨_, _, _, h3, _⟩
        · have := hf.1.2 name ha'; rwa [hq] at this
        · cases h3
      · obtain ⟨a', ha', h3⟩ := h2 a ha
        exact h3.fine (hf.2 a' ha')
  · unfold choices
    rw [hq]
    show asks.flatMap (M.answer V [q]) = _
    clear hr hall hf
    generalize s.asks = l at hsame ⊢
    induction hsame with
    | nil => rfl
    | cons h _ ih => rw [List.flatMap_cons, List.flatMap_cons, ih, h.answer]

/-- **Every place has a small circuit.** -/
theorem small_of {resting : List ℕ} {c : List Line} (hA : M.Accepts V (sites resting c)) {s : Site} (hs : s ∈ sites resting c) : M.Small V s := by
  have group : ∀ {g : Gate} {groups : List (List ℕ)} {qs : List ℕ}, .op g groups false ∈ c → qs ∈ groups → ∀ t ∈ (Line.op g [qs]).sites, t ∈ sites resting c :=
    fun hl hqs t ht => by
      refine mem_sites hl ?_ []
      simp only [Line.sites, List.flatMap_cons, List.flatMap_nil, List.append_nil] at ht
      exact List.mem_flatMap.2 ⟨_, hqs, ht⟩
  rcases of_sites [] hs with ⟨l, hl, h⟩ | ⟨step, hstep, h⟩
  · match l with
    | .op g groups false =>
      obtain ⟨qs, hqs, h1⟩ := List.mem_flatMap.1 (show s ∈ groups.flatMap _ from h)
      exact small_line hA (l := .op g [qs]) (by simpa [Line.sites] using h1) (group hl hqs)
    | .mark name groups =>
      obtain ⟨qs, hqs, rfl⟩ := List.mem_map.1 (show s ∈ groups.map _ from h)
      refine small_line hA (l := .mark name [qs]) (by simp [Line.sites]) fun t ht => mem_sites hl ?_ []
      obtain rfl : t = _ := by simpa [Line.sites] using ht
      exact h
    | .op _ _ true | .tick | .note => simp [Line.sites] at h
  · have hstep : ∀ l ∈ step, l ∈ c := fun l hl => (hstep l hl).elim (fun h => by cases h) id
    unfold rest at h
    dsimp only at h
    split_ifs at h with h0
    · cases h
    obtain ⟨q, _, hq⟩ := List.mem_filterMap.1 h
    -- one operation of the time step
    have one : ∀ x ∈ step.flatMap Line.during, ∃ qs, x.2 = qs.length ∧ (∀ t ∈ (Line.op x.1 [qs]).sites, t ∈ sites resting c) ∧
        (∀ p ∈ qs, p ∈ step.flatMap Line.busy) ∧ (x.1.reads = true → ∀ p ∈ qs, p ∈ step.flatMap Line.read) := fun x hx => by
      obtain ⟨l, hl, hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨groups, qs, rfl, hqs, h2⟩ := op_of hx
      refine ⟨qs, h2, group (hstep _ hl) hqs, fun p hp => List.mem_flatMap.2 ⟨_, hl, List.mem_flatten.2 ⟨qs, hqs, hp⟩⟩, fun hr p hp =>
        List.mem_flatMap.2 ⟨_, hl, ?_⟩⟩
      simp only [Line.read, hr, if_true]
      exact List.mem_flatten.2 ⟨qs, hqs, hp⟩
    obtain ⟨l, hl, h1⟩ := first_idle (M := M) V [q] (step.flatMap Line.during)
    by_cases b1 : q ∈ step.flatMap Line.busy <;> by_cases b2 : (step.flatMap Line.during).any (·.1.reads) = true ∧ q ∉ step.flatMap Line.read
    · -- it only waits
      rw [if_pos b1, if_pos b2] at hq
      simp only [List.nil_append, reduceCtorEq, if_false, Option.some.injEq] at hq
      obtain ⟨y, hy, hr⟩ := List.any_eq_true.1 b2.1
      obtain ⟨qs, _, h3, _, h4⟩ := one y hy
      have hn : q ∉ qs := fun h => b2.2 (h4 hr q h)
      refine small_rest hA hs (by rw [← hq]) (step := [.op .H [[q]] true, .op y.1 [qs]]) (by simp) ?_ (by simp) (asks := [.wait]) ?_ ?_
      · intro l hl t ht
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
        rcases hl with rfl | rfl
        · simp [Line.sites] at ht
        · exact h3 t ht
      · simp [rest, Line.during, Line.busy, Line.read, hr, hn]
      · rw [← hq]; exact .cons (.inl rfl) .nil
    · rw [if_pos b1, if_neg b2] at hq; simp at hq
    · -- it is idle and waits
      rw [if_neg b1, if_pos b2] at hq
      simp only [List.cons_append, List.nil_append, reduceCtorEq, if_false, Option.some.injEq] at hq
      obtain ⟨y, hy, hr⟩ := List.any_eq_true.1 b2.1
      obtain ⟨qs, e1, h3, h3', _⟩ := one y hy
      have hn : q ∉ qs := fun h => b1 (h3' q h)
      rcases hl with rfl | ⟨x, hx, rfl⟩
      · refine small_rest hA hs (by rw [← hq]) (step := [.op y.1 [qs]]) (by simp) ?_ (by simp) (asks := [.idle [y], .wait]) ?_ ?_
        · intro l hl t ht
          obtain rfl := List.mem_singleton.1 hl
          exact h3 t ht
        · simp [rest, Line.during, Line.busy, Line.read, hr, hn, ← e1]
        · rw [← hq]; exact .cons (.inr ⟨_, _, rfl, rfl, (h1 [y] (by simp) (by simpa using hy)).symm⟩) (.cons (.inl rfl) .nil)
      · obtain ⟨qs', e2, h4, h4', _⟩ := one x hx
        have hn' : q ∉ qs' := fun h => b1 (h4' q h)
        refine small_rest hA hs (by rw [← hq]) (step := [.op y.1 [qs], .op x.1 [qs']]) (by simp) ?_ (by simp) (asks := [.idle [y, x], .wait]) ?_ ?_
        · intro l hl t ht
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
          rcases hl with rfl | rfl
          · exact h3 t ht
          · exact h4 t ht
        · by_cases hr' : x.1.reads = true <;> simp [rest, Line.during, Line.busy, Line.read, hr, hr', hn, hn', ← e1, ← e2]
        · rw [← hq]
          exact .cons (.inr ⟨_, _, rfl, rfl, (h1 [y, x] (by simp) (by simp [List.cons_subset, hx, hy])).symm⟩) (.cons (.inl rfl) .nil)
    · -- it is idle
      rw [if_neg b1, if_neg b2] at hq
      simp only [List.append_nil, reduceCtorEq, if_false, Option.some.injEq] at hq
      have calm : ∀ x ∈ step.flatMap Line.during, x.1.reads = false := fun x hx => by
        by_contra h2
        refine b2 ⟨List.any_eq_true.2 ⟨x, hx, by simpa using h2⟩, fun h3 => b1 ?_⟩
        obtain ⟨l, hl, h3⟩ := List.mem_flatMap.1 h3
        refine List.mem_flatMap.2 ⟨l, hl, ?_⟩
        match l with
        | .op g groups false =>
          simp only [Line.read] at h3
          split_ifs at h3
          · exact h3
          · simp at h3
        | .op _ _ true | .tick | .mark _ _ | .note => simp [Line.read] at h3
      rcases hl with rfl | ⟨x, hx, rfl⟩
      · refine small_rest hA hs (by rw [← hq]) (step := []) (by simp) (by simp) (by simp) (asks := [.idle []]) (by simp [rest]) ?_
        rw [← hq]; exact .cons (.inr ⟨_, _, rfl, rfl, (h1 [] (by simp) (by simp)).symm⟩) .nil
      · obtain ⟨qs, e1, h3, h3', _⟩ := one x hx
        have hn : q ∉ qs := fun h => b1 (h3' q h)
        refine small_rest hA hs (by rw [← hq]) (step := [.op x.1 [qs]]) (by simp) ?_ (by simp) (asks := [.idle [x]]) ?_ ?_
        · intro l hl t ht
          obtain rfl := List.mem_singleton.1 hl
          exact h3 t ht
        · simp [rest, Line.during, Line.busy, Line.read, calm x hx, hn, ← e1]
        · rw [← hq]; exact .cons (.inr ⟨_, _, rfl, rfl, (h1 [x] (by simp) (by simpa using hx)).symm⟩) .nil

/-! ## False promises -/

/-- A circuit and values that show that a promise is wrong. -/
def Shows (M : Model) (V : Values) (resting : List ℕ) (c : List Line) : Prop := M.InRange V ∧ M.Accepts V (sites resting c) ∧
  ¬((∀ s ∈ sites resting c, ∀ c ∈ M.choices V s, c.Valid) ∧ ∀ p ∈ M.promises, p.Holds V (M.noise V (sites resting c)))

theorem promised_iff : M.Promised ↔ ¬∃ V resting c, M.Shows V resting c := by
  unfold Promised Shows
  push Not
  exact ⟨fun h V r c hV => h V hV r c, fun h V hV r c => h V r c hV⟩

/-- What is wrong at one place. -/
def Bad (M : Model) (V : Values) (w : ℕ) (cs : List Choice) : Prop := (¬∀ c ∈ cs, c.Valid) ∨
  (∃ e, .each e ∈ M.promises ∧ e.at (V.let_ "w" w) < any cs) ∨ (∃ zero, .ideal zero ∈ M.promises ∧ (∀ x ∈ zero, V.number x = 0) ∧ any cs ≠ 0) ∨
  ∃ e, .unreported e ∈ M.promises ∧ e.at (V.let_ "w" w) < silent cs

theorem bad_shows {resting : List ℕ} {c : List Line} (hV : M.InRange V) (hA : M.Accepts V (sites resting c)) {s : Site} (hs : s ∈ sites resting c)
    (h : M.Bad V s.qubits.length (M.choices V s)) : M.Shows V resting c := by
  refine ⟨hV, hA, fun ⟨hv, hp⟩ => ?_⟩
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hs
  have hv' : ∀ i : Fin (sites resting c).length, ∀ d ∈ M.choices V (sites resting c)[i], d.Valid := fun i => hv _ (List.getElem_mem i.2)
  rcases h with h | ⟨e, he, h⟩ | ⟨zero, hz, h0, h⟩ | ⟨e, he, h⟩
  · exact h (hv _ hs)
  · exact absurd ((each_iff hv' fun w => e.at (V.let_ "w" w)).1 (hp _ he) ⟨i, hi⟩) (not_le.2 h)
  · exact h ((ideal_iff hv').1 (hp _ hz h0) ⟨i, hi⟩)
  · exact absurd ((unreported_iff hv' fun w => e.at (V.let_ "w" w)).1 (hp _ he) ⟨i, hi⟩) (not_le.2 h)

theorem shows_bad {resting : List ℕ} {c : List Line} (ht : ∀ e, .total e ∉ M.promises) (h : M.Shows V resting c) :
    ∃ s ∈ sites resting c, M.Bad V s.qubits.length (M.choices V s) := by
  obtain ⟨_, hA, h⟩ := h
  by_contra hn
  push Not at hn
  have hv : ∀ s ∈ sites resting c, ∀ c ∈ M.choices V s, c.Valid := fun s hs => by
    by_contra h1; exact hn s hs (.inl h1)
  have hv' : ∀ i : Fin (sites resting c).length, ∀ d ∈ M.choices V (sites resting c)[i], d.Valid := fun i => hv _ (List.getElem_mem i.2)
  have tame : ∀ i : Fin (sites resting c).length, ∀ d ∈ M.choices V (sites resting c)[i], ∀ o ∈ d.outcomes, ∀ a ∈ o.1,
      a.isPauli ∧ ∀ q ∈ a.qubits, q ∈ (sites resting c)[i].qubits := fun i d hd => by
    rw [choices_asked] at hd
    obtain ⟨x, _, hx⟩ := List.mem_flatMap.1 hd
    exact x.tame _ _ d hx
  refine h ⟨hv, fun p hp => ?_⟩
  match p with
  | .range _ _ | .assumed _ => trivial
  | .independent => exact independent_of _
  | .local => exact local_of fun i d hd o ho a ha => (tame i d hd o ho a ha).2
  | .pauli => exact pauli_of fun i d hd o ho a ha => (tame i d hd o ho a ha).1
  | .total e => exact absurd hp (ht e)
  | .each e =>
    refine (each_iff hv' fun w => e.at (V.let_ "w" w)).2 fun i => ?_
    by_contra h1
    exact hn _ (List.getElem_mem i.2) (.inr (.inl ⟨e, hp, not_le.1 h1⟩))
  | .unreported e =>
    refine (unreported_iff hv' fun w => e.at (V.let_ "w" w)).2 fun i => ?_
    by_contra h1
    exact hn _ (List.getElem_mem i.2) (.inr (.inr (.inr ⟨e, hp, not_le.1 h1⟩)))
  | .ideal zero =>
    intro h0
    refine (ideal_iff hv').2 fun i => ?_
    by_contra h1
    exact hn _ (List.getElem_mem i.2) (.inr (.inr (.inl ⟨zero, hp, h0, h1⟩)))

/-- **A false promise has a small example**: a circuit with at most three lines, in which at most one qubit has noise while it rests. -/
theorem small (ht : ∀ e, .total e ∉ M.promises) (h : ¬M.Promised) :
    ∃ V resting c, resting.length ≤ 1 ∧ c.length ≤ 3 ∧ M.Shows V resting c := by
  rw [promised_iff, not_not] at h
  obtain ⟨V, resting, c, h⟩ := h
  obtain ⟨s, hs, hb⟩ := shows_bad ht h
  obtain ⟨resting', c', h1, h2, h3, s', hs', h4, h5⟩ := small_of h.2.1 hs
  exact ⟨V, resting', c', h1, h2, bad_shows h.1 h3 hs' (by rw [h4, h5]; exact hb)⟩
end Model
end LogicalQ.Noise
