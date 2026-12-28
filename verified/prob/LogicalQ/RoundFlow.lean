import LogicalQ.FinalState
import LogicalQ.RoundFast
/-!
# The table of a program with a loop

    for t ∈ {0..N − 1} { round } ;  rest

`Turn.flow` finds the table of errors for this circuit and an event at its end.  The kernel goes back through the event, through `rest`, and through **one** round.
`Turn.flow_right`: this is `Asked.table` of the whole circuit.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

theorem lookTo_seen (D : ℕ) (tail : List Op) (c : List Step) : ∀ p, lookTo D tail c p =
    seen D c p (goBack D tail (after (allOps c) p) {}).2 ++ [⟨(goBack D tail (after (allOps c) p) {}).2, {}, []⟩] := by
  induction c with
  | nil => exact fun _ => rfl
  | cons s c ih =>
    intro p
    have q : after (allOps (s :: c)) p = after (allOps c) (after s.second (after s.first p)) := by rw [allOps_cons, after_append, after_append]
    rw [lookTo, ih, seen_head D c _ ⟨_, {}, []⟩, q]; rfl

/-! ## Circuits in parts -/

theorem steps_append {g g' : List (List Op)} {c c' : List Line} {a a' : List Step} (h : steps g c = some a) (h' : steps g' c' = some a') :
    steps (g ++ g') (c ++ c') = some (a ++ a') := by
  induction g generalizing c a with
  | nil => cases c with
    | nil => simp only [steps, Option.some.injEq] at h; subst h; exact h'
    | cons l c => simp [steps] at h
  | cons x g ih => cases c with
    | nil => simp [steps] at h
    | cons l c =>
      simp only [steps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨s, hs, b, hb, rfl⟩ := h
      simp only [List.cons_append, steps, hs, ih hb, Option.bind_some, Option.map_some]

theorem steps_rounds {g : List (List Op)} {round : List Noisy} {c : List Step} (h : steps g (clean round) = some c) (N : ℕ) :
    steps (List.replicate N g).flatten (clean (List.replicate N round).flatten) = some (List.replicate N c).flatten := by
  induction N with
  | zero => rfl
  | succ N ih => simp only [List.replicate_succ, List.flatten_cons, clean_append]; exact steps_append h ih

theorem steps_length : ∀ {g : List (List Op)} {c : List Line} {a : List Step}, steps g c = some a → a.length = c.length := by
  intro g
  induction g with
  | nil => intro c a h; cases c with
    | nil => simp only [steps, Option.some.injEq] at h; subst h; rfl
    | cons l c => simp [steps] at h
  | cons x g ih => intro c a h; cases c with
    | nil => simp [steps] at h
    | cons l c =>
      simp only [steps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨s, -, b, hb, rfl⟩ := h
      simp [ih hb]

theorem after_rounds {c : List Op} {p : Pos} {m k : ℕ} (size : after c p = ⟨p.recs + m, p.dets + k⟩) (N : ℕ) :
    after (rounds c N) p = ⟨p.recs + N * m, p.dets + N * k⟩ := by
  have more : ∀ N t, after (rounds c N) ⟨p.recs + t * m, p.dets + t * k⟩ = ⟨p.recs + (t + N) * m, p.dets + (t + N) * k⟩ := fun N => by
    induction N with
    | zero => exact fun _ => rfl
    | succ N ih =>
      intro t
      rw [rounds, List.replicate_succ, List.flatten_cons, after_append, after_moved, size]
      have := ih (t + 1)
      rw [rounds] at this
      simp only [show p.recs + m + t * m = p.recs + (t + 1) * m by ring, show p.dets + k + t * k = p.dets + (t + 1) * k by ring, this]
      simp only [show t + 1 + N = t + (N + 1) by omega]
  have := more N 0
  simpa using this

theorem mem_rounds {α : Type*} {l : List α} {N : ℕ} {a : α} (h : a ∈ (List.replicate N l).flatten) : a ∈ l := by
  obtain ⟨x, hx, ha⟩ := List.mem_flatten.1 h
  exact (List.eq_of_mem_replicate hx) ▸ ha

/-- A source without a report. -/
theorem reports_none {circuit : List Noisy} (h : ∀ s ∈ sources circuit, s.report = none) : (reports circuit).isEmpty = true := by
  rw [reports, List.isEmpty_iff, List.filterMap_eq_nil_iff]; exact h

theorem Source.later_report {k : ℕ} {s : Source} (h : s.report = none) : (s.later k).report = none := by cases s <;> simp_all [Source.later, Source.report]
theorem Source.later_below {k n : ℕ} {s : Source} (h : s.below n = true) : (s.later k).below n = true := by cases s <;> exact h
theorem Source.among_report {n : ℕ} {s : Source} (h : s.among n = true) : s.report = none := by cases s <;> simp_all [Source.among, Source.report]

/-- What is true for the sources of one round is true for those of all rounds. -/
theorem sources_rounds {round : List Noisy} {P : Source → Prop} (later : ∀ k s, P s → P (s.later k)) (h : ∀ s ∈ sources round, P s) (N : ℕ) :
    ∀ s ∈ sources (List.replicate N round).flatten, P s := by
  induction N with
  | zero => intro s hs; simp [sources] at hs
  | succ N ih =>
    intro s hs
    rw [List.replicate_succ, List.flatten_cons, sources_append, List.mem_append] at hs
    rcases hs with hs | hs
    · exact h s hs
    · rw [sources_later] at hs
      obtain ⟨s', hs', rfl⟩ := List.mem_map.1 hs
      exact later _ _ (ih s' hs')

/-! ## The table -/

/-- These operations are on the qubits `0, …, n - 1`, and none is an error. -/
def sound (n : ℕ) (c : List Op) : Bool := c.all fun op => decide (op.isFault = false ∧ op.physical n)

/-- The loop has the lines `round`, `given` says what they measure, and `N` rounds.  After it come the lines `rest`, which have no noise. -/
def Turn.flow (T : Turn) (A : Asked) (n : ℕ) (start : Start) (N : ℕ) (given : List (List Op)) (round : List Noisy) (more : List (List Op)) (rest : List Noisy)
    (Ps : List Product) : Option (List Fault) :=
  (steps given (clean round)).bind fun c => (steps more (clean rest)).bind fun c' =>
    let last : Pos := ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩
    let stop := after (allOps c') last
    let tail := A.tail Ps stop.recs
    let e := goFlat T.width T.detectors tail stop {}
    let b := goFlat T.width T.detectors (allOps c') last e.2.2
    if decide (T.width = A.bits.length + A.parts.length ∧ T.detectors = A.bits.length ∧ T.qubits = n ∧ T.first = after (start.map fun x => (.pad x.2 : Op))) &&
      (T.ok round c && (e.1 && (b.1 && (T.ends N b.2.2 && (sound n (allOps c) && (sound n (allOps c') && (sound n tail && ((allOps c).all plain && ((allOps c').all plain &&
      (decide (0 < start.length) && (A.fits stop.recs Ps.length && (together Ps && ((sources rest).isEmpty && (sources round).all (·.below n)))))))))))))) then
      some (T.tables N)
    else none

theorem Turn.flow_right {T : Turn} {A : Asked} {n : ℕ} {start : Start} {N : ℕ} {given : List (List Op)} {round : List Noisy} {more : List (List Op)}
    {rest : List Noisy} {Ps : List Product} {X : List Fault} (h : T.flow A n start N given round more rest Ps = some X) :
    A.table n start ((List.replicate N given).flatten ++ more) ((List.replicate N round).flatten ++ rest) Ps = some X := by
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨c', hc', h⟩ := Option.bind_eq_some_iff.1 h
  simp only at h
  split_ifs at h with ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, sound, List.all_eq_true, List.isEmpty_iff] at ok
  obtain ⟨⟨w, d, q, first⟩, hT, e1, b1, ends, s1, s2, s3, p1, p2, some', fits, tog, none, below⟩ := ok
  have size : after (allOps c) T.first = ⟨T.first.recs + T.results, T.first.dets + T.marks⟩ := by
    have := hT
    simp only [Turn.ok, Bool.and_eq_true, decide_eq_true_eq] at this; exact this.1
  have among : ∀ s ∈ sources round, s.among c.length = true := by
    have := hT
    simp only [Turn.ok, Bool.and_eq_true, List.all_eq_true] at this; exact this.2.2.2.2.2.2.2.2.2.1
  have all : steps ((List.replicate N given).flatten ++ more) (clean ((List.replicate N round).flatten ++ rest)) = some ((List.replicate N c).flatten ++ c') := by
    rw [clean_append]; exact steps_append (steps_rounds hc N) hc'
  have ops : allOps ((List.replicate N c).flatten ++ c') = rounds (allOps c) N ++ allOps c' := by rw [allOps_append, allOps_rounds]
  have at1 : after (rounds (allOps c) N) T.first = ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩ := after_rounds size N
  have at2 : after (allOps ((List.replicate N c).flatten ++ c')) T.first = after (allOps c') ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩ := by
    rw [ops, after_append, at1]
  have base : (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps ((List.replicate N c).flatten ++ c'))).recs =
      (after (allOps c') ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩).recs := by rw [after_append, ← first, at2]
  have mem : ∀ op ∈ allOps ((List.replicate N c).flatten ++ c'), op ∈ allOps c ∨ op ∈ allOps c' := fun op h => by
    rw [ops] at h; exact (List.mem_append.1 h).imp mem_rounds id
  have src : sources ((List.replicate N round).flatten ++ rest) = sources (List.replicate N round).flatten := by
    have : sources rest (0 + (clean (List.replicate N round).flatten).length) = [] := by rw [sources_later, none]; rfl
    rw [sources_append, this, List.append_nil]
  rw [Asked.table, all, Option.bind_some]
  simp only [base]
  set stop := after (allOps c') ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩ with hstop
  refine (if_pos ⟨fun op hop => ?_, fun op hop => ?_, some', fits, tog, ?_, ?_⟩).trans ?_
  · rw [← h, src, ← first, lookTo_seen, at2, ← d]
    congr 1
    obtain ⟨-, e2, -⟩ := goFlat_right (w := T.width) .empty e1
    obtain ⟨-, b2, -⟩ := goFlat_right e2 b1
    set s := (goBack T.detectors (A.tail Ps stop.recs) stop {}).2 with hs
    rw [seen_append, allOps_rounds, at1, List.append_assoc]
    obtain ⟨x, l, e⟩ : ∃ x l, seen T.detectors c' ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩ s ++ [⟨s, {}, []⟩] = x :: l :=
      List.exists_cons_of_ne_nil (by simp)
    have head := seen_head T.detectors c' ⟨T.first.recs + N * T.results, T.first.dets + N * T.marks⟩ ⟨s, {}, []⟩ []
    rw [e] at head ⊢
    exact Turn.right hT ends b2 head l 0
  · rcases List.mem_append.1 hop with hop | hop
    · exact (mem op hop).elim (s1 op) (s2 op)
    · exact s3 op hop
  · exact (mem op hop).elim (p1 op) (p2 op)
  · refine reports_none ?_
    rw [src]
    exact sources_rounds (P := fun s => s.report = Option.none) (fun k s => Source.later_report) (fun s hs => Source.among_report (among s hs)) N
  · rw [src, List.all_eq_true]
    exact sources_rounds (P := fun s => s.below n = true) (fun k s => Source.later_below) below N

/-- What the kernel checks: that `flow` finds something.  Then it is the table of one round, moved `0, …, N - 1` times. -/
theorem Turn.flow_tables {T : Turn} {A : Asked} {n : ℕ} {start : Start} {N : ℕ} {given : List (List Op)} {round : List Noisy} {more : List (List Op)}
    {rest : List Noisy} {Ps : List Product} (h : (T.flow A n start N given round more rest Ps).isSome = true) :
    A.table n start ((List.replicate N given).flatten ++ more) ((List.replicate N round).flatten ++ rest) Ps = some (T.tables N) := by
  obtain ⟨X, hX⟩ := Option.isSome_iff_exists.1 h
  have e := hX
  obtain ⟨c, -, e⟩ := Option.bind_eq_some_iff.1 e
  obtain ⟨c', -, e⟩ := Option.bind_eq_some_iff.1 e
  simp only at e
  split_ifs at e
  rw [Option.some.inj e]
  exact Turn.flow_right hX
end LogicalQ.Noise
