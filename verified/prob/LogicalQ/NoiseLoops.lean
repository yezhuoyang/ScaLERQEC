import LogicalQ.NoiseFits
/-!
# One time step after the other, and each loop once

A rule looks at one time step and not further, so a circuit has the noise of a model if each of its time steps has.  In a loop with a `TICK`, all
rounds have the same time steps, up to the first one, which begins before the loop.  So the check does not depend on the number of rounds.

This page does not have to be read: Lean checks it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise

/-! ## Later in the circuit it is the same -/

def Gap.later (k : ℕ) (g : Gap) : Gap := ⟨g.line + k, g.inside⟩
def Source.later (k : ℕ) : Source → Source
  | fault gap qs most outcomes => fault (gap.later k) qs most outcomes
  | wrong line group p => wrong (line + k) group p
  | pair gap qs line group p => pair (gap.later k) qs (line + k) group p
  | erased gap qs p outcomes => erased (gap.later k) qs p outcomes
def Bit.later (k : ℕ) : Bit → Bit
  | x gap q => x (gap.later k) q
  | z gap q => z (gap.later k) q
  | result line group => result (line + k) group
  | report gap q => report (gap.later k) q
def Placed.later (k : ℕ) (s : Placed) : Placed := ⟨s.site, s.before.later k, s.after.later k, s.result.later k⟩

theorem Instruction.sources_later (k : ℕ) (gap : Gap) (what : Instruction) (groups : List (List ℕ)) :
    what.sources (gap.later k) groups = (what.sources gap groups).map (·.later k) := by
  simp [sources, Source.later]

theorem sources_later (k : ℕ) (c : List Noisy) (i : ℕ) : sources c (i + k) = (sources c i).map (·.later k) := by
  induction c generalizing i with
  | nil => rfl
  | cons l c ih =>
    cases l with
    | line l => simp only [sources, ← ih]; congr 1; omega
    | noise what groups =>
      simp only [sources, List.map_append, ← ih]
      rw [← Instruction.sources_later]; rfl
    | reads p g groups inside =>
      simp only [sources, List.map_append, ← ih]
      rw [show i + k + 1 = i + 1 + k by omega]
      congr 1
      congr 1
      · cases p <;> simp [Source.later]
      · rw [List.map_flatMap]
        exact List.flatMap_congr fun x _ => Instruction.sources_later k ⟨i, true⟩ x.1 x.2
    | uniform p g groups =>
      have e : i + k + 1 = i + 1 + k := by omega
      simp only [sources, List.map_append, ← ih, e, List.map_map]
      rfl
    | erase p parts others groups heralds =>
      simp only [sources, List.map_append, ← ih, List.map_map]
      rfl

theorem Line.placed_later (k : ℕ) (l : Line) (i : ℕ) : l.placed (i + k) = (l.placed i).map (·.later k) := by
  cases l with
  | op g groups ideal =>
    cases ideal
    · simp only [placed, List.map_flatMap, List.map_map]
      refine List.flatMap_congr fun x _ => List.map_congr_left fun h _ => ?_
      simp only [Function.comp_apply, Placed.later, Gap.later, Bit.later]
      split_ifs <;> simp [show i + k + 1 = i + 1 + k by omega]
    · rfl
  | mark name groups => simp [placed, Placed.later, Gap.later, Bit.later, show i + k + 1 = i + 1 + k by omega]
  | _ => rfl

theorem placed_later (k : ℕ) (resting : List ℕ) (c step : List Line) (i : ℕ) :
    placed resting c step (i + k) = (placed resting c step i).map (·.later k) := by
  induction c generalizing step i with
  | nil => rfl
  | cons l c ih =>
    have e : i + k + 1 = i + 1 + k := by omega
    cases l with
    | tick =>
      simp only [placed, List.map_append, List.map_map, e, ih]
      rfl
    | _ => simp only [placed, List.map_append, e, ih, Line.placed_later]

theorem Placed.gap_later (k : ℕ) (s : Placed) (side : Side) : (s.later k).gap side = (s.gap side).later k := by
  cases side <;> rfl

theorem Channel.sources_later (k : ℕ) (D : Data) (s : Placed) (basis : Letter) (names : List String) (side : Side) (c : Channel) :
    c.sources D (s.later k) basis names side = (c.sources D s basis names side).map (List.map (·.later k)) := by
  have hs : (s.later k).site = s.site := rfl
  cases c with
  | wrong r =>
    have hr : (s.later k).result = s.result.later k := rfl
    simp only [sources, hs, hr]
    cases s.result <;> simp [Bit.later, Source.later]
  | uniform r =>
    have hr : (s.later k).result = s.result.later k := rfl
    simp only [sources, hs, hr]
    cases s.result <;> simp [Bit.later, Source.later, Placed.later]
  | choice parts others =>
    simp only [sources, hs, Placed.gap_later]
    split_ifs <;> simp [Source.later]
  | _ => simp [sources, hs, Placed.gap_later, Source.later]

section Gather
variable {α β γ : Type*}

theorem gather_map (f : α → Option (List β)) (g : γ → α) (l : List γ) : gather f (l.map g) = gather (fun x => f (g x)) l := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, gather, ih]

theorem map_gather (f : α → Option (List β)) (φ : β → γ) (l : List α) :
    gather (fun a => (f a).map (List.map φ)) l = (gather f l).map (List.map φ) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [gather, ih]
    cases f a <;> cases gather f l <;> simp

theorem gather_append {f : α → Option (List β)} {l l' : List α} {x y : List β} (h : gather f l = some x) (h' : gather f l' = some y) :
    gather f (l ++ l') = some (x ++ y) := by
  induction l generalizing x with
  | nil => simp only [gather, Option.some.injEq] at h; subst h; exact h'
  | cons a l ih =>
    rw [gather] at h
    split at h
    · rename_i u v h1 h2
      simp only [Option.some.injEq] at h
      subst h
      rw [List.cons_append, gather, h1, ih h2, List.append_assoc]
    · cases h
end Gather

theorem Model.sourcesOf_later (k : ℕ) (M : Model) (D : Data) (s : Placed) (a : Ask) :
    M.sourcesOf D (s.later k) a = (M.sourcesOf D s a).map (List.map (·.later k)) := by
  have hs : (s.later k).site = s.site := rfl
  unfold sourcesOf
  simp only [hs, Channel.sources_later, map_gather]
  split
  · rfl
  · split <;> rfl
  · split_ifs <;> rfl

theorem Model.sources_later (k : ℕ) (M : Model) (D : Data) (S : List Placed) :
    M.sources D (S.map (·.later k)) = (M.sources D S).map (List.map (·.later k)) := by
  unfold sources
  rw [gather_map, ← map_gather]
  congr 1
  funext s
  have hs : (s.later k).site = s.site := rfl
  rw [hs, show M.sourcesOf D (s.later k) = fun a => (M.sourcesOf D s a).map (List.map (·.later k)) from funext fun a => M.sourcesOf_later k D s a]
  split_ifs
  · rfl
  · exact map_gather ..

theorem Source.tidy_later (k : ℕ) (s : Source) : (s.later k).tidy = s.tidy.later k := by cases s <;> rfl

/-! ## One step after the other -/

theorem clean_append (a b : List Noisy) : clean (a ++ b) = clean a ++ clean b := by
  induction a with
  | nil => rfl
  | cons l a ih => cases l <;> simp [clean, ih]

theorem sources_append (a b : List Noisy) (i : ℕ) : sources (a ++ b) i = sources a i ++ sources b (i + (clean a).length) := by
  induction a generalizing i with
  | nil => rfl
  | cons l a ih =>
    have e : i + ((clean a).length + 1) = i + 1 + (clean a).length := by omega
    cases l <;> simp only [List.cons_append, sources, clean, ih, List.length_cons, List.append_assoc, e]

/-- A report is not later than its step. -/
theorem report_le {c : List Noisy} {i : ℕ} {x : Gap × ℕ} (h : x ∈ (sources c i).filterMap Source.report) : x.1.line ≤ i + (clean c).length := by
  have no : ∀ {l : List Source}, (∀ s ∈ l, s.report = none) → x ∉ l.filterMap Source.report := fun hl hx => by
    obtain ⟨s, hs, h1⟩ := List.mem_filterMap.1 hx
    rw [hl s hs] at h1; cases h1
  have fault : ∀ (gap : Gap) (what : Instruction) groups, ∀ s ∈ what.sources gap groups, s.report = none := fun gap what groups s hs => by
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hs; rfl
  induction c generalizing i with
  | nil => simp [sources] at h
  | cons l c ih =>
    cases l with
    | line l => have := ih h; simp only [clean, List.length_cons]; omega
    | noise what groups =>
      rw [sources, List.filterMap_append] at h
      exact ih ((List.mem_append.1 h).resolve_left (no (fault _ _ _)))
    | reads p g groups inside =>
      rw [sources, List.filterMap_append, List.filterMap_append] at h
      have := ih ((List.mem_append.1 h).resolve_left fun h => (List.mem_append.1 h).elim
        (no fun s hs => by
          obtain ⟨_, _, hs⟩ := List.mem_flatMap.1 hs
          obtain ⟨_, _, rfl⟩ := List.mem_map.1 hs; rfl)
        (no fun s hs => by
          obtain ⟨x, _, hs⟩ := List.mem_flatMap.1 hs
          exact fault _ _ _ s hs))
      simp only [clean, List.length_cons]; omega
    | uniform p g groups =>
      rw [sources, List.filterMap_append] at h
      have := ih ((List.mem_append.1 h).resolve_left (no fun s hs => by obtain ⟨_, _, rfl⟩ := List.mem_map.1 hs; rfl))
      simp only [clean, List.length_cons]; omega
    | erase p parts others groups heralds =>
      rw [sources, List.filterMap_append] at h
      rcases List.mem_append.1 h with h | h
      · obtain ⟨s, hs, h1⟩ := List.mem_filterMap.1 h
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hs
        cases h1
        exact Nat.le_add_right _ _
      · exact ih h

/-- Reports of different steps are different. -/
theorem reported_append {a b : List Noisy} (h : Reported (a ++ [.line .tick])) (h' : Reported b) : Reported (a ++ .line .tick :: b) := by
  have e : a ++ .line .tick :: b = (a ++ [.line .tick]) ++ b := by simp
  have e1 : clean (a ++ [Noisy.line .tick]) = clean a ++ [.tick] := clean_append ..
  refine ⟨fun l hl => ?_, ?_⟩
  · rw [e] at hl
    exact (List.mem_append.1 hl).elim (h.1 l) (h'.1 l)
  · have later : (sources b (0 + (clean (a ++ [Noisy.line .tick])).length)).filterMap Source.report =
        ((sources b).filterMap Source.report).map fun x => (x.1.later (clean (a ++ [Noisy.line .tick])).length, x.2) := by
      rw [sources_later, List.filterMap_map, List.map_filterMap]
      congr 1
      funext s
      cases s <;> rfl
    rw [e, sources_append, List.filterMap_append, later]
    refine List.Nodup.append h.2 (h'.2.map fun x y h => ?_) fun x hx hy => ?_
    · obtain ⟨⟨l, i⟩, q⟩ := x
      obtain ⟨⟨l', i'⟩, q'⟩ := y
      simp only [Gap.later, Prod.mk.injEq, Gap.mk.injEq] at h ⊢
      exact ⟨⟨by omega, h.1.2⟩, h.2⟩
    · obtain ⟨y, _, rfl⟩ := List.mem_map.1 hy
      have h1 : sources (a ++ [Noisy.line .tick]) = sources a := by rw [sources_append]; simp [sources]
      rw [h1] at hx
      have := report_le hx
      rw [e1] at this
      simp only [Gap.later, List.length_append, List.length_singleton] at this
      omega

theorem placed_append (resting : List ℕ) (a b step : List Line) (i : ℕ) :
    placed resting (a ++ .tick :: b) step i = placed resting (a ++ [.tick]) step i ++ placed resting b [] (i + (a.length + 1)) := by
  induction a generalizing step i with
  | nil => simp [placed]
  | cons l a ih =>
    have e : i + 1 + (a.length + 1) = i + ((l :: a).length + 1) := by simp only [List.length_cons]; omega
    cases l <;> simp only [List.cons_append, placed, ih, List.append_assoc, e]

theorem Model.fits_append {M : Model} {D : Data} {resting : List ℕ} {a b : List Noisy} (h : M.fits D resting (a ++ [.line .tick]) = true)
    (h' : M.fits D resting b = true) : M.fits D resting (a ++ .line .tick :: b) = true := by
  have e : a ++ .line .tick :: b = (a ++ [.line .tick]) ++ b := by simp
  have e1 : clean (a ++ [Noisy.line .tick]) = clean a ++ [.tick] := clean_append ..
  have e2 : clean (a ++ .line .tick :: b) = clean a ++ .tick :: clean b := clean_append ..
  unfold fits at h h' ⊢
  rw [Bool.and_eq_true] at h h' ⊢
  obtain ⟨h1, h2⟩ := h
  obtain ⟨h3, h4⟩ := h'
  rw [Bool.and_eq_true] at h1 h3 ⊢
  refine ⟨⟨by rw [e, clean_append, List.all_append, h1.1, h3.1]; rfl, decide_eq_true (reported_append (of_decide_eq_true h1.2) (of_decide_eq_true h3.2))⟩, ?_⟩
  split at h2
  · rename_i x hx
    split at h4
    · rename_i y hy
      have h5 : M.sources D (placed resting (clean b) [] ((clean a).length + 1)) = some (y.map (·.later ((clean a).length + 1))) := by
        have h := placed_later ((clean a).length + 1) resting (clean b) [] 0
        rw [Nat.zero_add] at h
        rw [h, M.sources_later, hy]; rfl
      have h6 : M.sources D (placed resting (clean (a ++ .line .tick :: b))) = some (x ++ y.map (·.later ((clean a).length + 1))) := by
        rw [e2, placed_append, Nat.zero_add]
        rw [e1] at hx
        exact gather_append hx h5
      rw [h6]
      simp only [List.isPerm_iff] at h2 h4 ⊢
      rw [e, sources_append, List.map_append, List.map_append]
      refine h2.append ?_
      rw [e1, List.length_append, List.length_singleton, Noise.sources_later, List.map_map, List.map_map]
      have h7 := h4.map (·.later ((clean a).length + 1))
      simp only [List.map_map, Function.comp_def, ← Source.tidy_later] at h7
      exact h7
    · cases h4
  · cases h2

/-- The time steps that end with a `TICK`.  `step` is what has already happened in the first one. -/
def closed (step : List Noisy) : List Noisy → List (List Noisy)
  | [] => []
  | .line .tick :: c => (step ++ [.line .tick]) :: closed [] c
  | l :: c => closed (step ++ [l]) c

/-- What is after the last `TICK`. -/
def pending (step : List Noisy) : List Noisy → List Noisy
  | [] => step
  | .line .tick :: c => pending [] c
  | l :: c => pending (step ++ [l]) c

theorem Model.fits_steps {M : Model} {D : Data} {resting : List ℕ} {step c : List Noisy} (h : ∀ s ∈ closed step c, M.fits D resting s = true)
    (h' : M.fits D resting (pending step c) = true) : M.fits D resting (step ++ c) = true := by
  induction c generalizing step with
  | nil => simpa using h'
  | cons l c ih =>
    by_cases hl : l = .line .tick
    · subst hl
      exact fits_append (h _ List.mem_cons_self) (ih (step := []) (fun s hs => h s (List.mem_cons_of_mem _ hs)) h')
    · have e1 : closed step (l :: c) = closed (step ++ [l]) c := by
        rw [closed]; exact hl
      have e2 : pending step (l :: c) = pending (step ++ [l]) c := by
        rw [pending]; exact hl
      rw [e1] at h
      rw [e2] at h'
      simpa using ih h h'

theorem closed_append (step a b : List Noisy) : closed step (a ++ b) = closed step a ++ closed (pending step a) b := by
  induction a generalizing step with
  | nil => rfl
  | cons l a ih =>
    by_cases hl : l = .line .tick
    · subst hl; simp [closed, pending, ih]
    · rw [List.cons_append, closed, closed, pending, ih] <;> exact hl

theorem pending_append (step a b : List Noisy) : pending step (a ++ b) = pending (pending step a) b := by
  induction a generalizing step with
  | nil => rfl
  | cons l a ih =>
    by_cases hl : l = .line .tick
    · subst hl; simp [pending, ih]
    · rw [List.cons_append, pending, pending, ih] <;> exact hl

/-! ## Loops -/

section Loop
variable {body : List Noisy} (h : .line .tick ∈ body)
include h

theorem pending_eq (step step' : List Noisy) : pending step body = pending step' body := by
  induction body generalizing step step' with
  | nil => simp at h
  | cons l c ih =>
    by_cases hl : l = .line .tick
    · subst hl; rfl
    · rw [pending, pending]
      · exact ih ((List.mem_cons.1 h).resolve_left fun h => hl h.symm) ..
      · exact hl
      · exact hl

theorem closed_tail (step step' : List Noisy) : (closed step body).tail = (closed step' body).tail := by
  induction body generalizing step step' with
  | nil => simp at h
  | cons l c ih =>
    by_cases hl : l = .line .tick
    · subst hl; rfl
    · rw [closed, closed]
      · exact ih ((List.mem_cons.1 h).resolve_left fun h => hl h.symm) ..
      · exact hl
      · exact hl

theorem closed_mem (step step' : List Noisy) {s : List Noisy} (hs : s ∈ closed step' body) : s ∈ closed step body ∨ s ∈ (closed step' body).take 1 := by
  cases e : closed step' body with
  | nil => simp [e] at hs
  | cons a l =>
    rw [e] at hs
    rcases List.mem_cons.1 hs with rfl | hs
    · simp
    · left
      have := closed_tail h step step'
      rw [e, List.tail_cons] at this
      exact List.mem_of_mem_tail (this ▸ hs)

theorem pending_loop (step : List Noisy) (n : ℕ) : pending step (List.replicate (n + 1) body).flatten = pending step body := by
  induction n generalizing step with
  | zero => simp
  | succ n ih => rw [List.replicate_succ, List.flatten_cons, pending_append, ih, pending_eq h _ step]

theorem closed_loop (step : List Noisy) (n : ℕ) {s : List Noisy} (hs : s ∈ closed step (List.replicate n body).flatten) :
    s ∈ closed step body ∨ s ∈ (closed (pending step body) body).take 1 := by
  induction n generalizing step with
  | zero => simp [closed] at hs
  | succ n ih =>
    rw [List.replicate_succ, List.flatten_cons, closed_append] at hs
    rcases List.mem_append.1 hs with hs | hs
    · exact .inl hs
    · rcases ih _ hs with hs | hs
      · exact closed_mem h step _ hs
      · right; rwa [pending_eq h (pending step body) step] at hs
end Loop

/-- The time steps that have to be checked.  A loop with a `TICK` needs one round, and the first time step of the next one. -/
def toCheck (step : List Noisy) : List Part → List (List Noisy)
  | [] => [step]
  | p :: c =>
    if 2 ≤ p.times ∧ .line .tick ∈ p.lines then
      closed step p.lines ++ ((closed (pending step p.lines) p.lines).take 1 ++ toCheck (pending step p.lines) c)
    else closed step (List.replicate p.times p.lines).flatten ++ toCheck (pending step (List.replicate p.times p.lines).flatten) c

theorem toCheck_right (c : List Part) (step : List Noisy) : (∀ s ∈ closed step (unroll c), s ∈ toCheck step c) ∧ pending step (unroll c) ∈ toCheck step c := by
  induction c generalizing step with
  | nil => simp [unroll, closed, pending, toCheck]
  | cons p c ih =>
    have e : unroll (p :: c) = (List.replicate p.times p.lines).flatten ++ unroll c := rfl
    rw [e, closed_append, pending_append, toCheck]
    split_ifs with h
    · obtain ⟨h1, h2⟩ := h
      have e2 : pending step (List.replicate p.times p.lines).flatten = pending step p.lines := by
        obtain ⟨n, hn⟩ : ∃ n, p.times = n + 1 := ⟨p.times - 1, by omega⟩
        rw [hn, pending_loop h2]
      rw [e2]
      refine ⟨fun s hs => ?_, List.mem_append_right _ (List.mem_append_right _ (ih _).2)⟩
      rcases List.mem_append.1 hs with hs | hs
      · rcases closed_loop h2 _ _ hs with hs | hs
        · exact List.mem_append_left _ hs
        · exact List.mem_append_right _ (List.mem_append_left _ hs)
      · exact List.mem_append_right _ (List.mem_append_right _ ((ih _).1 s hs))
    · refine ⟨fun s hs => ?_, List.mem_append_right _ (ih _).2⟩
      rcases List.mem_append.1 hs with hs | hs
      · exact List.mem_append_left _ hs
      · exact List.mem_append_right _ ((ih _).1 s hs)

/-- **The check of a circuit with loops.** -/
def Model.fitsAll (M : Model) (D : Data) (resting : List ℕ) (circuit : List Part) : Bool := (toCheck [] circuit).all (M.fits D resting)

/-- **If it says yes, the circuit has the noise of the model**, in every round of its loops. -/
theorem Model.fitsAll_right {M : Model} {D : Data} {resting : List ℕ} {circuit : List Part} (h : M.fitsAll D resting circuit = true) :
    M.IsNoiseOf D resting (unroll circuit) := by
  have h1 := List.all_eq_true.1 h
  obtain ⟨h2, h3⟩ := toCheck_right circuit []
  exact fits_right (fits_steps (step := []) (fun s hs => h1 s (h2 s hs)) (h1 _ h3))

end LogicalQ.Noise
