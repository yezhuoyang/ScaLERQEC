import LogicalQ.BridgeAsked
/-!
# The circuit with noise is that of the memory, for every number of rounds

The kernel compares each of the three parts of the circuit with the same part of the program: the operations, and the time steps.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op)
open Noise (Line Step Lap Laps allOps clean)
variable {n : ℕ}

/-! ## Two parts, one after the other -/

theorem sameList_append {a a' b b' : List Op} (h : sameList a a' = true) (h' : sameList b b' = true) : sameList (a ++ b) (a' ++ b') = true := by
  simp only [sameList, Bool.and_eq_true, decide_eq_true_eq] at h h' ⊢
  exact ⟨by simp [h.1, h'.1], by rw [List.zip_append h.1, List.all_append, h.2, h'.2]; rfl⟩
theorem sameOps_append {a a' b b' : List Op} (h : sameOps n a a' = true) (h' : sameOps n b b' = true) : sameOps n (a ++ b) (a' ++ b') = true := by
  simp only [sameOps, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h h' ⊢
  obtain ⟨⟨⟨l, m⟩, i⟩, q⟩ := h
  obtain ⟨⟨⟨l', m'⟩, i'⟩, q'⟩ := h'
  refine ⟨⟨⟨by simp [l, l'], ?_⟩, fun o ho => ?_⟩, fun x hx => ?_⟩
  · rw [List.filter_append, List.filter_append]; exact sameList_append m m'
  · simp only [List.mem_append] at ho
    rcases ho with (ho | ho) | (ho | ho)
    · exact i o (List.mem_append_left _ ho)
    · exact i' o (List.mem_append_left _ ho)
    · exact i o (List.mem_append_right _ ho)
    · exact i' o (List.mem_append_right _ ho)
  · rw [List.filter_append, List.filter_append]; exact sameList_append (q x hx) (q' x hx)

namespace Experiment
theorem inTime_ne : ∀ c : List (Line × Step), inTime c ≠ []
  | [] => by simp [inTime]
  | (l, s) :: c => by
    have ih := inTime_ne c
    cases l <;> simp only [inTime] <;> first | exact List.cons_ne_nil _ _ | (cases h : inTime c with | nil => exact absurd h ih | cons => simp)
theorem inTime_append (c' : List (Line × Step)) : ∀ (c : List (Line × Step)) (T : List (List Op)), inTime c = T ++ [[]] → inTime (c ++ c') = T ++ inTime c'
  | [], T, h => by
    obtain rfl : T = [] := by cases T with
      | nil => rfl
      | cons a T => simp [inTime] at h
    rfl
  | (l, s) :: c, T, h => by
    by_cases tick : l = .tick
    · subst tick
      simp only [inTime] at h
      cases T with
      | nil => exact absurd (List.cons.inj h).2 (inTime_ne c)
      | cons a T =>
        simp only [List.cons_append, List.cons.injEq] at h
        obtain ⟨rfl, h⟩ := h
        rw [List.cons_append, inTime, inTime_append c' c T h]; rfl
    · have step : ∀ c, inTime ((l, s) :: c) = match inTime c with | [] => [] | o :: l => (allOps [s] ++ o) :: l := fun c => by cases l <;> first | rfl | exact absurd rfl tick
      rw [step] at h
      rw [List.cons_append, step]
      cases hc : inTime c with
      | nil => exact absurd hc (inTime_ne c)
      | cons o r =>
        rw [hc] at h
        simp only at h
        cases T with
        | nil =>
          obtain ⟨e, rfl⟩ := List.cons.inj h
          obtain ⟨e1, rfl⟩ := List.append_eq_nil_iff.1 e
          rw [inTime_append c' c [] (by rw [hc]; rfl)]
          cases hc' : inTime c' with
          | nil => exact absurd hc' (inTime_ne c')
          | cons o' r' => simp [e1]
        | cons a T =>
          simp only [List.cons_append, List.cons.injEq] at h
          obtain ⟨rfl, h⟩ := h
          rw [inTime_append c' c (o :: T) (by rw [hc, h]; rfl)]; rfl

/-- These lines are these time steps of the program: `ops` has the operations of each one. -/
def Like (n : ℕ) (ops : List (List Op)) (c : List Line) (s : List Step) : Prop :=
  sameOps n (ops.map joined).flatten (allOps s) = true ∧ plain c = true ∧ sameTime (n := n) [⟨ops.map joined, none, none⟩] (c.zip s) = true ∧ c.length = s.length
instance (ops : List (List Op)) (c : List Line) (s : List Step) : Decidable (Like n ops c s) := by unfold Like; infer_instance

theorem Like.nil : Like n [] [] [] := by refine ⟨?_, rfl, ?_, rfl⟩ <;> simp [sameOps, sameList, allOps, sameTime, inTime]

theorem time_split {A : List (List Op)} {c : List (Line × Step)} (h : sameTime (n := n) [⟨A, none, none⟩] c = true) :
    ∃ T, inTime c = T ++ [[]] ∧ T.length = A.length ∧ ∀ x ∈ T.zip A, sameOps n x.1 x.2 = true := by
  simp only [sameTime, List.flatMap_cons, List.flatMap_nil, List.append_nil, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.length_append, List.length_singleton] at h
  obtain ⟨len, all⟩ := h
  have e := List.dropLast_append_getLast (inTime_ne c)
  have len' : (inTime c).dropLast.length = A.length := by rw [List.length_dropLast]; omega
  rw [← e, List.zip_append len'] at all
  have last := all ((inTime c).getLast (inTime_ne c), []) (by simp)
  have : (inTime c).getLast (inTime_ne c) = [] := by
    simp only [sameOps, Bool.and_eq_true, decide_eq_true_eq] at last
    exact List.length_eq_zero_iff.1 last.1.1.1
  exact ⟨_, by rw [← this]; exact e.symm, len', fun x hx => all x (List.mem_append_left _ hx)⟩
theorem time_join {A T : List (List Op)} {c : List (Line × Step)} (e : inTime c = T ++ [[]]) (len : T.length = A.length) (all : ∀ x ∈ T.zip A, sameOps n x.1 x.2 = true) :
    sameTime (n := n) [⟨A, none, none⟩] c = true := by
  simp only [sameTime, List.flatMap_cons, List.flatMap_nil, List.append_nil, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.length_append, List.length_singleton]
  rw [e, List.zip_append len]
  refine ⟨by simp [len], fun x hx => ?_⟩
  rcases List.mem_append.1 hx with hx | hx
  · exact all x hx
  · obtain rfl := List.mem_singleton.1 hx; simp [sameOps, sameList]

theorem Like.append {A B : List (List Op)} {c c' : List Line} {s s' : List Step} (h : Like n A c s) (h' : Like n B c' s') : Like n (A ++ B) (c ++ c') (s ++ s') := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  obtain ⟨h1', h2', h3', h4'⟩ := h'
  refine ⟨?_, ?_, ?_, by simp [h4, h4']⟩
  · rw [List.map_append, List.flatten_append, Noise.allOps_append]; exact sameOps_append h1 h1'
  · simp only [plain, List.any_append, Bool.not_or, Bool.and_eq_true] at h2 h2' ⊢; exact ⟨h2, h2'⟩
  · obtain ⟨T, e, len, all⟩ := time_split h3
    obtain ⟨T', e', len', all'⟩ := time_split h3'
    rw [List.zip_append h4, List.map_append]
    refine time_join (T := T ++ T') (by rw [inTime_append _ _ _ e, e', List.append_assoc]) (by simp only [List.length_append, len, len']) fun x hx => ?_
    rw [List.zip_append len] at hx
    exact (List.mem_append.1 hx).elim (all x) (all' x)
theorem Like.rounds {A : List (List Op)} {c : List Line} {s : List Step} (h : Like n A c s) : ∀ k, Like n (List.replicate k A).flatten (List.replicate k c).flatten (List.replicate k s).flatten
  | 0 => .nil
  | k + 1 => by simp only [List.replicate_succ, List.flatten_cons]; exact h.append (h.rounds k)
end Experiment

namespace Stored
variable {S : Stored n} {w : Local} {k : ℕ}

/-- **What the kernel checks about the circuit**: each part does what the same part of the program does, and the noise model allows the range. -/
structure Runs (S : Stored n) (w : Local) : Prop where
  right : S.laps.right n = true
  first : Experiment.Like n w.a.ops (clean S.laps.first.lines) S.laps.first.does
  round : Experiment.Like n w.b.ops (clean S.laps.round.lines) S.laps.round.does
  last : Experiment.Like n w.c.ops (clean S.laps.last.lines) S.laps.last.does
  model : ((S.at_ 0).complete && ((S.at_ 0).allowed && !(S.at_ 0).marks)) = true
  resting : S.resting = List.range n

theorem clean_rounds (l : List Noise.Noisy) : ∀ k, clean (List.replicate k l).flatten = (List.replicate k (clean l)).flatten
  | 0 => rfl
  | k + 1 => by simp only [List.replicate_succ, List.flatten_cons, Noise.clean_append, clean_rounds l k]

/-- **The circuit is that of the memory**, for every number of rounds. -/
theorem same_eq (h : S.Fits w) (r : S.Runs w) (k : ℕ) : (S.at_ k).same (S.laps.given k) = true := by
  have like := r.first.append ((r.round.rounds k).append r.last)
  obtain ⟨l1, l2, l3, l4⟩ := like
  have model := r.model
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at model
  have names : (S.at_ k).named = true := by
    rw [Experiment.named, before_eq h, Experiment.after, outputs_eq h, size_eq h]; rfl
  have cleaned : clean (Noise.unroll (S.laps.circuit k)) = clean S.laps.first.lines ++ ((List.replicate k (clean S.laps.round.lines)).flatten ++ clean S.laps.last.lines) := by
    rw [Laps.unrolled, Noise.clean_append, Noise.clean_append]
    rw [clean_rounds]
  have steps := Laps.steps_right (k := k) r.right
  have marks : (S.at_ k).marks = false := model.2.2
  rw [Experiment.same]
  simp only [names, show (S.at_ k).complete = true from model.1, show (S.at_ k).allowed = true from model.2.1, show (S.at_ k).partly = false from rfl, show (S.at_ k).resting = List.range n from r.resting,
    course_eq h, show (S.at_ k).circuit = S.laps.circuit k from rfl, steps, marks, Bool.true_and, Bool.not_false, Bool.true_or, decide_true]
  rw [cleaned]
  have second : ∀ (c : List Line) (s : List Step), c.length = s.length → (c.zip s).map (·.2) = s := fun c s e => List.map_snd_zip (le_of_eq e.symm)
  have first' : ∀ (c : List Line) (s : List Step), c.length = s.length → (c.zip s).map (·.1) = c := fun c s e => List.map_fst_zip (le_of_eq e)
  rw [Bool.and_eq_true]
  constructor
  · simp only [Experiment.fits, told, List.isEmpty_nil, if_true, Bool.and_eq_true, Experiment.placed, Bool.false_eq_true, if_false]
    refine ⟨⟨?_, trivial⟩, ?_⟩
    · rw [second _ (S.laps.does k) l4]; exact l1
    · rw [first' _ (S.laps.does k) l4]; exact l2
  · rw [Bool.or_eq_true]; exact .inr l3
end Stored
end LogicalQ
