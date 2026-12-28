import LerProof.Source
/-!
# Each instruction and its reduction move every difference in the same way

`line_same` is about one instruction without its noise, and `line_outcome` says where its noise goes: behind the instruction, also if the reduction has
it in the middle.
-/
namespace LerProof.Born
open ScalerCore.Clifford (Factor Product Pos Frame run step put after)
open ScalerCore.Clifford.Frame (ofProduct ofRec keep)

/-! ## Noise behind the operations -/

/-- No noise. -/
def clean : Op → Bool
  | .noise _ => false
  | _ => true

/-- No noise and no result. -/
def still : Op → Bool
  | .noise _ | .M _ _ => false
  | _ => true

theorem clean_of_still {ops : List Op} (h : ops.all still = true) : ops.all clean = true :=
  List.all_eq_true.2 fun op hop => by have := List.all_eq_true.1 h op hop; cases op <;> first | rfl | cases this

theorem still_of_unitary {ops : List Op} (h : ops.all unitary = true) : ops.all still = true :=
  List.all_eq_true.2 fun op hop => by have := List.all_eq_true.1 h op hop; cases op <;> first | rfl | cases this

variable {den : Nat} {F : PauliFrame → Rat}

theorem outcome_clean {ops : List Op} (h : ops.all clean = true) (rest : List Op) (s : PauliFrame) :
    outcome den F (ops ++ rest) s = outcome den F rest (spreads ops s) := by
  induction ops generalizing s with
  | nil => rfl
  | cons op ops ih =>
    rw [List.all_cons, Bool.and_eq_true] at h
    cases op <;> first | exact ih h.2 _ | cases h.1

theorem still_hit {ops : List Op} (h : ops.all still = true) {a : Fault} (ha : a.x = [] ∧ a.z = []) (s : PauliFrame) :
    spreads ops (s.hit a) = (spreads ops s).hit a := by
  induction ops generalizing s with
  | nil => rfl
  | cons op ops ih =>
    rw [List.all_cons, Bool.and_eq_true] at h
    have one : op.spread (s.hit a) = (op.spread s).hit a := by
      cases op <;> first | (simp only [Op.spread, PauliFrame.hit, ha.1, ha.2, invert]; done) | cases h.1
    show spreads ops (op.spread (s.hit a)) = _
    rw [one, ih h.2]; rfl

theorem oneOf_move {G G' : PauliFrame → Rat} {s s' : PauliFrame} (none : G s = G' s') {l : List Fault} (one : ∀ a ∈ l, G (s.hit a) = G' (s'.hit a))
    (rest : Rat) : oneOf den G s l rest = oneOf den G' s' l rest := by
  induction l generalizing rest with
  | nil => rw [oneOf, oneOf, none]
  | cons a l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at one
    rw [oneOf, oneOf, one.1, ih one.2]

theorem spreads_noise (l : List Fault) (s : PauliFrame) : spreads (noiseOf l) s = s := by cases l <;> rfl

theorem outcome_block {before behind : List Op} {faults : List Fault} (h₁ : before.all clean = true) (h₂ : behind.all still = true)
    (h₃ : behind = [] ∨ ∀ a ∈ faults, a.x = [] ∧ a.z = []) (rest : List Op) (s : PauliFrame) :
    outcome den F (before ++ noiseOf faults ++ behind ++ rest) s =
      oneOf den (outcome den F rest) (spreads (before ++ noiseOf faults ++ behind) s) faults 1 := by
  rw [List.append_assoc, List.append_assoc, outcome_clean h₁, spreads_append, spreads_append, spreads_noise]
  cases faults with
  | nil =>
    rw [oneOf, Rat.one_mul]
    exact outcome_clean (clean_of_still h₂) rest _
  | cons a l =>
    show oneOf den (outcome den F (behind ++ rest)) (spreads before s) (a :: l) 1 = _
    refine oneOf_move (outcome_clean (clean_of_still h₂) rest _) (fun b hb => ?_) 1
    rw [outcome_clean (clean_of_still h₂)]
    rcases h₃ with rfl | h₃
    · rfl
    · rw [still_hit h₂ (h₃ b hb)]

/-! ## The parts of a reduction -/

theorem turn_unitary (a : Factor) : (turn a).all unitary = true := by
  unfold turn; split
  · split <;> rfl
  · rfl

theorem turns_unitary (P : Product) : (P.flatMap turn).all unitary = true := by
  rw [List.all_flatMap]; exact List.all_eq_true.2 fun a _ => turn_unitary a

theorem enter_unitary (P : Product) (last : Factor) : (enter P last).all unitary = true := by
  rw [enter, List.all_append, turns_unitary, List.all_map]; simp [Function.comp_def, unitary]

theorem leave_unitary (P : Product) (last : Factor) : (leave P last).all unitary = true := by
  rw [leave, List.all_append, turns_unitary, List.all_map]; simp [Function.comp_def, unitary]

theorem fromLast_unitary (P : Product) : (fromLast P).all unitary = true := by
  unfold fromLast; split
  · rfl
  · exact leave_unitary _ _

/-- A product that is not empty has a last factor. -/
theorem last_of {P : Product} (h : P ≠ []) : ∃ (Q : Product) (last : Factor), P = Q ++ [last] := ⟨P.dropLast, P.getLast h, (List.dropLast_concat_getLast h).symm⟩

theorem toLast_eq (Q : Product) (last : Factor) (act : Nat → Op) : toLast (Q ++ [last]) act = enter Q last ++ [act last.qubit] := by
  simp [toLast]

theorem fromLast_eq (Q : Product) (last : Factor) : fromLast (Q ++ [last]) = leave Q last := by simp [fromLast]

/-- Behind a reset, `turn` has nothing to move. -/
theorem reset_turn {a : Factor} (h : a.x = true ∨ a.z = true) (s : PauliFrame) :
    spreads (.R a.qubit :: turn a) s = ⟨put s.x a.qubit false, put s.z a.qubit false, s.m⟩ := by
  show spreads (turn a) ((Op.R a.qubit).spread s) = _
  rw [spreads_turn h]
  simp only [turnedAll, Op.spread, PauliFrame.mk.injEq, and_true, at?, List.find?_cons, List.find?_nil]
  constructor <;> funext i <;> by_cases e : i = a.qubit
  · subst e; simp [put, turned]
  · have : (a.qubit == i) = false := beq_eq_false_iff_ne.2 fun h => e h.symm
    simp [put, e, this]
  · subst e; simp [put, turned]
  · have : (a.qubit == i) = false := beq_eq_false_iff_ne.2 fun h => e h.symm
    simp [put, e, this]

/-- A measurement of a product, its noise apart. -/
theorem measure_moves {Q : Product} {last : Factor} (h : Proper (Q ++ [last])) (r : Nat) {s : PauliFrame} {f : Frame} (hx : s.x = f.x) (hz : s.z = f.z) :
    spreads (leave Q last) (spreads (enter Q last ++ [.M last.qubit r]) s) =
      ⟨s.x, s.z, fun j => if j = r then s.m r ^^ Product.anti (Q ++ [last]) f else s.m j⟩ := by
  have there := leave_enter h s false fun j => if j = r then s.m r ^^ Product.anti (Q ++ [last]) f else s.m j
  simp only [Bool.xor_false, Bool.false_and, ite_self] at there
  rw [← there, spreads_append]
  obtain ⟨ex, em⟩ := enter_x h hx hz
  show spreads (leave Q last) ((Op.M last.qubit r).spread (spreads (enter Q last) s)) = _
  rw [Op.spread, ex, em]

/-! ## One instruction -/

theorem ofProduct_recs (P : Product) (i : Nat) : (ofProduct P).recs i = false := by
  induction P with
  | nil => rfl
  | cons a P ih =>
    show (ScalerCore.Clifford.Frame.ofFactor a ^^^ ofProduct P).recs i = false
    rw [(ScalerCore.Clifford.Frame.xor_apply _ _ _).2.2.1, ih]
    simp [ScalerCore.Clifford.Frame.ofFactor]

theorem record_same {r : Nat} {s : PauliFrame} {f : Frame} {m : Nat → Bool} (b : Bool) (same : Same s f m) :
    (fun j => if j = r then s.m r ^^ b else s.m j) = fun j => (f ^^^ keep b (ofRec r)).recs j ^^ m j := by
  funext j
  rw [same.m]
  by_cases e : j = r
  · subst e; simp; ac_rfl
  · simp [e]

/-- **Each instruction moves every difference as its reduction does.** -/
theorem line_same {n : Nat} {l : Line} (h : l.Fits n) {p : Pos} {s : PauliFrame} {f : Frame} {m : Nat → Bool} (same : Same s f m) :
    Same (spreads (l.reduce p.recs) s) (run 0 l.steps p f) m := by
  obtain ⟨hs, hl⟩ := h
  rw [Line.reduce, spreads_append, spreads_append, spreads_noise, ← spreads_append]
  cases l with
  | gate1 g q =>
    obtain ⟨hg, one, -⟩ : (ScalerCore.Clifford.Op.gate1 g q).physical n := hs _ (by simp [Line.steps])
    obtain ⟨ops, e, -, moves⟩ := gate1_moves hg one q
    simp only [Line.before, Line.behind, e, Option.getD_some, List.append_nil]
    exact moves p same
  | gate2 g a b =>
    obtain ⟨hg, two, ab, -⟩ : (ScalerCore.Clifford.Op.gate2 g a b).physical n := hs _ (by simp [Line.steps])
    obtain ⟨ops, e, -, moves⟩ := gate2_moves hg two ab
    simp only [Line.before, Line.behind, e, Option.getD_some, List.append_nil]
    exact moves p same
  | spp dag P =>
    obtain ⟨Q, last, rfl⟩ := last_of hl.1
    simp only [Line.before, Line.behind, List.append_nil, toLast_eq, fromLast_eq, spreads_append]
    have there := leave_enter hl.2 s (Product.anti (Q ++ [last]) f) s.m
    obtain ⟨ex, em⟩ := enter_x hl.2 same.x same.z
    have act : spreads [.S last.qubit] (spreads (enter Q last) s) = ⟨(spreads (enter Q last) s).x,
        fun i => if i = last.qubit then (spreads (enter Q last) s).z i ^^ Product.anti (Q ++ [last]) f else (spreads (enter Q last) s).z i, s.m⟩ := by
      show (Op.S last.qubit).spread _ = _
      rw [Op.spread, ex, em]
      congr 1; funext i; split
      · next e => rw [e]
      · rfl
    rw [act, there]
    constructor
    · show _ = (f ^^^ keep _ _).x
      funext i; simp [same.x]
    · show _ = (f ^^^ keep _ _).z
      funext i; simp [same.z]
    · show _ = fun i => (f ^^^ keep _ _).recs i ^^ m i
      funext i; simp [same.m]
  | reset a =>
    obtain ⟨ok, -⟩ : (ScalerCore.Clifford.Op.reset a).physical n := hs _ (by simp [Line.steps])
    simp only [Line.before, Line.behind, List.append_nil]
    rw [reset_turn (by simpa using ok)]
    exact ⟨by rw [same.x]; rfl, by rw [same.z]; rfl, by rw [same.m]; rfl⟩
  | measure neg P w =>
    obtain ⟨Q, last, rfl⟩ := last_of hl.1
    simp only [Line.before, Line.behind, toLast_eq, fromLast_eq]
    rw [spreads_append, measure_moves hl.2 p.recs same.x same.z, record_same _ same]
    refine ⟨?_, ?_, rfl⟩
    · show _ = (f ^^^ keep _ _).x
      funext i; simp [same.x]
    · show _ = (f ^^^ keep _ _).z
      funext i; simp [same.z]
  | measureReset neg a w =>
    have one : Proper ([] ++ [a]) := ⟨by simp, by simpa using hl⟩
    simp only [Line.before, Line.behind]
    rw [spreads_append, reset_turn hl]
    have ex := (enter_x one same.x same.z).1
    rw [show enter [] a = turn a by simp [enter]] at ex
    have hm : spreads (turn a ++ [.M a.qubit p.recs]) s = (Op.M a.qubit p.recs).spread (turnedAll [a] s) := by
      rw [spreads_append, spreads_turn hl]; rfl
    have far : ∀ i, i ≠ a.qubit → at? [a] i = none := fun i e => at?_none (by simpa using e)
    rw [spreads_turn hl] at ex
    rw [hm]
    constructor
    · show put (turnedAll [a] s).x a.qubit false = put (f ^^^ keep _ _).x a.qubit false
      funext i; by_cases e : i = a.qubit
      · simp [put, e]
      · simp [put, e, turnedAll, far i e, same.x]
    · show put (turnedAll [a] s).z a.qubit false = put (f ^^^ keep _ _).z a.qubit false
      funext i; by_cases e : i = a.qubit
      · simp [put, e]
      · simp [put, e, turnedAll, far i e, same.z]
    · show (fun j => if j = p.recs then s.m p.recs ^^ (turnedAll [a] s).x a.qubit else s.m j) = _
      rw [ex, record_same _ same]; rfl
  | pad v w => exact same
  | noise faults => exact same

theorem clean_getD {ops : Option (List Op)} (h : ∀ l, ops = some l → l.all unitary = true) : (ops.getD []).all clean = true := by
  cases ops with
  | none => rfl
  | some l => exact clean_of_still (still_of_unitary (h l rfl))

/-- **Its noise acts behind the instruction**, also where the reduction has it in the middle. -/
theorem line_outcome {n : Nat} {l : Line} (h : l.Fits n) (r : Nat) (rest : List Op) (s : PauliFrame) :
    outcome den F (l.reduce r ++ rest) s = oneOf den (outcome den F rest) (spreads (l.reduce r) s) (l.faults r) 1 := by
  have record : ∀ p, ∀ a ∈ wrongly r p, a.x = [] ∧ a.z = [] := fun p a ha => by
    unfold wrongly at ha
    split at ha
    · cases ha
    · rw [List.mem_singleton] at ha; subst ha; exact ⟨rfl, rfl⟩
  have to : ∀ (P : Product) (act : Nat → Op), (∀ q, clean (act q) = true) → (toLast P act).all clean = true := fun P act ok => by
    unfold toLast; split
    · rfl
    · rw [List.all_append, clean_of_still (still_of_unitary (enter_unitary _ _))]; simp [ok]
  have back := fun P => still_of_unitary (fromLast_unitary P)
  have reset := fun a : Factor => (show (Op.R a.qubit :: turn a).all still = true by
    rw [List.all_cons, still_of_unitary (turn_unitary a)]; rfl)
  refine outcome_block ?_ ?_ ?_ rest s
  · cases l with
    | gate1 g q =>
      obtain ⟨hg, one, -⟩ : (ScalerCore.Clifford.Op.gate1 g q).physical n := h.1 _ (by simp [Line.steps])
      obtain ⟨ops, e, u, -⟩ := gate1_moves hg one q
      exact clean_getD fun l hl => by rw [e] at hl; cases hl; exact u
    | gate2 g a b =>
      obtain ⟨hg, two, ab, -⟩ : (ScalerCore.Clifford.Op.gate2 g a b).physical n := h.1 _ (by simp [Line.steps])
      obtain ⟨ops, e, u, -⟩ := gate2_moves hg two ab
      exact clean_getD fun l hl => by rw [e] at hl; cases hl; exact u
    | spp dag P => exact (List.all_append ..).trans (by rw [to P .S fun _ => rfl, clean_of_still (back P)]; rfl)
    | reset a => exact clean_of_still (reset a)
    | measure neg P w => exact to P (fun q => .M q r) fun _ => rfl
    | measureReset neg a w => exact (List.all_append ..).trans (by rw [clean_of_still (still_of_unitary (turn_unitary a))]; rfl)
    | pad v w => rfl
    | noise faults => rfl
  · cases l with
    | measure neg P w => exact back P
    | measureReset neg a w => exact reset a
    | _ => rfl
  · cases l with
    | measure neg P w => exact .inr (record w)
    | measureReset neg a w => exact .inr (record w)
    | _ => exact .inl rfl

end LerProof.Born
