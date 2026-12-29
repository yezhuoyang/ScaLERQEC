import LogicalQ.BridgeSame
import LogicalQ.RoundFlow
import LogicalQ.Backwards
/-!
# A program with any number of rounds

`first ; round ; … ; round ; last`, with `k` times the same lines in the middle.  What `Asked.bridge` needs is checked for each of the three parts alone, and then it is true for every `k`:

* `Laps.does`: what the lines do without noise; `Laps.table`: there is a table of the errors.
* `Laps.noise`: the noise is that of the model.
* `Laps.asOps`: the operations of the circuit, one part after the other.
* `Laps.knows`: a comparison of results has the value 0 without errors.  An operator goes back through each part, and between two parts it is `P t`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

/-- Some lines, and the products that they measure if a line does not say it. -/
structure Lap where
  lines : List Noisy
  given : List (List Op)
namespace Lap
/-- What the lines do without noise -/
def does (l : Lap) : List Step := (steps l.given (clean l.lines)).getD []
def ops (l : Lap) : List Op := allOps l.does
/-- How many results the lines have -/
def size (l : Lap) : ℕ := (after l.ops {}).recs
/-- The lines make sense on `n` qubits, and nothing reports an error. -/
def right (n : ℕ) (l : Lap) : Bool := (steps l.given (clean l.lines)).isSome && (sound n l.ops && (l.ops.all plain && (sources l.lines).all fun s => s.report.isNone && s.below n))
theorem right_steps {n : ℕ} {l : Lap} (h : l.right n = true) : steps l.given (clean l.lines) = some l.does := by
  simp only [right, Bool.and_eq_true] at h
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.1 h.1
  rw [does, hc]; rfl
end Lap

/-- `first ; repeat k { round } ; last` -/
structure Laps where
  first : Lap
  round : Lap
  last : Lap
namespace Laps
variable (l : Laps) (k : ℕ)
def circuit : List Part := [⟨1, l.first.lines⟩, ⟨k, l.round.lines⟩, ⟨1, l.last.lines⟩]
def given : List (List Op) := l.first.given ++ ((List.replicate k l.round.given).flatten ++ l.last.given)
def does : List Step := l.first.does ++ ((List.replicate k l.round.does).flatten ++ l.last.does)
def right (n : ℕ) : Bool := l.first.right n && (l.round.right n && l.last.right n)

theorem unrolled : unroll (l.circuit k) = l.first.lines ++ ((List.replicate k l.round.lines).flatten ++ l.last.lines) := by simp [unroll, circuit]

variable {l k} {n : ℕ}
theorem steps_right (ok : l.right n = true) : steps (l.given k) (clean (unroll (l.circuit k))) = some (l.does k) := by
  simp only [right, Bool.and_eq_true] at ok
  rw [unrolled, clean_append, clean_append]
  exact steps_append (Lap.right_steps ok.1) (steps_append (steps_rounds (Lap.right_steps ok.2.1) k) (Lap.right_steps ok.2.2))
theorem ops_eq : allOps (l.does k) = l.first.ops ++ (rounds l.round.ops k ++ l.last.ops) := by
  rw [does, allOps_append, allOps_append, allOps_rounds]; rfl

theorem recs_from (c : List Op) (p : Pos) : (after c p).recs = p.recs + (after c {}).recs := by
  have := after_moved c {} p.recs p.dets
  simp only [Nat.zero_add] at this
  rw [this]; exact Nat.add_comm ..
/-- How many results there are after `k` rounds -/
theorem recs_eq (p : Pos) : (after (allOps (l.does k)) p).recs = p.recs + l.first.size + k * l.round.size + l.last.size := by
  have more : ∀ (k : ℕ) (p : Pos), (after (rounds l.round.ops k) p).recs = p.recs + k * l.round.size := by
    intro k
    induction k with
    | zero => intro p; simp [rounds, after]
    | succ k ih =>
      intro p
      rw [rounds, List.replicate_succ, List.flatten_cons, after_append]
      exact (ih _).trans (by rw [recs_from l.round.ops]; unfold Lap.size; ring)
  rw [ops_eq, after_append, after_append, recs_from l.last.ops, more, recs_from l.first.ops]; rfl

theorem mem_ops (ok : l.right n = true) : ∀ op ∈ allOps (l.does k), (op.isFault = false ∧ op.physical n) ∧ plain op = true := by
  simp only [right, Lap.right, Bool.and_eq_true, sound, List.all_eq_true, decide_eq_true_eq] at ok
  intro op hop
  rw [ops_eq, List.mem_append, List.mem_append] at hop
  rcases hop with h | h | h
  · exact ⟨ok.1.2.1 _ h, ok.1.2.2.1 _ h⟩
  · exact ⟨ok.2.1.2.1 _ (mem_rounds h), ok.2.1.2.2.1 _ (mem_rounds h)⟩
  · exact ⟨ok.2.2.2.1 _ h, ok.2.2.2.2.1 _ h⟩

theorem mem_sources (ok : l.right n = true) : ∀ s ∈ sources (unroll (l.circuit k)), s.report = none ∧ s.below n = true := by
  simp only [right, Lap.right, Bool.and_eq_true, List.all_eq_true, Option.isNone_iff_eq_none] at ok
  have moved : ∀ (j : ℕ) (s : Source), (s.report = none ∧ s.below n = true) → ((s.later j).report = none ∧ (s.later j).below n = true) := fun j s h => ⟨Source.later_report h.1, Source.later_below h.2⟩
  have from' : ∀ {c : List Noisy} (j : ℕ), (∀ s ∈ sources c, s.report = none ∧ s.below n = true) → ∀ s ∈ sources c (0 + j), s.report = none ∧ s.below n = true := fun j h s hs => by
    rw [sources_later] at hs
    obtain ⟨s', hs', rfl⟩ := List.mem_map.1 hs
    exact moved _ _ (h s' hs')
  intro s hs
  rw [unrolled, sources_append, List.mem_append] at hs
  rcases hs with hs | hs
  · exact ok.1.2.2.2 s hs
  · refine from' _ (fun s hs => ?_) s hs
    rw [sources_append, List.mem_append] at hs
    rcases hs with hs | hs
    · exact sources_rounds (P := fun s => s.report = none ∧ s.below n = true) moved ok.2.1.2.2.2 k s hs
    · exact from' _ ok.2.2.2.2.2 s hs

/-- **There is a table of the errors**, for every number of rounds. -/
theorem table (ok : l.right n = true) {A : Asked} {start : Start} (some : 0 < start.length) (fits : A.fits (start.length + l.first.size + k * l.round.size + l.last.size) 0 = true) :
    ∃ T, A.table n start (l.given k) (unroll (l.circuit k)) [] = Option.some T := by
  rw [Asked.table, steps_right ok, Option.bind_some]
  have base : (after (start.map (fun x => (.pad x.2 : Op)) ++ allOps (l.does k)) {}).recs = start.length + l.first.size + k * l.round.size + l.last.size := by
    rw [after_append, recs_eq, after_pads _ (fun op h => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 h; exact ⟨_, rfl⟩)]
    simp
  simp only [base]
  refine ⟨_, if_pos ⟨fun op hop => ?_, fun op hop => (mem_ops ok op hop).2, some, fits, rfl, ?_, ?_⟩⟩
  · rcases List.mem_append.1 hop with hop | hop
    · exact (mem_ops ok op hop).1
    · simp only [Asked.tail, asking, List.map_nil, List.nil_append, List.mem_append, List.mem_map] at hop
      rcases hop with ⟨x, -, rfl⟩ | ⟨x, -, rfl⟩
      · exact ⟨rfl, trivial⟩
      · exact ⟨rfl, by simp [Op.physical]⟩
  · exact reports_none fun s hs => (mem_sources ok s hs).1
  · exact List.all_eq_true.2 fun s hs => (mem_sources ok s hs).2

/-! ## The noise -/

theorem toCheck_times {j k : ℕ} (hj : 2 ≤ j) (hk : 2 ≤ k) {lines : List Noisy} (tick : .line .tick ∈ lines) (step : List Noisy) (more : List Part) :
    toCheck step (⟨j, lines⟩ :: more) = toCheck step (⟨k, lines⟩ :: more) := by simp only [toCheck, hj, hk, tick, and_self, if_true]

theorem toCheck_congr {p : Part} {c c' : List Part} (h : ∀ step, toCheck step c = toCheck step c') (step : List Noisy) : toCheck step (p :: c) = toCheck step (p :: c') := by
  simp only [toCheck, h]

/-- **The noise is that of the model**, for every number of rounds, if it is for one and for two.  Each round has a `tick`. -/
theorem noise {M : Model} {D : Data} {resting : List ℕ} (tick : l.round.lines.contains (.line .tick) = true) (zero : M.fitsAll D resting (l.circuit 0) = true)
    (one : M.fitsAll D resting (l.circuit 1) = true) (two : M.fitsAll D resting (l.circuit 2) = true) : M.IsNoiseOf D resting (unroll (l.circuit k)) := by
  refine Model.fitsAll_right ?_
  match k with
  | 0 => exact zero
  | 1 => exact one
  | k + 2 =>
    have tick : Noisy.line .tick ∈ l.round.lines := by simpa using tick
    have e : ∀ step, toCheck step (l.circuit (k + 2)) = toCheck step (l.circuit 2) := fun step => toCheck_congr (fun _ => toCheck_times (by omega) le_rfl tick _ _) _
    rw [Model.fitsAll, e]; exact two

/-! ## The operations of the circuit -/

section
variable {names : Terms} {L m α β : ℕ}
theorem _root_.LogicalQ.Noise.can_append {a b : List Noisy} {S T : List Step} (h : can names L m α β a S = true) : can names L m α β (a ++ b) (S ++ T) = can names L m α β b T := by
  induction a generalizing S with
  | nil => cases S with
    | nil => rfl
    | cons => cases h
  | cons x a ih => cases x with
    | noise what groups =>
      simp only [can, Bool.and_eq_true] at h
      rw [List.cons_append, can, h.1, ih h.2, Bool.true_and]
    | line x => cases S with
      | nil => cases h
      | cons s S =>
        simp only [can, Bool.and_eq_true] at h
        rw [List.cons_append, List.cons_append, can, ih h.2, h.1.1, h.1.2]; simp
    | reads p g groups inside => cases S with
      | nil => cases h
      | cons s S =>
        simp only [can, Bool.and_eq_true] at h
        rw [List.cons_append, List.cons_append, can, ih h.2, h.1.1.1.1.1, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2]; simp
    | _ => cases h

theorem _root_.LogicalQ.Noise.asOps_append {a b : List Noisy} {S T : List Step} (h : can names L m α β a S = true) : ∀ k, asOps names L (a ++ b) (S ++ T) k =
    asOps names L a S k ++ asOps names L b T (k + (after (allOps S) {}).recs) := by
  induction a generalizing S with
  | nil => cases S with
    | nil => intro k; rfl
    | cons => cases h
  | cons x a ih => cases x with
    | noise what groups =>
      simp only [can, Bool.and_eq_true] at h
      intro k
      rw [List.cons_append, asOps, asOps, ih h.2, List.append_assoc]
    | line x => cases S with
      | nil => cases h
      | cons s S =>
        simp only [can, Bool.and_eq_true] at h
        intro k
        rw [List.cons_append, List.cons_append, asOps, asOps, ih h.2, List.append_assoc, List.append_assoc]
        congr 4
        rw [allOps_cons, after_append, after_append, recs_from (allOps S) (after _ _), recs_from s.second (after _ _), recs_from s.first, recs_from s.second (after _ _), recs_from s.first]
        dsimp only; omega
    | reads p g groups inside => cases S with
      | nil => cases h
      | cons s S =>
        simp only [can, Bool.and_eq_true] at h
        intro k
        rw [List.cons_append, List.cons_append, asOps, asOps, ih h.2]
        simp only [List.append_assoc]
        congr 6
        rw [allOps_cons, after_append, after_append, recs_from (allOps S) (after _ _), recs_from s.second (after _ _), recs_from s.first, recs_from s.second (after _ _), recs_from s.first]
        dsimp only; omega
    | _ => cases h

/-- The same operations, `j` results later -/
def _root_.LogicalQ.Noise.laterBy (j : ℕ) (P : List LerProof.Op) : List LerProof.Op := P.map (renamed id (j + ·))
theorem _root_.LogicalQ.Noise.laterBy_append (j : ℕ) (P Q : List LerProof.Op) : laterBy j (P ++ Q) = laterBy j P ++ laterBy j Q := List.map_append
theorem _root_.LogicalQ.Noise.opAs_later (op : Op) (k j : ℕ) : opAs op (j + k) = laterBy j (opAs op k) := by
  unfold opAs laterBy
  split <;> (try split) <;> rfl
theorem _root_.LogicalQ.Noise.opsAs_later (c : List Op) : ∀ (k j : ℕ), opsAs c (j + k) = laterBy j (opsAs c k) := by
  induction c with
  | nil => exact fun _ _ => rfl
  | cons op c ih =>
    intro k j
    rw [opsAs, opsAs, laterBy_append, opAs_later, ← ih]
    congr 2
    cases op <;> simp [Op.next, Nat.add_assoc]
theorem _root_.LogicalQ.Noise.Instruction.asOps_later (what : Instruction) (groups : List (List ℕ)) (j : ℕ) : laterBy j (what.asOps names L groups) = what.asOps names L groups := by
  simp [laterBy, Instruction.asOps, renamed, faultOf, List.map_map, Function.comp_def]
theorem _root_.LogicalQ.Noise.wrongs_later (share k j n : ℕ) : wrongs share (j + k) n = laterBy j (wrongs share k n) := by
  simp [laterBy, wrongs, renamed, List.map_map, Function.comp_def, Nat.add_assoc]
theorem _root_.LogicalQ.Noise.asOps_later (c : List Noisy) : ∀ (S : List Step) (k j : ℕ), asOps names L c S (j + k) = laterBy j (asOps names L c S k) := by
  induction c with
  | nil => intro S k j; cases S <;> rfl
  | cons x c ih =>
    have move (a : List Op) (j : ℕ) (p : Pos) (d : ℕ) : (after a ⟨j + p.recs, d⟩).recs = j + (after a p).recs := by rw [recs_from, recs_from a p, Nat.add_assoc]
    intro S k j
    cases x with
    | noise what groups => rw [asOps, asOps, laterBy_append, ih, Instruction.asOps_later]
    | line x => cases S with
      | nil => rfl
      | cons s S =>
        have e1 : (after s.first ⟨j + k, 0⟩).recs = j + (after s.first ⟨k, 0⟩).recs := move _ _ ⟨k, 0⟩ 0
        have e2 : (after s.second (after s.first ⟨j + k, 0⟩)).recs = j + (after s.second (after s.first ⟨k, 0⟩)).recs := by rw [recs_from, e1, recs_from s.second (after _ _), Nat.add_assoc]
        rw [asOps, asOps, e1, e2, laterBy_append, laterBy_append, opsAs_later, opsAs_later, ih]
    | reads p g groups inside => cases S with
      | nil => rfl
      | cons s S =>
        have e1 : (after s.first ⟨j + k, 0⟩).recs = j + (after s.first ⟨k, 0⟩).recs := move _ _ ⟨k, 0⟩ 0
        have e2 : (after s.second (after s.first ⟨j + k, 0⟩)).recs = j + (after s.second (after s.first ⟨k, 0⟩)).recs := by rw [recs_from, e1, recs_from s.second (after _ _), Nat.add_assoc]
        have e3 : (inside.flatMap fun x => x.1.asOps names L x.2) = laterBy j (inside.flatMap fun x => x.1.asOps names L x.2) := by
          rw [laterBy, List.map_flatMap]; exact List.flatMap_congr fun x _ => (Instruction.asOps_later x.1 x.2 j).symm
        have e4 : (p.toList.flatMap fun p => wrongs (shareOf names L p) (j + k) groups.length) = laterBy j (p.toList.flatMap fun p => wrongs (shareOf names L p) k groups.length) := by
          rw [laterBy, List.map_flatMap]; exact List.flatMap_congr fun x _ => wrongs_later _ _ _ _
        rw [asOps, asOps, e1, e2, e4]
        simp only [laterBy_append, ← opsAs_later, ← ih, ← e3]
    | _ => rfl

/-- The rounds from number `t` on, as operations -/
def _root_.LogicalQ.Noise.Lap.asOps (names : Terms) (L : ℕ) (l : Lap) : List LerProof.Op := Noise.asOps names L l.lines l.does 0
def can (l : Laps) (names : Terms) (L m α β : ℕ) : Bool := Noise.can names L m α β l.first.lines l.first.does &&
  (Noise.can names L m α β l.round.lines l.round.does && Noise.can names L m α β l.last.lines l.last.does)

theorem can_right (ok : l.can names L m α β = true) : Noise.can names L m α β (unroll (l.circuit k)) (l.does k) = true := by
  simp only [can, Bool.and_eq_true] at ok
  rw [unrolled, does, can_append ok.1]
  induction k with
  | zero => exact ok.2.2
  | succ k ih => rw [List.replicate_succ, List.flatten_cons, List.replicate_succ, List.flatten_cons, List.append_assoc, List.append_assoc, can_append ok.2.1]; exact ih

/-- **The operations of the circuit**: those of each part, with later results. -/
theorem asOps (ok : l.can names L m α β = true) (s : ℕ) : Noise.asOps names L (unroll (l.circuit k)) (l.does k) s = laterBy s (l.first.asOps names L) ++
    (((List.range k).flatMap fun t => laterBy (s + l.first.size + t * l.round.size) (l.round.asOps names L)) ++ laterBy (s + l.first.size + k * l.round.size) (l.last.asOps names L)) := by
  simp only [can, Bool.and_eq_true] at ok
  have rest : ∀ (k s : ℕ), Noise.asOps names L ((List.replicate k l.round.lines).flatten ++ l.last.lines) ((List.replicate k l.round.does).flatten ++ l.last.does) s =
      ((List.range k).flatMap fun t => laterBy (s + t * l.round.size) (l.round.asOps names L)) ++ laterBy (s + k * l.round.size) (l.last.asOps names L) := by
    intro k
    induction k with
    | zero => intro s; simp [Lap.asOps, ← asOps_later]
    | succ k ih =>
      intro s
      rw [List.replicate_succ, List.flatten_cons, List.replicate_succ, List.flatten_cons, List.append_assoc, List.append_assoc, asOps_append ok.2.1, ih, List.range_succ_eq_map, List.flatMap_cons,
        List.flatMap_map, List.append_assoc]
      refine congrArg₂ _ ?_ (congrArg₂ _ (List.flatMap_congr fun t _ => ?_) ?_)
      · simp [Lap.asOps, ← asOps_later]
      · exact congrArg (laterBy · _) (show s + l.round.size + t * l.round.size = s + (t + 1) * l.round.size by ring)
      · exact congrArg (laterBy · _) (show s + l.round.size + k * l.round.size = s + (k + 1) * l.round.size by ring)
  rw [unrolled, does, asOps_append ok.1]
  refine congrArg₂ _ (by simp [Lap.asOps, ← asOps_later]) ?_
  exact rest k _
end

/-! ## Without errors -/
end Laps

/-- `P` at the end of these operations becomes this operator at their beginning, if the results with the numbers `M` are compared. -/
def Back.backFrom (M : List ℕ) : List Op → Pos → Product → Option (Product × Bool)
  | [], _, P => some (P, false)
  | op :: c, p, P => (backFrom M c (op.next p) P).bind fun r => (stepBack op (records op && xorOf M (· == p.recs)) r.1).map fun s => (s.1, s.2 ^^ r.2)
namespace Back
theorem back_eq (M : List ℕ) (c : List Op) : ∀ p, back M c p = backFrom M c p [] := by
  induction c with
  | nil => exact fun _ => rfl
  | cons op c ih => intro p; rw [back, backFrom, ih]

theorem backFrom_append {M : List ℕ} {a b : List Op} {P Q S : Product} : ∀ {p : Pos}, backFrom M b (after a p) P = some (Q, false) → backFrom M a p Q = some (S, false) →
    backFrom M (a ++ b) p P = some (S, false) := by
  induction a generalizing S with
  | nil => intro p h h'; cases h'; exact h
  | cons op a ih =>
    intro p h h'
    simp only [backFrom, Option.bind_eq_some_iff, Option.map_eq_some_iff, Prod.mk.injEq] at h'
    obtain ⟨⟨R, e⟩, h2, ⟨R', e'⟩, h1, rfl, he⟩ := h'
    -- the sign after the first part, whatever it is
    have more : ∀ (a : List Op) (p : Pos) (R : Product) (e : Bool), backFrom M b (after a p) P = some (Q, false) → backFrom M a p Q = some (R, e) → backFrom M (a ++ b) p P = some (R, e) := by
      intro a
      induction a with
      | nil => intro p R e h h'; cases h'; exact h
      | cons op a ih =>
        intro p R e h h'
        simp only [backFrom, Option.bind_eq_some_iff] at h'
        obtain ⟨r, h2, h1⟩ := h'
        rw [List.cons_append, backFrom, ih _ r.1 r.2 h h2]; exact h1
    rw [List.cons_append, backFrom, more a _ R e h h2, Option.bind_some, h1, Option.map_some, he]

/-- Only the results in these operations count, and they can have other numbers. -/
theorem backFrom_same {M M' : List ℕ} {c : List Op} {P : Product} : ∀ {p p' : Pos}, (∀ i, p.recs + i < (after c p).recs → xorOf M (· == p.recs + i) = xorOf M' (· == p'.recs + i)) →
    backFrom M c p P = backFrom M' c p' P := by
  induction c with
  | nil => exact fun _ => rfl
  | cons op c ih =>
    intro p p' h
    have mono : (op.next p).recs ≤ (after c (op.next p)).recs := by rw [Laps.recs_from c]; omega
    have r := records_next op p
    have r' := records_next op p'
    have rest : backFrom M c (op.next p) P = backFrom M' c (op.next p') P := ih fun i hi => by
      rw [r, r']
      cases hop : records op with
      | false => rw [hop] at r; simp only [Bool.false_eq_true, if_false] at r ⊢; exact h i (by rw [r] at hi; exact hi)
      | true =>
        rw [hop] at r; simp only [if_true] at r ⊢
        have := h (i + 1) (by rw [r] at hi; show _ < (after c (op.next p)).recs; omega)
        simpa only [Nat.add_assoc, Nat.add_comm 1 i] using this
    have here : (records op && xorOf M (· == p.recs)) = (records op && xorOf M' (· == p'.recs)) := by
      cases hop : records op with
      | false => rfl
      | true =>
        rw [hop] at r; simp only [if_true] at r
        have := h 0 (by show _ < (after c (op.next p)).recs; omega)
        simpa using this
    rw [backFrom, backFrom, rest, here]

/-- `1` stays `1`, if none of the results counts. -/
theorem backFrom_none {c : List Op} (sound : c.all plain = true) : ∀ p, backFrom [] c p [] = some ([], false) := by
  induction c with
  | nil => exact fun _ => rfl
  | cons op c ih =>
    intro p
    rw [List.all_cons, Bool.and_eq_true] at sound
    rw [backFrom, ih sound.2]
    simp [stepBack, xorOf]
end Back

namespace Laps
variable {l : Laps} {k n : ℕ}

/-- The numbers of `M` in the window from `s` on are those of `M'`. -/
def Window (M : List ℕ) (s b : ℕ) (M' : List ℕ) : Prop := ∀ i < b, xorOf M (· == s + i) = xorOf M' (· == i)

/-- An operator goes back through one part, with the comparison `M` in it. -/
def _root_.LogicalQ.Noise.Lap.back (l : Lap) (M : List ℕ) (P : Product) : Option (Product × Bool) := Back.backFrom M l.ops {} P

theorem back_window {l : Lap} {M M' : List ℕ} {s d : ℕ} {P : Product} (h : Window M s l.size M') : Back.backFrom M l.ops ⟨s, d⟩ P = l.back M' P :=
  Back.backFrom_same fun i hi => by
    rw [recs_from] at hi
    have := h i (by unfold Lap.size; simpa using hi)
    simpa using this

/-- **A comparison has the value 0 without errors**, whatever the number of rounds is: between two parts, the operator is `P t`. -/
theorem knows {start : SignSums} {M : List ℕ} (P : ℕ → Product) {Mz M0 : List ℕ} {Mr : ℕ → List ℕ} (late : ∀ m ∈ M, start.length ≤ m)
    (last : Window M (start.length + l.first.size + k * l.round.size) l.last.size Mz) (hz : l.last.back Mz [] = some (P k, false))
    (each : ∀ t < k, Window M (start.length + l.first.size + t * l.round.size) l.round.size (Mr t)) (hr : ∀ t < k, l.round.back (Mr t) (P (t + 1)) = some (P t, false))
    (first : Window M start.length l.first.size M0) (h0 : l.first.back M0 (P 0) = some ([], false)) : Back.knows start (allOps (l.does k)) M = true := by
  have at0 : after l.first.ops ⟨start.length, 0⟩ = ⟨start.length + l.first.size, (after l.first.ops ⟨start.length, 0⟩).dets⟩ :=
    congrArg (fun r => (⟨r, _⟩ : Pos)) (recs_from l.first.ops ⟨start.length, 0⟩)
  have rest : ∀ (j t d : ℕ), t + j = k → Back.backFrom M (rounds l.round.ops j ++ l.last.ops) ⟨start.length + l.first.size + t * l.round.size, d⟩ [] = some (P t, false) := by
    intro j
    induction j with
    | zero =>
      intro t d h
      obtain rfl : t = k := by omega
      rw [show rounds l.round.ops 0 = [] from rfl, List.nil_append, back_window last]; exact hz
    | succ j ih =>
      intro t d h
      rw [show rounds l.round.ops (j + 1) = l.round.ops ++ rounds l.round.ops j by simp [rounds, List.replicate_succ], List.append_assoc]
      refine Back.backFrom_append (Q := P (t + 1)) ?_ ((back_window (each t (by omega))).trans (hr t (by omega)))
      have := ih (t + 1) (after l.round.ops ⟨start.length + l.first.size + t * l.round.size, d⟩).dets (by omega)
      rw [show start.length + l.first.size + (t + 1) * l.round.size = (after l.round.ops ⟨start.length + l.first.size + t * l.round.size, d⟩).recs by
        rw [recs_from]; show _ = start.length + l.first.size + t * l.round.size + l.round.size; ring] at this
      exact this
  have all : Back.back M (allOps (l.does k)) ⟨start.length, 0⟩ = some ([], false) := by
    rw [Back.back_eq, ops_eq]
    refine Back.backFrom_append (Q := P 0) ?_ ((back_window first).trans h0)
    rw [at0]
    have := rest k 0 (after l.first.ops ⟨start.length, 0⟩).dets (by omega)
    rwa [Nat.zero_mul, Nat.add_zero] at this
  have none : M.filter (· < start.length) = [] := List.filter_eq_nil_iff.2 fun m hm => by simpa using late m hm
  rw [Back.knows, all]
  simp only [none]
  exact List.any_eq_true.2 ⟨_, List.mem_cons_self, by simp [SignSum.xor, xorAll, List.isPerm]⟩
end Laps
end LogicalQ.Noise
