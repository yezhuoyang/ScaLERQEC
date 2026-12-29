import LerProof.Values
import LerProof.FixedWindows
import LerProof.SourceWindows
/-!
# The values of detectors and observables without noise, for a few of them at a time

`Source.valuesOk` goes through the whole circuit with all detectors in one number. Here the kernel takes some detectors at a time, and only the stretches of the circuit that
they are about, as in `LerProof.FixedWindows`. `Source.valuesOk_of_windows` puts the windows together: the result is the one of the whole pass.

The proof looks at one detector alone: `bitLines` is the pass with one bit for each qubit, and the pass with numbers does the same for each of its carried.
-/
namespace LerProof.Born
open ScalerCore.Clifford (Factor put)
open ScalerCore.Clifford.Frame (ofRec)

/-! ## One detector alone -/

/-- The operator of one detector: on which qubits it has an `X`, and on which a `Z`. -/
abbrev Carried := (Nat → Bool) × (Nat → Bool)

/-- No operator. -/
def Carried.none : Carried := (fun _ => false, fun _ => false)

def bitClear (f : Factor) (s : Carried) : Option Carried :=
  match f.x, f.z with
  | true, false => if s.2 f.qubit then Option.none else some (put s.1 f.qubit false, s.2)
  | false, true => if s.1 f.qubit then Option.none else some (s.1, put s.2 f.qubit false)
  | _, _ => Option.none

/-- `m` says whether the result belongs to the detector. -/
def bitCount (f : Factor) (m : Bool) (s : Carried) : Option Carried :=
  match f.x, f.z with
  | true, false => if s.2 f.qubit then Option.none else some (put s.1 f.qubit (s.1 f.qubit ^^ m), s.2)
  | false, true => if s.1 f.qubit then Option.none else some (s.1, put s.2 f.qubit (s.2 f.qubit ^^ m))
  | _, _ => Option.none

/-- `backLine` for one detector. -/
def bitLine (m : Bool) (l : Line) (s : Carried) : Option Carried :=
  match l with
  | .gate1 g q => if g = hadamard then (if s.1 q && s.2 q then Option.none else some (put s.1 q (s.2 q), put s.2 q (s.1 q))) else Option.none
  | .gate2 g a b => if g = cx then some (put s.1 b (s.1 b ^^ s.1 a), put s.2 a (s.2 a ^^ s.2 b)) else Option.none
  | .spp _ _ | .pad _ _ => Option.none
  | .reset f => bitClear f s
  | .measure neg P _ => if neg then Option.none else match P with
    | [f] => bitCount f m s
    | _ => Option.none
  | .measureReset neg f _ => if neg then Option.none else (bitClear f s).bind (bitCount f m)
  | .noise _ => some s

/-- All instructions, from the last one to the first. There are `r` results before them. -/
def bitLines (m : Nat → Bool) : List Line → Nat → Carried → Option Carried
  | [], _, s => some s
  | l :: lines, r, s => (bitLines m lines (l.results r) s).bind (bitLine (m r) l)

/-- The number of results after these instructions. -/
def resultsAfter (lines : List Line) (r : Nat) : Nat := lines.foldl (fun r l => l.results r) r

theorem bitLines_append (m : Nat → Bool) (A B : List Line) (r : Nat) (s : Carried) :
    bitLines m (A ++ B) r s = (bitLines m B (resultsAfter A r) s).bind (bitLines m A r) := by
  induction A generalizing r with
  | nil =>
    show bitLines m B r s = (bitLines m B r s).bind some
    cases bitLines m B r s <;> rfl
  | cons l A ih =>
    show (bitLines m (A ++ B) (l.results r) s).bind _ = _
    rw [ih, Option.bind_assoc]; rfl

/-! ## The pass does this for all its detectors -/

section
variable {K : Nat}

/-- The operator of the detector number `i` in two numbers. -/
def carried (K A B i : Nat) : Carried := (fun q => (lane K (2 ^ K - 1) A q).testBit i, fun q => (lane K (2 ^ K - 1) B q).testBit i)

theorem bits_none (K i : Nat) : carried K 0 0 i = Carried.none := by
  simp only [carried, Carried.none, lane_zero, Nat.zero_testBit]

/-- `go` does `f` for each detector: it goes on with the new operators, or it refuses, and then one of the detectors is refused. -/
def Does (K : Nat) (go : (Nat → Nat → Bool) → Bool) (f : Nat → Option Carried) : Prop :=
  (∃ A B, (∀ k, go k = k A B) ∧ ∀ i, f i = some (carried K A B i)) ∨ ((∀ k, go k = false) ∧ ∃ i, f i = Option.none)

/-- A check that a set of detectors is empty. -/
theorem Does.guard {v A B : Nat} {f : Nat → Option Carried} {go : (Nat → Nat → Bool) → Bool}
    (h : ∀ k, go k = (if! (Nat.beq v 0) then (k A B) else false : Bool)) (yes : v = 0 → ∀ i, f i = some (carried K A B i)) (no : ∀ i, v.testBit i = true → f i = Option.none) :
    Does K go f := by
  by_cases zero : v = 0
  · subst zero
    exact .inl ⟨A, B, h, yes rfl⟩
  · refine .inr ⟨fun k => ?_, ?_⟩
    · rw [h, show Nat.beq v 0 = false from Bool.eq_false_iff.2 fun e => zero (Nat.eq_of_beq_eq_true e)]
    · refine Classical.byContradiction fun none => zero (Nat.eq_of_testBit_eq fun i => ?_)
      rw [Nat.zero_testBit]
      exact Bool.eq_false_iff.2 fun e => none ⟨i, no i e⟩

theorem clear_does (f : Factor) (A B : Nat) : Does K (fun k => clear K (2 ^ K - 1) f k A B) fun i => bitClear f (carried K A B i) := by
  obtain ⟨q, x, z⟩ := f
  cases x <;> cases z
  · exact .inr ⟨fun _ => rfl, 0, rfl⟩
  · refine .guard (fun k => rfl) (fun zero i => ?_) (fun i one => ?_)
    · simp only [bitClear, carried, zero, Nat.zero_testBit, Bool.false_eq_true, if_false]
      rw [bits_mix (lane_lt _ _ _), Bool.xor_self]
    · simp only [bitClear, carried, one, if_true]
  · refine .guard (fun k => rfl) (fun zero i => ?_) (fun i one => ?_)
    · simp only [bitClear, carried, zero, Nat.zero_testBit, Bool.false_eq_true, if_false]
      rw [bits_mix (lane_lt _ _ _), Bool.xor_self]
    · simp only [bitClear, carried, one, if_true]
  · exact .inr ⟨fun _ => rfl, 0, rfl⟩

theorem count_does (f : Factor) {v : Nat} (small : v < 2 ^ K) (A B : Nat) :
    Does K (fun k => count K (2 ^ K - 1) f v k A B) fun i => bitCount f (v.testBit i) (carried K A B i) := by
  obtain ⟨q, x, z⟩ := f
  cases x <;> cases z
  · exact .inr ⟨fun _ => rfl, 0, rfl⟩
  · refine .guard (fun k => rfl) (fun zero i => ?_) (fun i one => ?_)
    · simp only [bitCount, carried, zero, Nat.zero_testBit, Bool.false_eq_true, if_false]
      rw [bits_mix small]
    · simp only [bitCount, carried, one, if_true]
  · refine .guard (fun k => rfl) (fun zero i => ?_) (fun i one => ?_)
    · simp only [bitCount, carried, zero, Nat.zero_testBit, Bool.false_eq_true, if_false]
      rw [bits_mix small]
    · simp only [bitCount, carried, one, if_true]
  · exact .inr ⟨fun _ => rfl, 0, rfl⟩

/-- One after the other. -/
theorem Does.then {go : (Nat → Nat → Bool) → Bool} {f : Nat → Option Carried} (h : Does K go f) {go' : (Nat → Nat → Bool) → Nat → Nat → Bool} {f' : Nat → Carried → Option Carried}
    (h' : ∀ A B, Does K (fun k => go' k A B) fun i => f' i (carried K A B i)) : Does K (fun k => go (go' k)) fun i => (f i).bind (f' i) := by
  rcases h with ⟨A, B, h, same⟩ | ⟨h, i, none⟩
  · rcases h' A B with ⟨A', B', h', same'⟩ | ⟨h', i, none⟩
    · exact .inl ⟨A', B', fun k => (h _).trans (h' k), fun i => by show (f i).bind (f' i) = _; rw [same]; exact same' i⟩
    · exact .inr ⟨fun k => (h _).trans (h' k), i, by show (f i).bind (f' i) = _; rw [same]; exact none⟩
  · exact .inr ⟨fun k => h _, i, by show (f i).bind (f' i) = _; rw [none]; rfl⟩

theorem line_does {sets : List (List Nat)} (hK : sets.length ≤ K) (l : Line) (r A B : Nat) :
    Does K (fun k => backLine K (2 ^ K - 1) (table K sets 0) r l k A B) fun i => bitLine (odd (ofRec r).recs (sets.getD i [])) l (carried K A B i) := by
  have bit i : (lane K (2 ^ K - 1) (table K sets 0) r).testBit i = odd (ofRec r).recs (sets.getD i []) := by rw [table_eq hK, parities_bit]
  have lt := lane_lt K
  cases l with
  | gate1 g q =>
    by_cases hg : g = hadamard
    · subst hg
      have small : Nat.xor (lane K (2 ^ K - 1) A q) (lane K (2 ^ K - 1) B q) < 2 ^ K := Nat.xor_lt_two_pow (lt _ _) (lt _ _)
      have flip i : (Nat.xor (lane K (2 ^ K - 1) A q) (lane K (2 ^ K - 1) B q)).testBit i =
        ((lane K (2 ^ K - 1) A q).testBit i ^^ (lane K (2 ^ K - 1) B q).testBit i) := Nat.testBit_xor ..
      have both i : (Nat.land (lane K (2 ^ K - 1) A q) (lane K (2 ^ K - 1) B q)).testBit i =
        ((lane K (2 ^ K - 1) A q).testBit i && (lane K (2 ^ K - 1) B q).testBit i) := Nat.testBit_and ..
      refine .guard (fun k => show _ = _ by rw [backLine]; simp only [decide_true]; rfl) (fun zero i => ?_) (fun i one => ?_)
      · have no := both i
        rw [zero, Nat.zero_testBit] at no
        simp only [bitLine, carried, if_true, ← no, Bool.false_eq_true, if_false]
        rw [bits_mix small, bits_mix small, flip]
        congr 2
        · congr 1; cases (lane K (2 ^ K - 1) A q).testBit i <;> cases (lane K (2 ^ K - 1) B q).testBit i <;> rfl
        · congr 1; cases (lane K (2 ^ K - 1) A q).testBit i <;> cases (lane K (2 ^ K - 1) B q).testBit i <;> rfl
      · simp only [bitLine, carried, if_true, ← both i, one]
    · refine .inr ⟨fun k => ?_, 0, by simp only [bitLine, if_neg hg]⟩
      show (if! (decide (g = hadamard)) then _ else false : Bool) = false
      rw [decide_eq_false hg]
  | gate2 g a b =>
    by_cases hg : g = cx
    · subst hg
      refine .inl ⟨mix K A b (lane K (2 ^ K - 1) A a), mix K B a (lane K (2 ^ K - 1) B b), fun k => ?_, fun i => ?_⟩
      · show (if! (decide (cx = cx)) then (k (mix K A b (lane K (2 ^ K - 1) A a)) (mix K B a (lane K (2 ^ K - 1) B b))) else false : Bool) = _
        rw [decide_eq_true rfl]
      · simp only [bitLine, carried, if_true]
        rw [bits_mix (lt _ _), bits_mix (lt _ _)]
    · refine .inr ⟨fun k => ?_, 0, by simp only [bitLine, if_neg hg]⟩
      show (if! (decide (g = cx)) then _ else false : Bool) = false
      rw [decide_eq_false hg]
  | spp dag P => exact .inr ⟨fun _ => rfl, 0, rfl⟩
  | pad v w => exact .inr ⟨fun _ => rfl, 0, rfl⟩
  | noise faults => exact .inl ⟨A, B, fun _ => rfl, fun _ => rfl⟩
  | reset f => exact clear_does f A B
  | measure neg P w =>
    cases neg with
    | true => exact .inr ⟨fun _ => rfl, 0, rfl⟩
    | false =>
      match P with
      | [] => exact .inr ⟨fun _ => rfl, 0, rfl⟩
      | [f] => have := count_does f (lt (table K sets 0) r) A B; simp only [bit] at this; exact this
      | _ :: _ :: _ => exact .inr ⟨fun _ => rfl, 0, rfl⟩
  | measureReset neg f w =>
    cases neg with
    | true => exact .inr ⟨fun _ => rfl, 0, rfl⟩
    | false =>
      have := (clear_does f A B).then (go' := count K (2 ^ K - 1) f (lane K (2 ^ K - 1) (table K sets 0) r))
        (f' := fun i => bitCount f ((lane K (2 ^ K - 1) (table K sets 0) r).testBit i)) fun A B => count_does f (lt _ _) A B
      simp only [bit] at this
      exact this

/-- `backLines`, if these operators are known behind the instructions. -/
noncomputable def linesFrom (K low R : Nat) (lines : List Line) : Nat → (Nat → Nat → Bool) → Nat → Nat → Bool :=
  List.rec (fun _ k A B => k A B)
    (fun l _ ih r k => if! (Nat.ble 0 (Nat.add r (counts l))) then (ih (Nat.add r (counts l)) (backLine K low R r l fun A B =>
      if! (Nat.ble 0 A) then (if! (Nat.ble 0 B) then (k A B) else false) else false)) else fun _ _ => false) lines

theorem linesFrom_cons (low R : Nat) (l : Line) (lines : List Line) (r : Nat) (k : Nat → Nat → Bool) (A B : Nat) :
    linesFrom K low R (l :: lines) r k A B = linesFrom K low R lines (l.results r) (backLine K low R r l k) A B := by
  show (if! (Nat.ble 0 (Nat.add r (counts l))) then (linesFrom K low R lines (Nat.add r (counts l)) (backLine K low R r l fun A B =>
      if! (Nat.ble 0 A) then (if! (Nat.ble 0 B) then (k A B) else false) else false)) else fun _ _ => false : Nat → Nat → Bool) A B = _
  rw [counts_eq, Nat.ble_eq_true_of_le (Nat.zero_le _)]
  simp only [guarded]

theorem lines_from (low R : Nat) (lines : List Line) (r : Nat) (k : Nat → Nat → Bool) : backLines K low R lines r k = linesFrom K low R lines r k 0 0 := by
  induction lines generalizing r k with
  | nil => rfl
  | cons l lines ih =>
    rw [linesFrom_cons, ← ih]
    show (if! (Nat.ble 0 (l.results r)) then (backLines K low R lines (l.results r) (backLine K low R r l fun A B =>
      if! (Nat.ble 0 A) then (if! (Nat.ble 0 B) then (k A B) else false) else false)) else false : Bool) = _
    rw [Nat.ble_eq_true_of_le (Nat.zero_le _)]
    simp only [guarded]

theorem lines_do {sets : List (List Nat)} (hK : sets.length ≤ K) (lines : List Line) (r A B : Nat) :
    Does K (fun k => linesFrom K (2 ^ K - 1) (table K sets 0) lines r k A B)
      fun i => bitLines (fun r => odd (ofRec r).recs (sets.getD i [])) lines r (carried K A B i) := by
  induction lines generalizing r with
  | nil => exact .inl ⟨A, B, fun _ => rfl, fun _ => rfl⟩
  | cons l lines ih =>
    have := (ih (l.results r)).then (go' := backLine K (2 ^ K - 1) (table K sets 0) r l)
      (f' := fun i => bitLine (odd (ofRec r).recs (sets.getD i [])) l) fun A B => line_does hK l r A B
    simp only [linesFrom_cons]
    exact this

end

/-! ## Where nothing happens -/

/-- An instruction that the pass can read. -/
noncomputable def plainOk (l : Line) : Bool :=
  let one : Factor → Bool := fun f => if! (f.x) then (if! (f.z) then false else true) else (f.z)
  Line.rec (fun g _ => decide (g = hadamard)) (fun g _ _ => decide (g = cx)) (fun _ _ => false) (fun f => one f)
    (fun neg P _ => if! neg then false else (List.rec false (fun f P' _ => List.rec (one f) (fun _ _ _ => false) P') P))
    (fun neg f _ => if! neg then false else (one f)) (fun _ _ => false) (fun _ => true) l

theorem put_none (q : Nat) : put (fun _ => false) q false = fun _ => false := by
  funext r; simp [put]

theorem bitLine_dark {l : Line} (h : plainOk l = true) : bitLine false l Carried.none = some Carried.none := by
  have one (f : Factor) (h : (if! (f.x) then (if! (f.z) then false else true) else (f.z) : Bool) = true) :
      bitClear f Carried.none = some Carried.none ∧ bitCount f false Carried.none = some Carried.none := by
    obtain ⟨q, x, z⟩ := f
    cases x <;> cases z <;> first
      | (cases h; done)
      | simp [bitClear, bitCount, Carried.none]
  cases l with
  | gate1 g q =>
    obtain rfl := of_decide_eq_true (show decide (g = hadamard) = true from h)
    simp [bitLine, Carried.none]
  | gate2 g a b =>
    obtain rfl := of_decide_eq_true (show decide (g = cx) = true from h)
    simp [bitLine, Carried.none]
  | spp dag P => cases h
  | pad v w => cases h
  | noise l => rfl
  | reset f => exact (one f h).1
  | measure neg P w =>
    cases neg with
    | true => cases h
    | false => match P, h with
      | [], h => cases h
      | [f], h => exact (one f h).2
      | _ :: _ :: _, h => cases h
  | measureReset neg f w =>
    cases neg with
    | true => cases h
    | false =>
      show (bitClear f Carried.none).bind _ = _
      rw [(one f h).1]; exact (one f h).2

theorem results_le (l : Line) (r : Nat) : r ≤ l.results r := by
  cases l <;> simp [Line.results]

theorem resultsAfter_le (lines : List Line) (r : Nat) : r ≤ resultsAfter lines r := by
  induction lines generalizing r with
  | nil => exact Nat.le_refl r
  | cons l lines ih => exact Nat.le_trans (results_le l r) (ih _)

theorem bitLines_dark {m : Nat → Bool} {lines : List Line} (plain : ∀ l ∈ lines, plainOk l = true) {r : Nat}
    (h : ∀ i, r ≤ i → i < resultsAfter lines r → m i = false) : bitLines m lines r Carried.none = some Carried.none := by
  induction lines generalizing r with
  | nil => rfl
  | cons l lines ih =>
    show (bitLines m lines (l.results r) Carried.none).bind _ = _
    rw [ih (fun l' hl' => plain l' (List.mem_cons_of_mem _ hl')) fun i hi => h i (Nat.le_trans (results_le l r) hi)]
    show bitLine (m r) l Carried.none = _
    by_cases more : r < resultsAfter (l :: lines) r
    · rw [h r (Nat.le_refl r) more]; exact bitLine_dark (plain l List.mem_cons_self)
    · -- no result, so the number does not matter
      have same : ∀ m, bitLine m l Carried.none = bitLine false l Carried.none := by
        have : l.results r = r := by
          have := results_le l r
          have := resultsAfter_le lines (l.results r)
          have : resultsAfter (l :: lines) r = resultsAfter lines (l.results r) := rfl
          omega
        cases l <;> simp [Line.results] at this <;> intro m <;> rfl
      rw [same]; exact bitLine_dark (plain l List.mem_cons_self)

/-! ## Stretches with the numbers of their results -/

/-- Some instructions, with `lo` results before and `hi` results after them. -/
structure LinePart where
  lo : Nat
  hi : Nat
  lines : List Line

/-- The instructions of all stretches. -/
noncomputable def allLines (ps : List LinePart) : List Line := List.rec [] (fun t _ ih => List.append t.lines ih) ps

/-- The pass can read the instructions, and there are `hi` results after them. -/
noncomputable def plainsOk (hi : Nat) (lines : List Line) : Nat → Bool :=
  List.rec (fun r => Nat.beq r hi)
    (fun l _ ih r => if! (plainOk l) then (if! (Nat.ble 0 (Nat.add r (counts l))) then (ih (Nat.add r (counts l))) else false) else false) lines

noncomputable def linePartsOk (ps : List LinePart) : Bool := List.rec true (fun t _ ih => if! (plainsOk t.hi t.lines t.lo) then ih else false) ps

/-- Each stretch begins with the number with which the last one has ended: with `r` at first, and with `r'` at the end. -/
noncomputable def marksOk (r' : Nat) (ps : List LinePart) : Nat → Bool :=
  List.rec (fun r => Nat.beq r r') (fun t _ ih r => if! (Nat.beq t.lo r) then (ih t.hi) else false) ps

/-- The sets of `G` are about the results from `lo` to `hi`. These are the ones of the `m` stretches from number `a` on, and there is at least one stretch. Before them there is no
operator, or the circuit starts there, and it has only `Z`, as in `B'`. -/
noncomputable def valuesWindowOk (K : Nat) (ps : List LinePart) (G : List (List Nat)) (a m lo hi B' : Nat) : Bool :=
  if! (Nat.ble G.length K) then
    (if! (setsOk lo hi G) then
      (if! (marksOk hi ((ps.drop a).take m) lo) then
        (if! (Nat.blt a ps.length) then (if! (Nat.blt 0 m) then
          (if! (if! (Nat.beq B' 0) then true else (Nat.beq a 0)) then
            (linesFrom K (Nat.sub (Nat.pow 2 K) 1) (table K G 0) (allLines ((ps.drop a).take m)) lo (ends 0 B') 0 0) else false) else false) else false) else false)
      else false) else false

theorem allLines_append (A B : List LinePart) : allLines (A ++ B) = allLines A ++ allLines B := by
  induction A with
  | nil => rfl
  | cons t A ih =>
    show t.lines ++ allLines (A ++ B) = (t.lines ++ allLines A) ++ allLines B
    rw [ih, List.append_assoc]

theorem plainsOk_iff {hi : Nat} {lines : List Line} {r : Nat} (h : plainsOk hi lines r = true) :
    (∀ l ∈ lines, plainOk l = true) ∧ resultsAfter lines r = hi := by
  induction lines generalizing r with
  | nil => exact ⟨by simp, Nat.eq_of_beq_eq_true h⟩
  | cons l lines ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    rw [counts_eq, Nat.ble_eq_true_of_le (Nat.zero_le (l.results r))] at h₂
    obtain ⟨all, last⟩ := ih h₂
    exact ⟨fun l' hl' => (List.mem_cons.1 hl').elim (fun e => e ▸ h₁) (all l'), last⟩

theorem linePartsOk_mem {ps : List LinePart} (h : linePartsOk ps = true) : ∀ t ∈ ps, plainsOk t.hi t.lines t.lo = true := by
  induction ps with
  | nil => intro t m; cases m
  | cons t ps ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    intro t' m
    rcases List.mem_cons.1 m with rfl | m
    · exact h₁
    · exact ih h₂ t' m

theorem marksOk_append {r r' : Nat} {A B : List LinePart} (h : marksOk r' (A ++ B) r = true) : ∃ s, marksOk s A r = true ∧ marksOk r' B s = true := by
  induction A generalizing r with
  | nil => exact ⟨r, Nat.beq_refl r, h⟩
  | cons t A ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    obtain ⟨s, h₃, h₄⟩ := ih h₂
    exact ⟨s, both.2 ⟨h₁, h₃⟩, h₄⟩

/-- The numbers are those of the results. -/
theorem marksOk_results {r r' : Nat} {ps : List LinePart} (fine : ∀ t ∈ ps, plainsOk t.hi t.lines t.lo = true) (h : marksOk r' ps r = true) :
    (∀ l ∈ allLines ps, plainOk l = true) ∧ resultsAfter (allLines ps) r = r' := by
  induction ps generalizing r with
  | nil => exact ⟨(by intro l m; cases m), Nat.eq_of_beq_eq_true h⟩
  | cons t ps ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    obtain rfl := Nat.eq_of_beq_eq_true h₁
    obtain ⟨plain, last⟩ := plainsOk_iff (fine t List.mem_cons_self)
    obtain ⟨all, end_⟩ := ih (fun t' m => fine t' (List.mem_cons_of_mem _ m)) h₂
    refine ⟨fun l m => (List.mem_append.1 (show l ∈ t.lines ++ allLines ps from m)).elim (plain l) (all l), ?_⟩
    show (t.lines ++ allLines ps).foldl _ _ = _
    rw [List.foldl_append]
    show resultsAfter (allLines ps) (resultsAfter t.lines t.lo) = r'
    rw [last, end_]

/-- The detector with these results is 0 without noise: at the start of the circuit only `Z` is left. -/
def Zero (lines : List Line) (l : List Nat) : Prop := ∃ b, bitLines (fun r => odd (ofRec r).recs l) lines 0 Carried.none = some (fun _ => false, b)

/-- **A window is enough** for the detectors that are about it. -/
theorem valuesWindowOk_zero {K : Nat} {ps : List LinePart} {G : List (List Nat)} {a m lo hi B' e : Nat} (fine : linePartsOk ps = true) (marked : marksOk e ps 0 = true)
    (h : valuesWindowOk K ps G a m lo hi B' = true) : ∀ l ∈ G, Zero (allLines ps) l := by
  obtain ⟨size, h⟩ := both.1 h
  obtain ⟨sets, h⟩ := both.1 h
  obtain ⟨own, h⟩ := both.1 h
  obtain ⟨inside, h⟩ := both.1 h
  obtain ⟨some_, h⟩ := both.1 h
  obtain ⟨start, h⟩ := both.1 h
  have went : linesFrom K (2 ^ K - 1) (table K G 0) (allLines ((ps.drop a).take m)) lo (ends 0 B') 0 0 = true := h
  have size : G.length ≤ K := Nat.le_of_ble_eq_true size
  have inside := blt_iff.1 inside
  have some_ := blt_iff.1 some_
  have fine := linePartsOk_mem fine
  have cut : ps = ps.take a ++ ((ps.drop a).take m ++ (ps.drop a).drop m) := by rw [List.take_append_drop, List.take_append_drop]
  rw [cut] at marked
  obtain ⟨s₁, first, marked⟩ := marksOk_append marked
  obtain ⟨s₂, middle, last⟩ := marksOk_append marked
  have fine₁ : ∀ t ∈ ps.take a, plainsOk t.hi t.lines t.lo = true := fun t ht => fine t (List.mem_of_mem_take ht)
  have fine₂ : ∀ t ∈ (ps.drop a).take m, plainsOk t.hi t.lines t.lo = true := fun t ht => fine t (List.mem_of_mem_drop (List.mem_of_mem_take ht))
  have fine₃ : ∀ t ∈ (ps.drop a).drop m, plainsOk t.hi t.lines t.lo = true := fun t ht => fine t (List.mem_of_mem_drop (List.mem_of_mem_drop ht))
  -- the window begins with this number of results
  obtain rfl : s₁ = lo := by
    cases w : (ps.drop a).take m with
    | nil =>
      have := congrArg List.length w
      simp only [List.length_take, List.length_drop, List.length_nil] at this
      omega
    | cons t rest =>
      rw [w] at own middle
      rw [← Nat.eq_of_beq_eq_true (both.1 own).1, ← Nat.eq_of_beq_eq_true (both.1 middle).1]
  obtain ⟨plain₁, end₁⟩ := marksOk_results fine₁ first
  obtain ⟨plain₂, end₂⟩ := marksOk_results fine₂ middle
  obtain ⟨plain₃, end₃⟩ := marksOk_results fine₃ last
  obtain rfl : s₂ = hi := by rw [← end₂]; exact (marksOk_results fine₂ own).2
  intro l hl
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hl
  have entries := setsOk_mem sets _ hl
  have dark {r : Nat} (hr : r < s₁ ∨ s₂ ≤ r) : odd (ofRec r).recs G[i] = false := odd_dark fun m => by
    have := entries r m
    omega
  have there : bitLines (fun r => odd (ofRec r).recs G[i]) (allLines ((ps.drop a).take m)) s₁ Carried.none = some (carried K 0 B' i) := by
    rcases lines_do size (allLines ((ps.drop a).take m)) s₁ 0 0 with ⟨A, B, go, same⟩ | ⟨no, -⟩
    · obtain ⟨rfl, rfl⟩ := ends_iff.1 ((go _).symm.trans went)
      have same : bitLines (fun r => odd (ofRec r).recs (G.getD i [])) _ s₁ (carried K 0 0 i) = some (carried K 0 _ i) := same i
      rwa [bits_none, show G.getD i [] = G[i] by simp [hi]] at same
    · have := no (ends 0 B')
      rw [show linesFrom K (2 ^ K - 1) (table K G 0) (allLines ((ps.drop a).take m)) s₁ (ends 0 B') 0 0 = false from this] at went
      cases went
  have before : bitLines (fun r => odd (ofRec r).recs G[i]) (allLines (ps.take a)) 0 (carried K 0 B' i) = some (carried K 0 B' i) := by
    cases none : Nat.beq B' 0
    · rw [none] at start
      obtain rfl : a = 0 := Nat.eq_of_beq_eq_true start
      rfl
    · obtain rfl : B' = 0 := Nat.eq_of_beq_eq_true none
      rw [bits_none]
      exact bitLines_dark plain₁ fun r _ hr => dark (.inl (by omega))
  refine ⟨(carried K 0 B' i).2, ?_⟩
  rw [cut, allLines_append, allLines_append, bitLines_append, bitLines_append, end₁, end₂, bitLines_dark plain₃ fun r hr _ => dark (.inr hr)]
  show ((bitLines _ (allLines ((ps.drop a).take m)) s₁ Carried.none).bind _) = _
  rw [there]
  show bitLines _ (allLines (ps.take a)) 0 (carried K 0 B' i) = _
  rw [before]
  simp only [carried, lane_zero, Nat.zero_testBit]

/-! ## For a circuit -/

/-- `s` detectors or observables, from number `b` on. -/
def _root_.LerProof.Source.some (S : Source) (b s : Nat) : List (List Nat) := ((S.detectors ++ S.observables).drop b).take s

/-- All detectors and observables from number `b` on are 0 without noise. -/
def _root_.LerProof.Source.ZeroFrom (S : Source) (b : Nat) : Prop := ∀ l ∈ (S.detectors ++ S.observables).drop b, Zero S.lines l

theorem _root_.LerProof.Source.zero_end {S : Source} {b : Nat} (h : Nat.ble (S.detectors ++ S.observables).length b = true) : S.ZeroFrom b := by
  unfold Source.ZeroFrom
  rw [List.drop_eq_nil_of_le (Nat.le_of_ble_eq_true h)]
  exact fun l m => nomatch m

theorem _root_.LerProof.Source.zero_step {S : Source} {b s K a m lo hi B' e : Nat} {ps : List LinePart} (joined : S.lines = allLines ps) (fine : linePartsOk ps = true)
    (marked : marksOk e ps 0 = true) (window : valuesWindowOk K ps (S.some b s) a m lo hi B' = true) (rest : S.ZeroFrom (Nat.add b s)) : S.ZeroFrom b := by
  intro l hl
  rw [← List.take_append_drop s (List.drop b _), List.drop_drop] at hl
  rcases List.mem_append.1 hl with hl | hl
  · rw [joined]; exact valuesWindowOk_zero fine marked window l hl
  · exact rest l hl

/-- **All windows together** say the same as the pass through the whole circuit. -/
theorem _root_.LerProof.Source.valuesOk_of_windows {S : Source} {e : Nat} {ps : List LinePart} (joined : S.lines = allLines ps) (fine : linePartsOk ps = true)
    (marked : marksOk e ps 0 = true) (some_ : Nat.blt 0 (S.detectors ++ S.observables).length = true) (all : S.ZeroFrom 0) : S.valuesOk = true := by
  have all : ∀ l ∈ S.detectors ++ S.observables, Zero S.lines l := all
  have plain : ∀ l ∈ S.lines, plainOk l = true := by rw [joined]; exact (marksOk_results (linePartsOk_mem fine) marked).1
  have each i : ∃ b, bitLines (fun r => odd (ofRec r).recs ((S.detectors ++ S.observables).getD i [])) S.lines 0 Carried.none = some (fun _ => false, b) := by
    rcases Nat.lt_or_ge i (S.detectors ++ S.observables).length with hi | hi
    · rw [show (S.detectors ++ S.observables).getD i [] = (S.detectors ++ S.observables)[i] by simp [List.getD, List.getElem?_eq_getElem hi]]
      exact all _ (List.getElem_mem hi)
    · rw [show (S.detectors ++ S.observables).getD i [] = [] by simp [List.getD, List.getElem?_eq_none hi]]
      exact ⟨_, bitLines_dark plain fun _ _ _ => rfl⟩
  unfold Source.valuesOk
  refine (lines_from _ _ _ _ _).trans ?_
  rcases lines_do (Nat.le_refl (S.detectors ++ S.observables).length) S.lines 0 0 0 with ⟨A, B, go, same⟩ | ⟨-, i, none⟩
  · refine (go _).trans ?_
    obtain rfl : A = 0 := zero_of_lanes (blt_iff.1 some_) fun q => Nat.eq_of_testBit_eq fun i => by
      obtain ⟨b, found⟩ := each i
      have same : bitLines (fun r => odd (ofRec r).recs ((S.detectors ++ S.observables).getD i [])) S.lines 0 (carried _ 0 0 i) = some (carried _ A B i) := same i
      rw [bits_none, found] at same
      have := congrArg (fun s : Carried => s.1 q) (Option.some.inj same)
      rw [Nat.zero_testBit]; exact this.symm
    rfl
  · obtain ⟨b, found⟩ := each i
    have none : bitLines (fun r => odd (ofRec r).recs ((S.detectors ++ S.observables).getD i [])) S.lines 0 (carried _ 0 0 i) = Option.none := none
    rw [bits_none, found] at none
    cases none

end LerProof.Born
