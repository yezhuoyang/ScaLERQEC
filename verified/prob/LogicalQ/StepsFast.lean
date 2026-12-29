import LogicalQ.Steps
import LogicalQ.NoiseFast
/-!
# What Lean computes before a derivation, fast

`Found.checked` asks for the table of errors of `FinalState.lean`, and this is slow in the kernel of Lean if there are many qubits.  `Asked.quick` finds the same
with the large numbers of `NoiseFast.lean`, and `Found.checked_of` says that this is enough.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open ScalerCore.Clifford (Op Product Pos after after_append)

namespace Noise
section
variable {w D n : ℕ} {tail : List Op}

/-- `walk_right`, if the operations `tail` come after the circuit. -/
theorem walk_to {c : List Step} : ∀ {p : Pos} {r : List (Step × Pos)} {l : List Found} {e : Found},
    e.Shows w { before := (goBack D tail (after (allOps c) p) {}).2 } → walk w D (places c p r).1 [e] = some l →
    ∃ m, List.Forall₂ (Found.Shows w) m (lookTo D tail c p) ∧ walk w D r m = some l := by
  induction c with
  | nil => exact fun {p r l e} he h => ⟨[e], .cons he .nil, h⟩
  | cons s c ih =>
    intro p r l e he h
    have : (Nat.beq p.recs p.recs && Nat.beq p.dets p.dets) = true := by simp
    rw [places, this, cond_true] at h
    obtain ⟨m, hm, h⟩ := ih (by rwa [allOps_cons, after_append, after_append] at he) h
    rw [walk] at h
    simp only [Bool.cond_eq_ite] at h
    split_ifs at h with ok
    simp only [Bool.and_eq_true] at ok
    obtain ⟨-, b2, -⟩ := goFlat_right (head_shows hm) ok.1
    obtain ⟨a1, a2, -⟩ := goFlat_right b2 ok.2.1
    exact ⟨_, .cons ⟨a2, b2, a1⟩ hm, h⟩

/-- `rowsOf`, on numbers -/
def rowsFound (w : ℕ) (l : List Found) (m : ℕ) : List Source → ℕ → List Fault
  | [], _ => []
  | s :: S, r => s.found w l m r :: rowsFound w l m S (s.next r)

theorem rowsFound_eq {l : List Found} {L : List Seen} (hl : List.Forall₂ (Found.Shows w) l L) {k : ℕ} : ∀ {S : List Source} {r : ℕ}, rowsFound w l k S r = rowsOf L k S r := by
  intro S
  induction S with
  | nil => intro r; rfl
  | cons s S ih => intro r; rw [rowsFound, rowsOf, found_eq hl, ih]

/-- `Asked.table`, on numbers -/
def Asked.quick (A : Asked) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (Ps : List Product) : Option (List Fault) :=
  (steps given (clean circuit)).bind fun c => match places c (after (start.map fun x => (.pad x.2 : Op))) [] with
    | (r, last) =>
      let tail := A.tail Ps last.recs
      let e := goFlat (A.bits.length + A.parts.length) A.bits.length tail last {}
      bif e.1 && (e.2.2.known && ((allOps c).all fun op => plain op && decide (op.isFault = false ∧ op.physical n)) && tail.all (fun op => decide (op.isFault = false ∧ op.physical n)) &&
          (decide (0 < start.length) && (A.fits last.recs Ps.length && (together Ps && ((reports circuit).isEmpty && (sources circuit).all (·.below n)))))) then
        (walk (A.bits.length + A.parts.length) A.bits.length r [⟨e.2.2, {}, []⟩]).map fun l => rowsFound (A.bits.length + A.parts.length) l 0 (sources circuit) 0
      else none

theorem Asked.quick_right {A : Asked} {start : Start} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product} {T : List Fault}
    (h : A.quick n start given circuit Ps = some T) : A.table n start given circuit Ps = some T := by
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.1 h
  rw [Asked.table, hc, Option.bind_some]
  have last := places_eq c (after (start.map fun x => (.pad x.2 : Op))) []
  generalize hr : places c (after (start.map fun x => (.pad x.2 : Op))) [] = r at h last
  obtain ⟨r, last'⟩ := r
  obtain rfl : last' = after (allOps c) (after (start.map fun x => (.pad x.2 : Op))) := last
  have base : (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs = (after (allOps c) (after (start.map fun x => (.pad x.2 : Op)))).recs := by
    rw [after_append]
  simp only [Bool.cond_eq_ite] at h ⊢
  split_ifs at h with ok
  obtain ⟨l, hl, e⟩ := Option.map_eq_some_iff.1 h
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
  rw [base]
  set last := after (allOps c) (after (start.map fun x => (.pad x.2 : Op)))
  obtain ⟨-, b, -⟩ := goFlat_right (w := A.bits.length + A.parts.length) .empty ok.1
  rw [show r = (places c (after (start.map fun x => (.pad x.2 : Op))) []).1 by rw [hr]] at hl
  obtain ⟨m, hm, e'⟩ := walk_to ⟨b, .empty, rfl⟩ hl
  obtain rfl : m = l := Option.some.inj e'
  rw [rowsFound_eq hm] at e
  obtain ⟨-, ⟨⟨-, h1⟩, h2⟩, h3, h4, h5, h6, h7⟩ := ok
  have physical : ∀ op ∈ allOps c ++ A.tail Ps last.recs, op.isFault = false ∧ op.physical n := fun op hop =>
    (List.mem_append.1 hop).elim (fun hop => (h1 op hop).2) (h2 op)
  rw [if_pos ⟨physical, fun op hop => (h1 op hop).1, h3, h4, h5, h6, List.all_eq_true.2 h7⟩, e]
end

/-! ## Events that say: one bit of the answer is another one

For many logical qubits there are too many answers to look at all of them.  Here only the form of the event is looked at. -/

/-- The numbers of the inequalities, if the event is that one of them holds. -/
def Asked.Event.either : Asked.Event → Option (List ℕ)
  | .unequal k => some [k]
  | .or φ χ => φ.either.bind fun l => χ.either.map (l ++ ·)
  | _ => none

theorem Asked.Event.either_right {u : ℕ → Bool} : ∀ {φ : Asked.Event} {l : List ℕ}, φ.either = some l → φ.at u = l.any u := by
  intro φ
  induction φ with
  | unequal k => intro l h; obtain rfl := Option.some.inj h; simp [Asked.Event.at]
  | not φ => intro l h; cases h
  | and φ χ => intro l h; cases h
  | or φ χ ih ih' =>
    intro l h
    obtain ⟨a, ha, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.1 h
    rw [Asked.Event.at, ih ha, ih' hb, List.any_append]

/-- The inequality number `k` is about the bit `k` of the answer, and the event is that one of them holds. -/
def Asked.each (A : Asked) : Bool := decide (A.event.either = some (List.range A.parts.length)) && decide (A.parts.map (·.answer) = (List.range A.parts.length).map ([·]))

section
variable {A : Asked}

theorem Asked.each_at (h : A.each = true) (a : ℕ) (c : Option ℕ) : A.at a c = (List.range A.parts.length).any fun k => match c with
    | none => true
    | some c => a.testBit k ^^ c.testBit k := by
  simp only [Asked.each, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [Asked.at, Asked.Event.either_right h.1]
  have same {f g : ℕ → Bool} (l : List ℕ) (h : ∀ k ∈ l, f k = g k) : l.any f = l.any g := by
    rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
    exact ⟨fun ⟨k, m, e⟩ => ⟨k, m, h k m ▸ e⟩, fun ⟨k, m, e⟩ => ⟨k, m, (h k m).symm ▸ e⟩⟩
  refine same _ fun k hk => ?_
  have hk := List.mem_range.1 hk
  have answer : A.parts[k].answer = [k] := by
    have := congrArg (·[k]?) h.2
    simpa [hk] using this
  rw [List.getElem?_eq_getElem hk]
  cases c <;> simp [Unequal.at, answer, xorOf]

/-- If the answer is what the errors flip, `c = L(T)`, then the event does not happen. -/
theorem Asked.each_same (h : A.each = true) {T : Happened} {c : ℕ} (e : c = T.logical A.bits.length) : ¬ A.run ⟨T, some c⟩ := by
  rw [Asked.run, Asked.each_at h, e]; simp

/-- No answer is what two sets of errors flip that differ in a bit. -/
theorem Asked.each_other (h : A.each = true) {T S : Happened} (e : T.logical A.bits.length % 2 ^ A.parts.length ≠ S.logical A.bits.length % 2 ^ A.parts.length)
    (c : Option ℕ) : A.run ⟨T, c⟩ ∨ A.run ⟨S, c⟩ := by
  obtain ⟨k, hk, ne⟩ : ∃ k < A.parts.length, (T.logical A.bits.length).testBit k ≠ (S.logical A.bits.length).testBit k := by
    by_contra none
    push Not at none
    refine e (Nat.eq_of_testBit_eq fun k => ?_)
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hk : k < A.parts.length
    · rw [none k hk]
    · simp [hk]
  simp only [Asked.run, Asked.each_at h, List.any_eq_true, List.mem_range]
  cases c with
  | none => exact .inl ⟨k, hk, rfl⟩
  | some c =>
    by_cases t : (T.logical A.bits.length).testBit k = c.testBit k
    · exact .inr ⟨k, hk, by show (_ ^^ c.testBit k) = true; rw [← t]; simpa using ne.symm⟩
    · exact .inl ⟨k, hk, by simpa using t⟩
end
/-! ## Inputs with signs: `Z̄[i](q) = (−1)^x[i]`

Each sign that is known, each result without errors, and each comparison of the event is an XOR of bits of `x` and a constant.  So the kernel computes with these sums, one time for
all `x`, and not with the `2^k` values of `x`.  What the errors flip does not depend on `x`. -/

/-- `s ⊕ x[i] ⊕ x[j] ⊕ …`, where the numbers `i`, `j`, … are the ones of `mask` -/
structure SignSum where
  mask : ℕ
  s : Bool
deriving DecidableEq
def SignSum.at (k : ℕ) (x : List Bool) (a : SignSum) : Bool := (onesOf a.mask k).foldr (fun i b => x.getD i false ^^ b) a.s
def SignSum.xor (a b : SignSum) : SignSum := ⟨a.mask ^^^ b.mask, a.s ^^ b.s⟩

theorem foldr_ones (f : ℕ → Bool) (p : ℕ → Bool) (s : Bool) : ∀ l : List ℕ, (l.filter p).foldr (fun i b => f i ^^ b) s = (s ^^ l.foldr (fun i b => (p i && f i) ^^ b) false)
  | [] => by simp
  | i :: l => by
    rw [List.filter_cons]
    cases h : p i
    · simp [foldr_ones f p s l, h]
    · simp only [if_true, List.foldr_cons, foldr_ones f p s l, h, Bool.true_and]
      cases f i <;> simp

theorem SignSum.at_eq (k : ℕ) (x : List Bool) (a : SignSum) : a.at k x = (a.s ^^ (List.range k).foldr (fun i b => (a.mask.testBit i && x.getD i false) ^^ b) false) := by
  rw [SignSum.at, onesOf_eq, foldr_ones]

theorem SignSum.at_xor {k : ℕ} {x : List Bool} (a b : SignSum) : (a.xor b).at k x = (a.at k x ^^ b.at k x) := by
  have four : ∀ a b c u v : Bool, (((a ^^ b) && c) ^^ (u ^^ v)) = (((a && c) ^^ u) ^^ ((b && c) ^^ v)) := by decide
  have all : ∀ l : List ℕ, l.foldr (fun i c => ((a.mask ^^^ b.mask).testBit i && x.getD i false) ^^ c) false =
      (l.foldr (fun i c => (a.mask.testBit i && x.getD i false) ^^ c) false ^^ l.foldr (fun i c => (b.mask.testBit i && x.getD i false) ^^ c) false) := fun l => by
    induction l with
    | nil => rfl
    | cons i l ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, Nat.testBit_xor]
      exact four _ _ _ _ _
  simp only [SignSum.at_eq, SignSum.xor, all]
  cases a.s <;> cases b.s <;> simp

@[simp] theorem SignSum.at_const {k : ℕ} {x : List Bool} (s : Bool) : (⟨0, s⟩ : SignSum).at k x = s := by
  rw [SignSum.at_eq]
  have : ∀ l : List ℕ, l.foldr (fun i c => ((0 : ℕ).testBit i && x.getD i false) ^^ c) false = false := fun l => by induction l <;> simp_all
  rw [this]; simp

/-- What is known at the beginning, for all `x` -/
abbrev SignSums := List (Product × SignSum)
def SignSums.at (k : ℕ) (x : List Bool) (start : SignSums) : Start := start.map fun l => (l.1, l.2.at k x)

theorem SignSums.look {k : ℕ} {x : List Bool} {P : Product} : ∀ start : SignSums, (start.at k x).lookup P = (start.lookup P).map (·.at k x)
  | [] => rfl
  | (Q, a) :: l => by
    have ih := SignSums.look (k := k) (x := x) (P := P) l
    simp only [SignSums.at, List.map_cons, List.lookup_cons] at ih ⊢
    split <;> simp_all

/-- `keeps`, for all `x` -/
def keepsAll (start : SignSums) : List Op → Option (List SignSum)
  | [] => some []
  | .measure neg P :: c => (start.lookup P).bind fun v => (keepsAll start c).map (⟨v.mask, v.s ^^ neg⟩ :: ·)
  | _ => none

theorem keeps_at {k : ℕ} {x : List Bool} {start : SignSums} : ∀ {c : List Op} {v : List SignSum}, keepsAll start c = some v → keeps (start.at k x) c = some (v.map (·.at k x)) := by
  intro c
  induction c with
  | nil => intro v h; simp only [keepsAll, Option.some.injEq] at h; subst h; rfl
  | cons op c ih =>
    intro v h
    cases op with
    | measure neg P =>
      simp only [keepsAll, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨a, ha, w, hw, rfl⟩ := h
      have one : (⟨a.mask, a.s ^^ neg⟩ : SignSum).at k x = (a.at k x ^^ neg) := by
        have := SignSum.at_xor (k := k) (x := x) a ⟨0, neg⟩
        rwa [SignSum.at_const, SignSum.xor, Nat.xor_zero] at this
      simp only [keeps, SignSums.look, ha, Option.map_some, Option.bind_some, ih hw, List.map_cons, one]
    | _ => simp [keepsAll] at h

def xorAll (l : List ℕ) (r : ℕ → SignSum) : SignSum := l.foldr (fun i a => (r i).xor a) ⟨0, false⟩
theorem xorAll_at {k : ℕ} {x : List Bool} (l : List ℕ) (r : ℕ → SignSum) : (xorAll l r).at k x = xorOf l fun i => (r i).at k x := by
  induction l with
  | nil => exact SignSum.at_const _
  | cons i l ih => rw [xorAll, List.foldr_cons, SignSum.at_xor]; exact congrArg _ ih

/-- The check `Asked.settled`, for all `x` at the same time: the two sides of a comparison are the same sum. -/
def Asked.settledAll (A : Asked) (start : SignSums) (c : List Step) (Ps : List Product) : Bool :=
  match keepsAll start (allOps c ++ Ps.map (Op.measure false)) with
  | none => false
  | some v =>
    let base := (after ((start.map fun _ => (.pad false : Op)) ++ allOps c)).recs
    let r := fun i => (start.map (·.2) ++ v).getD i ⟨0, false⟩
    A.fits base Ps.length && A.bits.all (fun l => decide (xorAll l r = ⟨0, false⟩)) && 
      A.parts.zipIdx.all fun u => decide (xorAll u.1.operators (fun i => r (base + i)) = (xorAll u.1.results r).xor ⟨0, decide (u.2 ∈ A.minus)⟩)

theorem after_signs (start : SignSums) (x : List Bool) (k : ℕ) (p : Pos) : after ((start.at k x).map fun l => (.pad l.2 : Op)) p = after (start.map fun _ => (.pad false : Op)) p := by
  rw [(pads_branches 0 (start.at k x) p {recs := fun _ => false, out := fun _ => false, state := fun _ => 0}).2]
  have := (pads_branches 0 (start.map fun l => (l.1, false)) p {recs := fun _ => false, out := fun _ => false, state := fun _ => 0}).2
  rw [List.map_map] at this
  exact (by simp [SignSums.at] : _ = _).trans this.symm

theorem Asked.settledAll_right {A : Asked} {start : SignSums} {c : List Step} {Ps : List Product} (h : A.settledAll start c Ps = true) (k : ℕ) (x : List Bool) :
    A.settled (start.at k x) c Ps = true := by
  unfold Asked.settledAll at h
  split at h
  · cases h
  rename_i v hv
  have at' : ∀ i, (((start.at k x).map (·.2)) ++ v.map (·.at k x)).getD i false = ((start.map (·.2) ++ v).getD i ⟨0, false⟩).at k x := fun i => by
    rw [show ((start.at k x).map (·.2)) ++ v.map (·.at k x) = (start.map (·.2) ++ v).map (·.at k x) by simp [SignSums.at]]
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
    cases (start.map (·.2) ++ v)[i]? <;> simp
  have base : (after (((start.at k x).map fun l => (.pad l.2 : Op)) ++ allOps c)).recs = (after ((start.map fun _ => (.pad false : Op)) ++ allOps c)).recs := by
    rw [after_append, after_append, after_signs]
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨h0, h1⟩, h2⟩ := h
  simp only [Asked.settled, keeps_at hv, base, at', Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', beq_iff_eq]
  refine ⟨⟨h0, fun l hl => ?_⟩, fun u hu => ?_⟩
  · rw [← xorAll_at, h1 l hl, SignSum.at_const]
  · rw [← xorAll_at, ← xorAll_at, h2 u hu, SignSum.at_xor, SignSum.at_const, Bool.xor_right_comm, Bool.xor_self, Bool.false_xor]

/-- What the errors flip does not depend on the signs at the beginning. -/
theorem Asked.table_signs (A : Asked) (n : ℕ) (start : SignSums) (k : ℕ) (x y : List Bool) (given : List (List Op)) (circuit : List Noisy) (Ps : List Product) :
    A.table n (start.at k x) given circuit Ps = A.table n (start.at k y) given circuit Ps := by
  have size : ∀ x, (start.at k x).length = start.length := fun x => by simp [SignSums.at]
  simp only [Asked.table, after_append, after_signs, size]
end Noise
open Noise

/-- What is known at the beginning, for all `x` -/
def Experiment.signs {n : ℕ} (e : Experiment n) : Option SignSums := (e.lines.mapM id).map fun l => l.map fun c => (c.operator, ⟨c.sum, c.sign⟩)
theorem Experiment.start_signs {n : ℕ} (e : Experiment n) (x : List Bool) : e.start x = e.signs.map (·.at e.bits.length x) := by
  rw [Experiment.start, Experiment.signs, Option.map_map]
  congr 1
  funext l
  simp [SignSums.at, SignSum.at, Experiment.ones]

/-- `x = 0` is one of them. -/
theorem Experiment.start_zeros {n : ℕ} (e : Experiment n) (k : ℕ) : e.start (List.replicate k false) = e.start [] := by
  have zero : ∀ i, (List.replicate k false).getD i false = ([] : List Bool).getD i false := fun i => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_replicate]; split <;> rfl
  simp only [Experiment.start, zero]

/-! ## `Found.checked`, on numbers, in three parts

Each part is computed for itself, so that the kernel can free the memory. -/

namespace Found
variable {n : ℕ} (f : Found) (e : Experiment n)

/-- The circuit is the program, and the event is about these operators. -/
def same : Bool := e.same f.given && decide (e.asked = some (f.asked, f.operators))
/-- Without errors nothing is flipped, whatever `x` is. -/
def quiet : Bool := match e.signs, steps f.given (clean (unroll e.circuit)) with
  | some start, some c => f.asked.settledAll start c f.operators
  | _, _ => false
/-- The errors flip what the table says.  This is the same for all `x`. -/
def table : Bool := match (e.start []).bind fun start => f.asked.quick (n + e.apart.length) start f.given (unroll e.circuit) f.operators with
  | some T => f.placed T
  | none => false

variable {f e}
theorem checked_of_table {T : List Fault} {s : Start} (same : f.same e = true) (quiet : f.quiet e = true) (start : e.start [] = some s)
    (table : f.asked.table (n + e.apart.length) s f.given (unroll e.circuit) f.operators = some T) (placed : f.placed T = true) : f.checked e = true := by
  simp only [Found.same, checked, Bool.and_eq_true, List.all_eq_true] at same ⊢
  refine ⟨same, fun x hx => ?_⟩
  unfold Found.quiet at quiet
  split at quiet
  · rename_i signs c h1 h2
    rw [e.start_signs, h1, Option.map_some, Option.some.injEq] at start
    subst start
    simp only [e.start_signs, h1, h2, Option.map_some, Asked.table_signs _ _ _ _ x [], table, Bool.and_eq_true]
    exact ⟨Asked.settledAll_right quiet _ _, placed⟩
  · cases quiet

theorem checked_of (same : f.same e = true) (quiet : f.quiet e = true) (table : f.table e = true) : f.checked e = true := by
  unfold Found.table at table
  split at table
  · rename_i T h
    obtain ⟨s, h1, h2⟩ := Option.bind_eq_some_iff.1 h
    exact checked_of_table same quiet h1 (Asked.quick_right h2) table
  · cases table
end Found
end LogicalQ
