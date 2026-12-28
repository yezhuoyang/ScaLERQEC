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
end Noise
open Noise

/-! ## `Found.checked`, on numbers, in three parts

Each part is computed for itself, so that the kernel can free the memory. -/

namespace Found
variable {n : ℕ} (f : Found) (e : Experiment n)

/-- The circuit is the program, and the event is about these operators. -/
def same : Bool := e.same f.given && decide (e.asked = some (f.asked, f.operators))
/-- Without errors nothing is flipped. -/
def quiet : Bool := (vectors e.bits.length).all fun x => match e.start x, steps f.given (clean (unroll e.circuit)) with
  | some start, some c => f.asked.settled start c f.operators
  | _, _ => false
/-- The errors flip what the table says. -/
def table : Bool := (vectors e.bits.length).all fun x => 
  match (e.start x).bind fun start => f.asked.quick (n + e.apart.length) start f.given (unroll e.circuit) f.operators with
  | some T => placesOf T (f.asked.bits.length + f.asked.parts.length) [(f.parameter, 1, 1, 1)] f.parts f.errors f.most.1 f.most.2 f.places
  | none => false

variable {f e}
theorem checked_of (same : f.same e = true) (quiet : f.quiet e = true) (table : f.table e = true) : f.checked e = true := by
  simp only [Found.same, Found.quiet, Found.table, checked, Bool.and_eq_true, List.all_eq_true] at same quiet table ⊢
  refine ⟨same, fun x hx => ?_⟩
  have h := quiet x hx
  have g := table x hx
  split at h
  · rename_i start c h1 h2
    simp only [h1, h2, Bool.and_eq_true, Option.bind_some] at g ⊢
    refine ⟨h, ?_⟩
    split at g
    · rename_i T h3; rw [Asked.quick_right h3]; exact g
    · cases g
  · cases h
end Found
end LogicalQ
