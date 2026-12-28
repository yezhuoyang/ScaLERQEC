import LogicalQ.Many
import LogicalQ.Repeat
/-!
# Any number of rounds of a large program

`Program.Meets.repeat` asks for every line of the specification which checks of the input it is about, and makes these checks again each time.  For a
code with hundreds of checks, this is too much for the kernel.  Here the checks are written down once, and numbers are compared instead of operators.

Nobody has to read this file.  It ends with `Many.repeat`, which says the same as `Program.Meets.repeat`.
-/
namespace LogicalQ.Many
variable {n : ℕ}

/-- Are these the same operators, in the same order? -/
def equal : List (Word n) → List (Word n) → Bool
  | [], [] => true
  | p :: l, q :: m => p.same q && equal l m
  | _, _ => false
theorem equal_right : ∀ {l m : List (Word n)}, equal l m = true → l = m
  | [], [], _ => rfl
  | p :: l, q :: m, h => by
    have h := Bool.and_eq_true_iff.1 h
    rw [Word.same_right h.1, equal_right h.2]
  | [], _ :: _, h | _ :: _, [], h => by cases h

/-- The same as `Program.again`, if `S` are the checks of the input -/
def again (j : ℕ) (p : Program n) (i o : List (Port n × Option ℕ)) (S : List (Word n)) (f : Term × Term) (m : ℕ) : Bool :=
  f.2.fits p.outputs &&
  cond ((quick_word o f.2.bare).same .one)
    (((quick_word i f.1).sg ((f.1.cond p.inputs).at [])).same (times j S .one m) ||
      ((quick_word i f.1).sg ((f.1.cond p.inputs).at [])).same (times j S .one m).neg)
    (((quick_word i f.1).sg ((f.1.cond p.inputs).at [])).same (quick_word o f.2.bare))
theorem again_right {j : ℕ} {p : Program n} {i o : List (Port n × Option ℕ)} (hj : n < 2 ^ j) (fi : i.all fits = true) (fo : o.all fits = true)
    (hi : i.map (·.1) = p.inputs) (ho : o.map (·.1) = p.outputs) {f : Term × Term} {m : ℕ}
    (h : again j p i o (unsigned p.inputs) f m = true) : p.again f m = true := by
  rw [again, quick_word_right fi, quick_word_right fo, hi, ho, times, gather_right hj, Word.one_mul, Bool.and_eq_true] at h
  obtain ⟨fit, h⟩ := h
  rw [Program.again, fit, Bool.true_and]
  split
  · rename_i e
    have self : (Word.one : Word n).same .one = true := by simp [Word.same]
    rw [e, self, cond_true, Bool.or_eq_true] at h
    rw [Bool.or_eq_true, decide_eq_true_eq, decide_eq_true_eq]
    exact h.imp Word.same_right Word.same_right
  · rename_i e
    cases c : (f.2.bare.word p.outputs).same .one
    · rw [c, cond_false] at h
      exact decide_eq_true (Word.same_right h)
    · exact absurd (Word.same_right c) e

/-- **H-repeat for large programs.**  `S` are all checks of the blocks that go in, and the same ones come out. -/
theorem «repeat» {p : Program n} {spec : List (Term × Term)} (h : p.Meets spec) {S : List (Word n)} {used : List ℕ} (j : ℕ)
    (hj : Nat.blt n (Nat.pow 2 j) = true) (i o : List (Option ℕ)) (li : p.inputs.length ≤ i.length) (lo : p.outputs.length ≤ o.length)
    (fi : (p.inputs.zip i).all fits = true) (fo : (p.outputs.zip o).all fits = true)
    (before : equal (quick_checks (p.inputs.zip i)) S = true) (after : equal (quick_checks (p.outputs.zip o)) S = true)
    (plain : (decide (p.known = 0) && (signed p.inputs).isEmpty && (signed p.outputs).isEmpty && p.circuit.near 0 &&
      p.outputs.all (·.low p.circuit.size) && decide (spec.length = used.length)) = true)
    (lines : ((spec.zip used).all fun x => again j p (p.inputs.zip i) (p.outputs.zip o) S x.1 x.2) = true) (k : ℕ) :
    (p.times k).Meets (spec.flatMap (repeated p.outputs k)) := by
  refine h.repeat used ?_ k
  have hj := Nat.le_of_ble_eq_true hj
  have before := equal_right before; have after := equal_right after
  rw [quick_checks_right fi, List.map_fst_zip li] at before
  rw [quick_checks_right fo, List.map_fst_zip lo] at after
  subst before
  simp only [Bool.and_eq_true] at plain
  obtain ⟨⟨⟨⟨⟨known, noneIn⟩, noneOut⟩, near⟩, low⟩, len⟩ := plain
  simp only [Program.repeats, Bool.and_eq_true]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨known, noneIn⟩, noneOut⟩, near⟩, low⟩, ?_⟩, ?_⟩, len⟩, List.all_eq_true.2 fun x m => ?_⟩
  · rw [after]; exact List.all_eq_true.2 fun s m => List.contains_iff_mem.2 m
  · rw [after]; exact List.all_eq_true.2 fun s m => List.contains_iff_mem.2 m
  · exact again_right hj fi fo (List.map_fst_zip li) (List.map_fst_zip lo) (List.all_eq_true.1 lines x m)
end LogicalQ.Many
