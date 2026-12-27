import LogicalQ.Block
/-!
# Recursion

`f 0 = base` and `f (k + 1) = first ;; if e { more ;; f k } else { rest }`.  One turn has lines like every other circuit, and `f k`
counts as the line `{ A } f k { B }`.  If all of them are right, then `f k` meets `A ↦ B` for every `k` (`H_rec`).

`first`, `more` and `rest` may only use results of the same turn, because nobody knows how many others are there.
-/
namespace LogicalQ
variable {n : ℕ}

/-! ## Circuits that use only their own results -/

/-- The condition looks only at the last `j` results. -/
def Cond.own : Cond → ℕ → Bool
  | sum m, _ => m = 0
  | back k, j => k < j
  | not e, j => e.own j
  | and e f, j => e.own j && f.own j
  | or e f, j => e.own j && f.own j
  | xor e f, j => e.own j && f.own j
/-- So do all conditions of the circuit, which starts with `j` results that it may use. -/
def Circuit.own : Circuit n → ℕ → Bool
  | seq c d, j => c.own j && d.own (j + c.size)
  | ite e c d, j => e.own j && c.own j && d.own j
  | _, _ => true

theorem Cond.own_right {u : Record} (s : Record) (e : Cond) (h : e.own u.length = true) : e.at (u ++ s) = e.at u := by
  induction e with
  | sum m => simp only [own, decide_eq_true_eq] at h; subst h; simp [Cond.at, value_zero]
  | back k => simp only [own, decide_eq_true_eq] at h; simp [Cond.at, List.getElem?_append_left h]
  | not e h' => simp only [Cond.at, h' h]
  | _ => simp_all [own, Cond.at]

namespace Circuit
open Assertion

theorem own_pad {s : Record} (k : ℕ) : ∀ {u t K}, Run (pad k : Prog n) (u ++ s) t K → ∃ v, t = v ++ s ∧ Run (pad k : Prog n) u v K := by
  induction k with
  | zero => rintro u _ _ ⟨⟩; exact ⟨u, rfl, .skip⟩
  | succ k ih =>
    intro u t K r; cases r with | seq r q => cases r with | meas v =>
    obtain ⟨w, rfl, q'⟩ := ih (u := v :: u) q
    exact ⟨w, rfl, .seq (.meas v) q'⟩

/-- What was measured before does not matter. -/
theorem own_right {s : Record} (c : Circuit n) : ∀ {u t K}, c.own u.length = true → Run c.prog (u ++ s) t K →
    ∃ v, t = v ++ s ∧ Run c.prog u v K := by
  induction c with
  | skip => rintro u _ _ _ ⟨⟩; exact ⟨u, rfl, .skip⟩
  | abort => rintro _ _ _ _ ⟨⟩
  | rot p => rintro u _ _ _ ⟨⟩; exact ⟨u, rfl, .rot⟩
  | meas p => intro u t K _ r; cases r with | meas v => exact ⟨v :: u, rfl, .meas v⟩
  | seq c d hc hd =>
    intro u t K h r; simp only [own, Bool.and_eq_true] at h
    cases r with | seq r q =>
    obtain ⟨v, rfl, r'⟩ := hc h.1 r
    obtain ⟨w, rfl, q'⟩ := hd (by rw [size_right c r']; exact h.2) q
    exact ⟨w, rfl, .seq r' q'⟩
  | ite e c d hc hd =>
    intro u t K h r; simp only [own, Bool.and_eq_true] at h
    cases r with
    | yes x r => cases r with | seq r q =>
      obtain ⟨v, rfl, r'⟩ := hc h.1.2 r; obtain ⟨w, rfl, q'⟩ := own_pad _ q
      exact ⟨w, rfl, .yes (by rw [← x, e.own_right s h.1.1]) (.seq r' q')⟩
    | no x r => cases r with | seq r q =>
      obtain ⟨v, rfl, r'⟩ := hd h.2 r; obtain ⟨w, rfl, q'⟩ := own_pad _ q
      exact ⟨w, rfl, .no (by rw [← x, e.own_right s h.1.1]) (.seq r' q')⟩

theorem unpad_plain (B : Word n) (k : ℕ) : ∀ N, unpad N k (.is B 0) = .is B 0 := by
  induction k with
  | zero => exact fun _ => rfl
  | succ k ih => intro N; rw [unpad, ih]; simp [Assertion.last, subst, Word.sg]
end Circuit

/-! ## One turn -/

/-- The lines of one turn: `first`, then `{ middle } if e { more ;; again } else { rest }`. -/
structure Turn (n : ℕ) where
  first : Derivation n
  middle : Assertion n
  e : Cond
  more : Derivation n
  rest : Derivation n
namespace Turn

/-- One turn, where `c` is what comes again -/
def circuit (t : Turn n) (c : Circuit n) : Circuit n := .seq t.first.circuit (.ite t.e (.seq t.more.circuit c) t.rest.circuit)
def again (base : Circuit n) (t : Turn n) : ℕ → Circuit n
  | 0 => base
  | k + 1 => t.circuit (again base t k)

/-- Is every line of the turn right?  The last line of `more` has to give `{ A }`, and after the recursion comes `{ B }`. -/
def ok (t : Turn n) (A B : Word n) : Bool :=
  let N := t.first.circuit.size
  let again : Assertion n := .only N t.e (.is A 0)
  let last : Assertion n := .only N (.not t.e) (.is B 0)
  t.first.first t.middle = .is A 0 && t.first.ok 0 t.middle && t.first.circuit.own 0 &&
  t.middle.both (fun a b => a = b) (.branch N t.e (t.more.first again) (t.rest.first last)) && t.e.own N &&
  t.more.ok N again && t.more.circuit.own N && t.rest.ok N last && t.rest.circuit.own N

open Circuit in
theorem right {t : Turn n} {base : Derivation n} {A B : Word n} (h : t.ok A B = true) (start : base.first (.is B 0) = .is A 0)
    (hb : base.ok 0 (.is B 0) = true) (own : base.circuit.own 0 = true) :
    ∀ k {s u K}, Run (again base.circuit t k).prog s u K → Right (.is A.pauli) (.is B.pauli) K := by
  have plain : ∀ (W : Word n) (s : Record), (Assertion.is W 0).at s = .is W.pauli := by
    intro W s; simp [Assertion.at, value_zero, Pauli.sg]
  simp only [ok, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩ := h
  intro k; induction k with
  | zero =>
    intro s u K r
    obtain ⟨v, -, r'⟩ := Circuit.own_right (s := s) (u := []) _ own r
    have := base.right hb rfl r'
    rwa [start, plain, plain] at this
  | succ k ih =>
    intro s u K r
    cases r with | seq r q =>
    obtain ⟨v, rfl, r'⟩ := Circuit.own_right (s := s) (u := []) _ h3 r
    have l : v.length = t.first.circuit.size := by rw [size_right _ r']; simp
    have one := t.first.right h2 rfl r'
    rw [h1, plain] at one
    refine one.trans ?_
    refine .of_both h4 ?_
    rw [Assertion.at_branch _ l]
    cases q with
    | yes x q =>
      rw [t.e.own_right s (by rw [l]; exact h5)] at x
      rw [if_pos x]
      have := padded (w := .is B 0) (x := (t.more.first (.only t.first.circuit.size t.e (.is A 0))).at v) rfl ?_ q
      · rwa [plain] at this
      intro w K q; rw [unpad_plain, plain]
      cases q with | seq q p =>
      obtain ⟨w', rfl, q'⟩ := Circuit.own_right (s := s) (u := v) _ (by rw [l]; exact h7) q
      have := taken l x q' (t.more.right h6 l q')
      rw [plain] at this
      exact this.trans (ih p)
    | no x q =>
      rw [t.e.own_right s (by rw [l]; exact h5)] at x
      rw [if_neg (by simp [x])]
      have := padded (w := .is B 0) (x := (t.rest.first (.only t.first.circuit.size (.not t.e) (.is B 0))).at v) rfl ?_ q
      · rwa [plain] at this
      intro w K q; rw [unpad_plain, plain]
      obtain ⟨w', rfl, q'⟩ := Circuit.own_right (s := s) (u := v) _ (by rw [l]; exact h9) q
      have := taken l (e := .not t.e) (by simp [Cond.at, x]) q' (t.rest.right h8 l q')
      rwa [plain] at this

end Turn

/-- **H-rec: if every line of the last turn and of one other turn is right, the circuit meets the specification, whatever `k` is.** -/
theorem H_rec (t : Turn n) (base : Derivation n) (A B : Word n) (start : base.first (.is B 0) = .is A 0)
    (hb : base.ok 0 (.is B 0) = true) (own : base.circuit.own 0 = true) (h : t.ok A B = true) (k : ℕ) :
    Meets (t.again base.circuit k) A (.is B 0) := by
  intro u K r
  refine ⟨B.pauli, by simp [Assertion.at, value_zero, Pauli.sg], ?_⟩
  rcases t.right h start hb own k r with rfl | x | ⟨b, x, e⟩
  · simp
  · cases x
  · cases x; exact e

/-- From such a flow to a line of the specification.  Its sign uses no result, so it is the same for every `k`. -/
theorem Meets.every {S : List (Word n)} {p : Program n} {f : Term × Term} {A B : Word n} (h : Meets p.circuit A (.is B 0)) (a : p.before f = A)
    (own : (f.2.cond p.outputs).own 0 = true) (b : (f.2.word p.outputs).sg ((f.2.cond p.outputs).at []) = B) (none : p.known = 0 := by rfl) :
    On S p.circuit (p.before f) (p.after f) := by
  subst a b
  refine .zero fun ψ _ t K r => ?_
  obtain ⟨b, e, k⟩ := h t K r
  refine ⟨b, ?_, congrArg (· ψ) k⟩
  have same : (f.2.cond p.outputs).at t = (f.2.cond p.outputs).at [] := by simpa using Cond.own_right (u := []) t _ own
  have size : t.length = p.size := by rw [Program.size, none]; simpa using Circuit.size_right _ r
  rw [Program.after_at _ size, Program.sign, if_pos none, same, ← e]
  simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false, Word.pauli_sg]

/-! ## An example: again until it works, at most `k` times -/
namespace Example
open Circuit
def loop : ℕ → Circuit 2
  | 0 => .abort ;; .skip
  | k + 1 => (.meas (.X 0) ;; .meas ((Word.Z 0).mul (.Z 1)) ;; .skip) ;; .ite (.back 0) (.skip ;; loop k) .skip
def turn (e : Cond) (m : ℕ) : Turn 2 :=
  ⟨.line (.is .one 0) (.meas (.X 0)) <| .line (.is .one 0) (.meas ((Word.Z 0).mul (.Z 1))) .done,
    .cases m (.is .one 0) (.is ((Word.Z 0).mul (.Z 1)) 0), e, .done, .done⟩
def last : Derivation 2 := .line (.is .one 0) .abort .done
theorem same : ∀ k, loop k = Turn.again last.circuit (turn (.back 0) 2) k
  | 0 => rfl
  | k + 1 => by rw [loop, same k]; rfl
theorem loop_right (k : ℕ) : Meets (loop k) .one (.is ((Word.Z 0).mul (.Z 1)) 0) := by
  rw [same]; exact H_rec _ _ _ _ rfl (by decide +kernel) (by decide +kernel) (by decide +kernel) k
/-! The wrong result, a result from an earlier turn, and a wrong sign -/
example : ¬(turn (.back 1) 1).ok .one ((Word.Z 0).mul (.Z 1)) := by decide +kernel
example : ¬(turn (.back 2) 2).ok .one ((Word.Z 0).mul (.Z 1)) := by decide +kernel
example : ¬(turn (.back 0) 2).ok .one ((Word.Z 0).mul (.Z 1)).neg := by decide +kernel
end Example
end LogicalQ
