import DecoderProof.Machine
/-!
# DecoderIR with memory and loops

A decoder for thousands of detectors keeps its data in tables and goes through them in loops.  This is the language for such
programs: variables and a memory of 32-bit words, assignments, branches, loops, and `check`, which gives up unless a
condition holds.  A program that checks the work of another one needs this: it ends with an answer, or it refuses.

`run` says what a program does, and the compiler (`DecoderProof.Compile`) keeps exactly this.  `wp p Q s` says that the program `p`,
started in the state `s`, ends without reading or writing outside its memory, and that `Q` holds then, unless it refuses.
-/
namespace DecoderProof.IR

/-- Expressions: a constant, a variable, the word at an address, an operation. -/
inductive Exp where
  | num (n : Nat)
  | var (x : Nat)
  | at (a : Exp)
  | op (o : Op) (a b : Exp)
deriving DecidableEq, Repr

inductive Stmt where
  /-- Do nothing. -/
  | skip
  /-- Give the variable `x` the value of `e`. -/
  | set (x : Nat) (e : Exp)
  /-- Write the value of `e` to the address `a`. -/
  | store (a e : Exp)
  | seq (p q : Stmt)
  /-- `p` if the value of `c` is not zero, else `q`. -/
  | ite (c : Exp) (p q : Stmt)
  /-- `p` again and again, as long as the value of `c` is not zero. -/
  | loop (c : Exp) (p : Stmt)
  /-- Refuse, that is, end the whole program without an answer, if the value of `c` is zero. -/
  | check (c : Exp)
deriving DecidableEq, Repr

/-- Variables, memory, and the number of words in the memory. -/
structure State where
  var : Nat → Nat
  mem : Nat → Nat
  room : Nat

/-- The state in which a program starts with this memory. -/
def begin (memory : List Nat) : State := ⟨fun _ => 0, fun a => memory.getD a 0, memory.length⟩

def Exp.val (s : State) : Exp → Nat
  | .num n => n
  | .var x => s.var x
  | .at a => s.mem (a.val s)
  | .op o a b => o.eval (a.val s) (b.val s)

/-- The expression reads only inside the memory. -/
def Exp.ok (s : State) : Exp → Prop
  | .num _ | .var _ => True
  | .at a => a.ok s ∧ a.val s < s.room
  | .op _ a b => a.ok s ∧ b.ok s

instance Exp.decideOk (s : State) : (e : Exp) → Decidable (e.ok s)
  | .num _ | .var _ => isTrue trivial
  | .at a => @instDecidableAnd _ _ (Exp.decideOk s a) _
  | .op _ a b => @instDecidableAnd _ _ (Exp.decideOk s a) (Exp.decideOk s b)

/-- How a run ends. -/
inductive Outcome where
  | done (s : State)
  | refused
  /-- It left the memory, or it needs more turns than it got. -/
  | failed

/-- Run a program.  All loops one after the other get `f` turns, those inside of a loop as many as are left. -/
def run (f : Nat) (p : Stmt) (s : State) : Outcome :=
  match p with
  | .skip => .done s
  | .set x e => if e.ok s then .done { s with var := write s.var x (e.val s) } else .failed
  | .store a e => if a.ok s ∧ e.ok s ∧ a.val s < s.room then .done { s with mem := write s.mem (a.val s) (e.val s) } else .failed
  | .seq p q => match run f p s with
    | .done t => run f q t
    | o => o
  | .ite c p q => if c.ok s then if c.val s = 0 then run f q s else run f p s else .failed
  | .loop c p => if c.ok s then if c.val s = 0 then .done s else
      match f with
      | 0 => .failed
      | f + 1 => match run f p s with
        | .done t => run f (.loop c p) t
        | o => o
    else .failed
  | .check c => if c.ok s then if c.val s = 0 then .refused else .done s else .failed
termination_by (f, sizeOf p)

/-! ## What holds after a run -/

/-- `n` turns of a loop, then its end. -/
def turns (body : (State → Prop) → State → Prop) (c : Exp) (Q : State → Prop) : Nat → State → Prop
  | 0, s => c.ok s ∧ c.val s = 0 ∧ Q s
  | n + 1, s => c.ok s ∧ c.val s ≠ 0 ∧ body (turns body c Q n) s

/-- The weakest precondition: started in `s`, the program refuses or ends in a state with `Q`. -/
def wp : Stmt → (State → Prop) → State → Prop
  | .skip, Q, s => Q s
  | .set x e, Q, s => e.ok s ∧ Q { s with var := write s.var x (e.val s) }
  | .store a e, Q, s => a.ok s ∧ e.ok s ∧ a.val s < s.room ∧ Q { s with mem := write s.mem (a.val s) (e.val s) }
  | .seq p q, Q, s => wp p (wp q Q) s
  | .ite c p q, Q, s => c.ok s ∧ (c.val s ≠ 0 → wp p Q s) ∧ (c.val s = 0 → wp q Q s)
  | .loop c p, Q, s => ∃ n, turns (wp p) c Q n s
  | .check c, Q, s => c.ok s ∧ (c.val s ≠ 0 → Q s)

private theorem turns_mono {body : (State → Prop) → State → Prop} (mono : ∀ {Q Q' : State → Prop}, (∀ s, Q s → Q' s) →
    ∀ s, body Q s → body Q' s) {c : Exp} {Q Q' : State → Prop} (h : ∀ s, Q s → Q' s) :
    ∀ n s, turns body c Q n s → turns body c Q' n s
  | 0, s, ⟨o, z, q⟩ => ⟨o, z, h s q⟩
  | n + 1, s, ⟨o, z, q⟩ => ⟨o, z, mono (turns_mono mono h n) s q⟩

theorem wp_mono {p : Stmt} {Q Q' : State → Prop} (h : ∀ s, Q s → Q' s) (s : State) (w : wp p Q s) : wp p Q' s := by
  induction p generalizing Q Q' s with
  | skip => exact h s w
  | set => exact ⟨w.1, h _ w.2⟩
  | store => exact ⟨w.1, w.2.1, w.2.2.1, h _ w.2.2.2⟩
  | seq p q hp hq => exact hp (hq h) s w
  | ite c p q hp hq => exact ⟨w.1, fun e => hp h s (w.2.1 e), fun e => hq h s (w.2.2 e)⟩
  | loop c p hp => exact ⟨w.choose, turns_mono (fun h => hp h) h _ s w.choose_spec⟩
  | check => exact ⟨w.1, fun e => h s (w.2 e)⟩

/-- **The rule for loops** that count down.  `I k` holds when `k` turns are left. -/
theorem wp_loop {c : Exp} {p : Stmt} {Q : State → Prop} (I : Nat → State → Prop) {n : Nat} {s : State} (first : I n s)
    (step : ∀ k s, I (k + 1) s → c.ok s ∧ c.val s ≠ 0 ∧ wp p (I k) s) (last : ∀ s, I 0 s → c.ok s ∧ c.val s = 0 ∧ Q s) :
    wp (.loop c p) Q s := by
  refine ⟨n, ?_⟩
  induction n generalizing s with
  | zero => exact last s first
  | succ n ih =>
    obtain ⟨o, z, w⟩ := step n s first
    exact ⟨o, z, wp_mono (fun t => ih) s w⟩

/-- What the outcome of a run has to be for `wp`. -/
def Outcome.Meets (Q : State → Prop) : Outcome → Prop
  | .done t => Q t
  | .refused => True
  | .failed => False

/-- More turns do not change a run that has ended. -/
theorem run_more {f : Nat} {p : Stmt} {s : State} (h : run f p s ≠ .failed) (k : Nat) : run (f + k) p s = run f p s := by
  induction f, p, s using run.induct with
  | case1 f s => rw [run, run]
  | case2 f s x e _ => rw [run, run]
  | case3 f s x e _ => rw [run, run]
  | case4 f s a e _ => rw [run, run]
  | case5 f s a e _ => rw [run, run]
  | case6 f s p q t e hp hq =>
    rw [run, e] at h; rw [run, run, hp (by rw [e]; simp), e]; exact hq h
  | case7 f s p q e hp =>
    have ne : run f p s ≠ .failed := fun bad => by
      rw [run, bad] at h; exact h rfl
    rw [run, run, hp ne]
    cases r : run f p s with
    | done t => exact absurd r (e t)
    | _ => rfl
  | case8 f s c p q o z hq => rw [run, if_pos o, if_pos z] at h; rw [run, run, if_pos o, if_pos z, if_pos o, if_pos z, hq h]
  | case9 f s c p q o z hp => rw [run, if_pos o, if_neg z] at h; rw [run, run, if_pos o, if_neg z, if_pos o, if_neg z, hp h]
  | case10 f s c p q o => rw [run, run, if_neg o, if_neg o]
  | case11 f s c p o z => rw [run.eq_def, run.eq_def]; simp only [if_pos o, if_pos z]
  | case12 s c p o z => rw [run, if_pos o, if_neg z] at h; exact absurd rfl h
  | case13 s c p o z f t e hp hq =>
    rw [run, if_pos o, if_neg z] at h ⊢
    simp only [e] at h
    rw [show f + 1 + k = (f + k) + 1 by omega, run, if_pos o, if_neg z]
    simp only [hp (by rw [e]; simp), e]
    exact hq h
  | case14 s c p o z f e hp =>
    rw [run, if_pos o, if_neg z] at h ⊢
    have ne : run f p s ≠ .failed := fun bad => by simp only [bad] at h; exact h rfl
    rw [show f + 1 + k = (f + k) + 1 by omega, run, if_pos o, if_neg z]
    simp only [hp ne]
  | case15 f s c p o => rw [run.eq_def, run.eq_def]; simp only [if_neg o]
  | case16 f s c o z => rw [run, run]
  | case17 f s c o z => rw [run, run]
  | case18 f s c o => rw [run, run]

/-- **The rules are right**: if `wp p Q s` holds, then the run ends if it gets enough turns, and it refuses or `Q` holds. -/
theorem run_of_wp {p : Stmt} {Q : State → Prop} {s : State} (w : wp p Q s) : ∃ f, (run f p s).Meets Q := by
  induction p generalizing Q s with
  | skip => exact ⟨0, by rw [run]; exact w⟩
  | set x e => exact ⟨0, by rw [run, if_pos w.1]; exact w.2⟩
  | store a e => exact ⟨0, by rw [run, if_pos ⟨w.1, w.2.1, w.2.2.1⟩]; exact w.2.2.2⟩
  | seq p q hp hq =>
    obtain ⟨f, h⟩ := hp w
    cases e : run f p s with
    | failed => rw [e] at h; exact h.elim
    | refused => exact ⟨f, by rw [run, e]; exact trivial⟩
    | done t =>
      rw [e] at h
      obtain ⟨g, h'⟩ := hq h
      refine ⟨f + g, ?_⟩
      have ne : run g q t ≠ .failed := fun bad => by rw [bad] at h'; exact h'
      rw [run, run_more (by rw [e]; simp), e]
      simp only
      rw [Nat.add_comm, run_more ne]
      exact h'
  | ite c p q hp hq =>
    by_cases z : c.val s = 0
    · obtain ⟨f, h⟩ := hq (w.2.2 z); exact ⟨f, by rw [run, if_pos w.1, if_pos z]; exact h⟩
    · obtain ⟨f, h⟩ := hp (w.2.1 z); exact ⟨f, by rw [run, if_pos w.1, if_neg z]; exact h⟩
  | loop c p hp =>
    obtain ⟨n, w⟩ := w
    induction n generalizing s with
    | zero => exact ⟨0, by rw [run, if_pos w.1, if_pos w.2.1]; exact w.2.2⟩
    | succ n ih =>
      obtain ⟨o, z, w⟩ := w
      obtain ⟨f, h⟩ := hp w
      cases e : run f p s with
      | failed => rw [e] at h; exact h.elim
      | refused => exact ⟨f + 1, by rw [run, if_pos o, if_neg z]; simp only [e]; exact trivial⟩
      | done t =>
        rw [e] at h
        obtain ⟨g, h'⟩ := ih h
        have ne : run g (.loop c p) t ≠ .failed := fun bad => by rw [bad] at h'; exact h'
        refine ⟨f + g + 1, ?_⟩
        rw [run, if_pos o, if_neg z]
        simp only [run_more (f := f) (k := g) (by rw [e]; simp : run f p s ≠ .failed), e]
        rw [Nat.add_comm f g, run_more ne]
        exact h'
  | check c =>
    refine ⟨0, ?_⟩
    rw [run, if_pos w.1]
    split
    · trivial
    · exact w.2 ‹_›

/-- The program ends in the state `t`. -/
def Ends (p : Stmt) (s t : State) : Prop := ∃ f, run f p s = .done t

/-- The program refuses. -/
def Refuses (p : Stmt) (s : State) : Prop := ∃ f, run f p s = .refused

/-- Two runs with enough turns end in the same way. -/
theorem run_same {f g : Nat} {p : Stmt} {s : State} (hf : run f p s ≠ .failed) (hg : run g p s ≠ .failed) :
    run f p s = run g p s := by
  rw [← run_more hf g, ← run_more hg f, Nat.add_comm]

/-- A program with `wp` ends or refuses, not both, and `Q` holds where it ends. -/
theorem wp_ends {p : Stmt} {Q : State → Prop} {s : State} (w : wp p Q s) :
    (Refuses p s ∧ ∀ t, ¬ Ends p s t) ∨ ∃ t, Ends p s t ∧ Q t ∧ ¬ Refuses p s := by
  obtain ⟨f, h⟩ := run_of_wp w
  cases e : run f p s with
  | failed => rw [e] at h; exact h.elim
  | refused =>
    refine .inl ⟨⟨f, e⟩, fun t ⟨g, ht⟩ => ?_⟩
    have := run_same (f := f) (g := g) (by rw [e]; simp) (by rw [ht]; simp)
    rw [e, ht] at this; cases this
  | done t =>
    rw [e] at h
    refine .inr ⟨t, ⟨f, e⟩, h, fun ⟨g, ht⟩ => ?_⟩
    have := run_same (f := f) (g := g) (by rw [e]; simp) (by rw [ht]; simp)
    rw [e, ht] at this; cases this

theorem Ends.unique {p : Stmt} {s t t' : State} (h : Ends p s t) (h' : Ends p s t') : t = t' := by
  obtain ⟨f, e⟩ := h
  obtain ⟨g, e'⟩ := h'
  have := run_same (f := f) (g := g) (by rw [e]; simp) (by rw [e']; simp)
  rw [e, e'] at this; injection this

end DecoderProof.IR
