import DecoderProof.Compile
/-!
# Programs that always end

`p.safe` is the program `p` with two kinds of checks.  Before each access to the memory it compares the address with the size of
the memory, and in each turn of a loop it takes one from a counter of two words.  If an address is outside or the counter is zero, it refuses.
So it always ends, with an answer or without one, whatever `p` is and whatever is in the memory (`safe_total`).

With this, a theorem about a long program needs no invariants: `sandbox_runs` says for every memory that the machine code stops, and
that it stops with the answer of the program, or with none if the program has none.  A decoder without an answer counts as wrong.
-/
namespace DecoderProof.IR

/-! ## The checks -/

/-- The addresses that an expression reads, in their order. -/
def Exp.reads : Exp → List Exp
  | .num _ | .var _ => []
  | .at a => a.reads ++ [a]
  | .op _ a b => a.reads ++ b.reads

/-- The address is a constant below `low`. -/
def Exp.low (low : Nat) : Exp → Bool
  | .num k => k < low
  | _ => false

/-- Run `p` if the addresses are inside the memory, whose size is in the variable `bound`.  It is known to be `low` or more. -/
def inside (low bound : Nat) (as : List Exp) (p : Stmt) : Stmt :=
  as.foldr (fun a q => if a.low low then q else .seq (.check (.op .ltu a (.var bound))) q) p

/-- Take one from the turns that are left, or refuse if there are none.  This number has two words, the high one in the variable 20 and the
low one in the variable 21. -/
def pay : Stmt :=
  .seq (.ite (.var 21) .skip (.seq (.check (.var 20)) (.set 20 (.op .sub (.var 20) (.num 1)))))
    (.set 21 (.op .sub (.var 21) (.num 1)))

/-- The program with checks.  All its loops take their turns from the same number. -/
def Stmt.safe (low : Nat) : Stmt → Stmt
  | .skip => .skip
  | .set x e => inside low 22 e.reads (.set x e)
  | .store a e => inside low 22 (a.reads ++ (e.reads ++ [a])) (.store a e)
  | .seq p q => .seq (p.safe low) (q.safe low)
  | .ite c p q => inside low 22 c.reads (.ite c (p.safe low) (q.safe low))
  | .loop c p => .seq (inside low 22 c.reads .skip) (.loop c (.seq pay (.seq (p.safe low) (inside low 22 c.reads .skip))))
  | .check c => inside low 22 c.reads (.check c)

/-- The program does not set the variable `x`. -/
def Stmt.spares (x : Nat) : Stmt → Bool
  | .set y _ => y != x
  | .seq p q | .ite _ p q => p.spares x && q.spares x
  | .loop _ p => p.spares x
  | _ => true

/-! ## Addresses -/

/-- Each expression can be computed if the addresses before it are inside the memory. -/
private def Chained (s : State) : List Exp → Prop
  | [] => True
  | a :: l => a.ok s ∧ (a.val s < s.room → Chained s l)

private theorem ok_of_reads {s : State} {e : Exp} (h : ∀ a ∈ e.reads, a.val s < s.room) : e.ok s := by
  induction e with
  | num | var => trivial
  | «at» a ih =>
    simp only [Exp.reads, List.forall_mem_append, List.forall_mem_singleton] at h
    exact ⟨ih h.1, h.2⟩
  | op o a b ha hb =>
    simp only [Exp.reads, List.forall_mem_append] at h
    exact ⟨ha h.1, hb h.2⟩

private theorem reads_chained {s : State} {e : Exp} {l : List Exp} (h : (∀ a ∈ e.reads, a.val s < s.room) → Chained s l) :
    Chained s (e.reads ++ l) := by
  induction e generalizing l with
  | num | var => exact h (by simp [Exp.reads])
  | «at» a ih =>
    rw [Exp.reads, List.append_assoc]
    refine ih fun first => ⟨ok_of_reads first, fun last => h ?_⟩
    simp only [Exp.reads, List.forall_mem_append, List.forall_mem_singleton]
    exact ⟨first, last⟩
  | op o a b ha hb =>
    rw [Exp.reads, List.append_assoc]
    refine ha fun first => hb fun second => h ?_
    simp only [Exp.reads, List.forall_mem_append]
    exact ⟨first, second⟩

private theorem inside_run {low bound f : Nat} {p : Stmt} {s : State} (size : s.var bound = s.room) (least : low ≤ s.room) :
    ∀ {as : List Exp}, Chained s as → run f (inside low bound as p) s = .refused ∨
      (∀ a ∈ as, a.val s < s.room) ∧ run f (inside low bound as p) s = run f p s
  | [], _ => .inr ⟨by simp, rfl⟩
  | a :: as, ⟨ok, rest⟩ => by
    have next (small : a.val s < s.room) := inside_run (f := f) (p := p) size least (rest small)
    rw [inside, List.foldr_cons]
    by_cases low' : a.low low = true
    · rw [if_pos low']
      have small : a.val s < s.room := by
        cases a <;> simp only [Exp.low, decide_eq_true_eq, Bool.false_eq_true] at low'
        exact Nat.lt_of_lt_of_le low' least
      exact (next small).imp id fun h => ⟨List.forall_mem_cons.2 ⟨small, h.1⟩, h.2⟩
    · rw [if_neg low', run, run, if_pos (show Exp.ok s (.op .ltu a (.var bound)) from ⟨ok, trivial⟩)]
      have value : Exp.val s (.op .ltu a (.var bound)) = if a.val s < s.room then 1 else 0 := by
        simp only [Exp.val, Op.eval, size]
      rw [value]
      by_cases small : a.val s < s.room
      · rw [if_pos small]
        exact (next small).imp id fun h => ⟨List.forall_mem_cons.2 ⟨small, h.1⟩, h.2⟩
      · rw [if_neg small]; exact .inl rfl

/-! ## The turns that are left -/

/-- The turns that are left: a number of two words. -/
def State.left (s : State) : Nat := s.var 20 * size + s.var 21

/-- One turn less is left. -/
def State.tick (s : State) : State :=
  { s with var := if s.var 21 = 0 then write (write s.var 20 (s.var 20 - 1)) 21 (size - 1) else write s.var 21 (s.var 21 - 1) }

/-- The number of turns has two words, and the size of the memory is known. -/
structure State.Sound (s : State) : Prop where
  high : s.var 20 < size
  low : s.var 21 < size
  room : s.var 22 = s.room

theorem tick_other {s : State} {x : Nat} (h : x ≠ 20) (l : x ≠ 21) : s.tick.var x = s.var x := by
  unfold State.tick; split <;> simp only [write, if_neg h, if_neg l]

theorem tick_left {s : State} (some : s.left ≠ 0) : s.tick.left = s.left - 1 := by
  unfold State.left State.tick at *
  by_cases z : s.var 21 = 0
  · have : 0 < s.var 20 := Nat.pos_of_ne_zero fun y => some (by rw [y, z]; rfl)
    simp only [z, write, ite_true, ite_false, Nat.reduceEqDiff]; unfold size at *; omega
  · simp only [z, write, ite_true, ite_false, Nat.reduceEqDiff]; unfold size at *; omega

theorem State.Sound.tick {s : State} (h : s.Sound) : s.tick.Sound := by
  have := h.high; have := h.low
  refine ⟨?_, ?_, (tick_other (by decide) (by decide)).trans h.room⟩ <;> unfold State.tick <;>
    by_cases z : s.var 21 = 0 <;> simp only [z, write, ite_true, ite_false, Nat.reduceEqDiff] <;> unfold size at * <;> omega

/-- **What `pay` does.** -/
theorem pay_run {f : Nat} {s : State} (h : s.Sound) : run f pay s = if s.left = 0 then .refused else .done s.tick := by
  have big := h.high; have small := h.low
  -- `x ← x − 1`
  have less (x : Nat) (t : State) : run f (.set x (.op .sub (.var x) (.num 1))) t = .done { t with var := write t.var x ((t.var x + (size - 1)) % size) } := by
    rw [run, if_pos (show Exp.ok t (.op .sub (.var x) (.num 1)) from ⟨trivial, trivial⟩)]; rfl
  have checked : run f (.check (.var 20)) s = if s.var 20 = 0 then .refused else .done s := by
    rw [run, if_pos (show Exp.ok s (.var 20) from trivial)]; rfl
  rw [pay, run, run, if_pos (show Exp.ok s (.var 21) from trivial)]
  by_cases z : s.var 21 = 0
  · rw [if_pos (show (Exp.var 21).val s = 0 from z), run, checked]
    by_cases y : s.var 20 = 0
    · rw [if_pos y, if_pos (show s.left = 0 by unfold State.left; rw [y, z]; rfl)]
    · rw [if_neg y, if_neg (show s.left ≠ 0 by unfold State.left size; omega)]
      simp only
      rw [less]
      simp only
      rw [less]
      have e : (s.var 20 + (size - 1)) % size = s.var 20 - 1 := by unfold size at *; omega
      have e' : (write s.var 20 (s.var 20 - 1) 21 + (size - 1)) % size = size - 1 := by
        rw [show write s.var 20 (s.var 20 - 1) 21 = 0 from z]; decide
      simp only [e, e', State.tick, if_pos z]
  · rw [if_neg (show ¬ (Exp.var 21).val s = 0 from z), run, if_neg (show s.left ≠ 0 by unfold State.left; omega)]
    simp only
    rw [less, show (s.var 21 + (size - 1)) % size = s.var 21 - 1 by unfold size at *; omega, State.tick, if_neg z]

/-! ## The program ends -/

/-- The run did not fail.  What it leaves has no more turns than `s`, and the same memory size. -/
private def Outcome.Within (s : State) : Outcome → Prop
  | .done t => t.left ≤ s.left ∧ t.Sound ∧ t.room = s.room
  | .refused => True
  | .failed => False

private theorem reads_run {low bound f : Nat} {p : Stmt} {s : State} {e : Exp} (size : s.var bound = s.room)
    (least : low ≤ s.room) : run f (inside low bound e.reads p) s = .refused ∨
      e.ok s ∧ run f (inside low bound e.reads p) s = run f p s :=
  (inside_run size least (e.reads.append_nil ▸ reads_chained fun _ => trivial)).imp id fun h => ⟨ok_of_reads h.1, h.2⟩

/-- **A program with checks always ends**, if it does not touch the size of the memory and the number of turns. -/
theorem safe_total {low : Nat} {p : Stmt} (h20 : p.spares 20 = true) (h21 : p.spares 21 = true) (h22 : p.spares 22 = true) :
    ∀ {f : Nat} {s : State}, s.left < f → s.Sound → low ≤ s.room → (run f (p.safe low) s).Within s := by
  induction p with
  | skip => intro f s _ hr _; rw [Stmt.safe, run]; exact ⟨Nat.le_refl _, hr, rfl⟩
  | set x e =>
    intro f s _ hr hl
    rw [Stmt.safe]
    rcases reads_run (f := f) (p := .set x e) hr.room hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run, if_pos ok]
      simp only [Stmt.spares, bne_iff_ne, ne_eq] at h20 h21 h22
      have e20 : write s.var x (e.val s) 20 = s.var 20 := if_neg (Ne.symm h20)
      have e21 : write s.var x (e.val s) 21 = s.var 21 := if_neg (Ne.symm h21)
      have e22 : write s.var x (e.val s) 22 = s.var 22 := if_neg (Ne.symm h22)
      exact ⟨Nat.le_of_eq (by simp only [State.left, e20, e21]), ⟨Nat.lt_of_le_of_lt (Nat.le_of_eq e20) hr.high, Nat.lt_of_le_of_lt (Nat.le_of_eq e21) hr.low, e22.trans hr.room⟩, rfl⟩
  | store a e =>
    intro f s _ hr hl
    rw [Stmt.safe]
    have chain : Chained s (a.reads ++ (e.reads ++ [a])) := reads_chained fun ha => reads_chained fun _ => ⟨ok_of_reads ha, fun _ => trivial⟩
    rcases inside_run (f := f) (p := .store a e) hr.room hl chain with h | ⟨all, h⟩ <;> rw [h]
    · trivial
    · simp only [List.forall_mem_append, List.forall_mem_singleton] at all
      rw [run, if_pos ⟨ok_of_reads all.1, ok_of_reads all.2.1, all.2.2⟩]
      exact ⟨Nat.le_refl _, ⟨hr.high, hr.low, hr.room⟩, rfl⟩
  | seq p q hp hq =>
    intro f s small hr hl
    simp only [Stmt.spares, Bool.and_eq_true] at h20 h21 h22
    have one := hp h20.1 h21.1 h22.1 small hr hl
    rw [Stmt.safe, run]
    cases h : run f (p.safe low) s with
    | failed => rw [h] at one; exact one
    | refused => trivial
    | done t =>
      rw [h] at one
      obtain ⟨less, fine, room⟩ := one
      have two := hq h20.2 h21.2 h22.2 (s := t) (f := f) (by omega) fine (by omega)
      show Outcome.Within s (run f (q.safe low) t)
      cases h : run f (q.safe low) t with
      | failed => rw [h] at two; exact two
      | refused => trivial
      | done u => rw [h] at two; exact ⟨Nat.le_trans two.1 less, two.2.1, two.2.2.trans room⟩
  | ite c p q hp hq =>
    intro f s small hr hl
    simp only [Stmt.spares, Bool.and_eq_true] at h20 h21 h22
    rw [Stmt.safe]
    rcases reads_run (f := f) (p := .ite c (p.safe low) (q.safe low)) hr.room hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run, if_pos ok]
      split
      · exact hq h20.2 h21.2 h22.2 small hr hl
      · exact hp h20.1 h21.1 h22.1 small hr hl
  | loop c p hp =>
    intro f s small hr hl
    simp only [Stmt.spares] at h20 h21 h22
    -- the loop alone, once its condition can be computed
    have turn : ∀ f (s : State), c.ok s → s.left < f → s.Sound → low ≤ s.room →
        (run f (.loop c (.seq pay (.seq (p.safe low) (inside low 22 c.reads .skip)))) s).Within s := by
      intro f
      induction f with
      | zero => intro s _ h; exact absurd h (Nat.not_lt_zero _)
      | succ f ih =>
        intro s ok small hr hl
        by_cases zero : c.val s = 0
        · rw [run.eq_def]; simp only [if_pos ok, if_pos zero]; exact ⟨Nat.le_refl _, hr, rfl⟩
        rw [run, if_pos ok, if_neg zero, run, pay_run hr]
        by_cases empty : s.left = 0
        · rw [if_pos empty]; trivial
        -- one turn less
        have left := tick_left empty
        rw [if_neg empty]
        simp only
        have body := hp h20 h21 h22 (f := f) (s := s.tick) (by omega) hr.tick hl
        rw [run]
        cases h : run f (p.safe low) s.tick with
        | failed => rw [h] at body; exact body
        | refused => trivial
        | done u =>
          rw [h] at body
          obtain ⟨le, fine, room⟩ := body
          have room' : u.room = s.room := room
          simp only
          rcases reads_run (low := low) (f := f) (p := .skip) (e := c) (s := u) fine.room (by omega) with h | ⟨ok', h⟩ <;> rw [h]
          · trivial
          · rw [run]
            simp only
            have rest := ih u ok' (by omega) fine (by omega)
            revert rest
            generalize run f _ u = o
            cases o with
            | failed => exact id
            | refused => exact id
            | done v => exact fun r => ⟨by have := r.1; omega, r.2.1, r.2.2.trans room'⟩
    rw [Stmt.safe, run]
    rcases reads_run (f := f) (p := .skip) (e := c) hr.room hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run]; exact turn f s ok small hr hl
  | check c =>
    intro f s _ hr hl
    rw [Stmt.safe]
    rcases reads_run (f := f) (p := .check c) hr.room hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run, if_pos ok]
      split
      · trivial
      · exact ⟨Nat.le_refl _, hr, rfl⟩

/-! ## Whole programs -/

/-- The program `p` with checks.  The words at the addresses `turns` and `turns + 1` say how many turns all loops may take together, the low
one first, and the word at `total` how large the memory is.  The variables 20, 21 and 22 hold these numbers. -/
def Stmt.sandbox (p : Stmt) (low turns total : Nat) : Stmt :=
  .seq (.set 21 (.at (.num turns))) (.seq (.set 20 (.at (.num (turns + 1)))) (.seq (.set 22 (.at (.num total))) (p.safe low)))

/-- The number in the words at `a` and `a + 1`. -/
def two (memory : List Nat) (a : Nat) : Nat := memory.getD (a + 1) 0 * size + memory.getD a 0

/-- **What a program answers** from a memory: the variable 15 at the end, or nothing if it refuses. -/
def Stmt.answer (p : Stmt) (turns : Nat) (memory : List Nat) : Option Nat :=
  match run (two memory turns + 1) p (begin memory) with
  | .done t => some (t.var 15)
  | _ => none

/-- The state after the first three assignments. -/
def ready (memory : List Nat) (turns total : Nat) : State :=
  ⟨write (write (write (fun _ => 0) 21 (memory.getD turns 0)) 20 (memory.getD (turns + 1) 0)) 22 (memory.getD total 0), fun a => memory.getD a 0,
    memory.length⟩

theorem sandbox_ready {p : Stmt} {low turns total f : Nat} {memory : List Nat} (one : turns + 1 < memory.length) (last : total < memory.length) :
    run f (p.sandbox low turns total) (begin memory) = run f (p.safe low) (ready memory turns total) := by
  rw [Stmt.sandbox, run, run, if_pos (show Exp.ok (begin memory) (.at (.num turns)) from ⟨trivial, Nat.lt_of_succ_lt one⟩)]
  simp only
  rw [run, run, if_pos ⟨trivial, one⟩]
  simp only
  rw [run, run, if_pos ⟨trivial, last⟩]
  rfl

/-- What is asked of a memory: the size is right, and the number of turns has two words. -/
structure Suited (low turns total : Nat) (memory : List Nat) : Prop where
  size : memory.getD total 0 = memory.length
  high : memory.getD (turns + 1) 0 < IR.size
  few : memory.getD turns 0 < IR.size
  enough : low ≤ memory.length
  one : turns + 1 < memory.length
  last : total < memory.length

theorem Suited.sound {low turns total : Nat} {memory : List Nat} (h : Suited low turns total memory) : (ready memory turns total).Sound :=
  ⟨h.high, h.few, h.size⟩

/-- The program leaves the variables of its checks alone. -/
def Stmt.free (p : Stmt) : Bool := p.spares 20 && p.spares 21 && p.spares 22

/-- A program with checks ends, from every memory. -/
theorem sandbox_ends {p : Stmt} {low turns total : Nat} (spares : p.free = true) {memory : List Nat} (h : Suited low turns total memory) :
    run (two memory turns + 1) (p.sandbox low turns total) (begin memory) ≠ .failed := by
  simp only [Stmt.free, Bool.and_eq_true] at spares
  have := safe_total (low := low) spares.1.1 spares.1.2 spares.2 (Nat.lt_succ_self (ready memory turns total).left) h.sound h.enough
  intro bad
  rw [sandbox_ready h.one h.last] at bad
  rw [show (ready memory turns total).left.succ = two memory turns + 1 from rfl, bad] at this
  exact this

/-- **The machine code of a program with checks**, from every memory: it stops, and the number in `x1` says whether there is an
answer.  The answer is in `x24`. -/
theorem sandbox_runs {p : Stmt} {low turns total : Nat} (spares : p.free = true)
    (fits : (p.sandbox low turns total).fits = true) {memory : List Nat} (h : Suited low turns total memory) (big : memory.length ≤ 1073741824) :
    ∃ k c, Machine.run (p.sandbox low turns total).words memory.length k (Machine.boot memory) = some c ∧
      (c.reg 1 = 1 ∧ (p.sandbox low turns total).answer turns memory = some (c.reg 24) ∨
        c.reg 1 = 0 ∧ (p.sandbox low turns total).answer turns memory = none) := by
  obtain ⟨ends, refuses⟩ := compile_correct fits (s := begin memory) big (c := Machine.boot memory) ⟨fun _ _ => rfl, rfl⟩ rfl
  have ended := sandbox_ends spares h
  unfold Stmt.answer
  cases h : run (two memory turns + 1) (p.sandbox low turns total) (begin memory) with
  | failed => exact absurd h ended
  | refused =>
    obtain ⟨k, c, run, zero⟩ := refuses ⟨_, h⟩
    exact ⟨k, c, run, .inr ⟨zero, rfl⟩⟩
  | done t =>
    obtain ⟨k, c, run, one, same⟩ := ends t ⟨_, h⟩
    exact ⟨k, c, run, .inl ⟨one, congrArg some (same.var 15 (by decide)).symm⟩⟩

end DecoderProof.IR
