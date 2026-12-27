import DecoderProof.Compile
/-!
# Programs that always end

`p.safe` is the program `p` with two kinds of checks.  Before each access to the memory it compares the address with the size of
the memory, and in each turn of a loop it takes one from a counter.  If an address is outside or the counter is zero, it refuses.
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

/-- The program with checks.  The variable `fuel` counts the turns of all loops that are left. -/
def Stmt.safe (low bound fuel : Nat) : Stmt → Stmt
  | .skip => .skip
  | .set x e => inside low bound e.reads (.set x e)
  | .store a e => inside low bound (a.reads ++ (e.reads ++ [a])) (.store a e)
  | .seq p q => .seq (p.safe low bound fuel) (q.safe low bound fuel)
  | .ite c p q => inside low bound c.reads (.ite c (p.safe low bound fuel) (q.safe low bound fuel))
  | .loop c p => .seq (inside low bound c.reads .skip) (.loop c (.seq (.check (.var fuel))
      (.seq (.set fuel (.op .sub (.var fuel) (.num 1))) (.seq (p.safe low bound fuel) (inside low bound c.reads .skip)))))
  | .check c => inside low bound c.reads (.check c)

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

/-! ## The program ends -/

/-- The run did not fail.  What it leaves has no more fuel than `s`, and the same memory size. -/
private def Outcome.Within (bound fuel : Nat) (s : State) : Outcome → Prop
  | .done t => t.var fuel ≤ s.var fuel ∧ t.var bound = t.room ∧ t.room = s.room
  | .refused => True
  | .failed => False

private theorem reads_run {low bound f : Nat} {p : Stmt} {s : State} {e : Exp} (size : s.var bound = s.room)
    (least : low ≤ s.room) : run f (inside low bound e.reads p) s = .refused ∨
      e.ok s ∧ run f (inside low bound e.reads p) s = run f p s :=
  (inside_run size least (e.reads.append_nil ▸ reads_chained fun _ => trivial)).imp id fun h => ⟨ok_of_reads h.1, h.2⟩

/-- **A program with checks always ends**, if it does not touch the size of the memory and the fuel. -/
theorem safe_total {low bound fuel : Nat} (ne : bound ≠ fuel) {p : Stmt} (hb : p.spares bound = true) (hf : p.spares fuel = true) :
    ∀ {f : Nat} {s : State}, s.var fuel < f → s.var fuel < size → s.var bound = s.room → low ≤ s.room →
      (run f (p.safe low bound fuel) s).Within bound fuel s := by
  induction p with
  | skip => intro f s _ _ hr _; rw [Stmt.safe, run]; exact ⟨Nat.le_refl _, hr, rfl⟩
  | set x e =>
    intro f s _ _ hr hl
    rw [Stmt.safe]
    rcases reads_run (f := f) (p := .set x e) hr hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run, if_pos ok]
      simp only [Stmt.spares, bne_iff_ne, ne_eq] at hb hf
      exact ⟨by simp only [write, if_neg (Ne.symm hf)]; exact Nat.le_refl _, by simp only [write, if_neg (Ne.symm hb)]; exact hr, rfl⟩
  | store a e =>
    intro f s _ _ hr hl
    rw [Stmt.safe]
    have chain : Chained s (a.reads ++ (e.reads ++ [a])) := reads_chained fun ha => reads_chained fun _ => ⟨ok_of_reads ha, fun _ => trivial⟩
    rcases inside_run (f := f) (p := .store a e) hr hl chain with h | ⟨all, h⟩ <;> rw [h]
    · trivial
    · simp only [List.forall_mem_append, List.forall_mem_singleton] at all
      rw [run, if_pos ⟨ok_of_reads all.1, ok_of_reads all.2.1, all.2.2⟩]
      exact ⟨Nat.le_refl _, hr, rfl⟩
  | seq p q hp hq =>
    intro f s small lt hr hl
    simp only [Stmt.spares, Bool.and_eq_true] at hb hf
    have one := hp hb.1 hf.1 small lt hr hl
    rw [Stmt.safe, run]
    cases h : run f (p.safe low bound fuel) s with
    | failed => rw [h] at one; exact one
    | refused => trivial
    | done t =>
      rw [h] at one
      obtain ⟨less, size, room⟩ := one
      have two := hq hb.2 hf.2 (s := t) (f := f) (by omega) (by omega) size (by omega)
      show Outcome.Within bound fuel s (run f (q.safe low bound fuel) t)
      cases h : run f (q.safe low bound fuel) t with
      | failed => rw [h] at two; exact two
      | refused => trivial
      | done u => rw [h] at two; exact ⟨Nat.le_trans two.1 less, two.2.1, two.2.2.trans room⟩
  | ite c p q hp hq =>
    intro f s small lt hr hl
    simp only [Stmt.spares, Bool.and_eq_true] at hb hf
    rw [Stmt.safe]
    rcases reads_run (f := f) (p := .ite c (p.safe low bound fuel) (q.safe low bound fuel)) hr hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run, if_pos ok]
      split
      · exact hq hb.2 hf.2 small lt hr hl
      · exact hp hb.1 hf.1 small lt hr hl
  | loop c p hp =>
    intro f s small lt hr hl
    simp only [Stmt.spares] at hb hf
    -- the loop alone, once its condition can be computed
    have turn : ∀ f (s : State), c.ok s → s.var fuel < f → s.var fuel < size → s.var bound = s.room → low ≤ s.room →
        (run f (.loop c (.seq (.check (.var fuel)) (.seq (.set fuel (.op .sub (.var fuel) (.num 1)))
          (.seq (p.safe low bound fuel) (inside low bound c.reads .skip))))) s).Within bound fuel s := by
      intro f
      induction f with
      | zero => intro s _ h; exact absurd h (Nat.not_lt_zero _)
      | succ f ih =>
        intro s ok small lt hr hl
        by_cases zero : c.val s = 0
        · rw [run.eq_def]; simp only [if_pos ok, if_pos zero]; exact ⟨Nat.le_refl _, hr, rfl⟩
        rw [run, if_pos ok, if_neg zero]
        have checked : run f (.check (.var fuel)) s = if s.var fuel = 0 then .refused else .done s := by
          rw [run, if_pos (show Exp.ok s (.var fuel) from trivial)]; rfl
        by_cases empty : s.var fuel = 0
        · rw [run, checked, if_pos empty]; trivial
        -- one unit less
        have less : (Exp.op .sub (.var fuel) (.num 1)).val s = s.var fuel - 1 := by
          simp only [Exp.val, Op.eval]; unfold size at *; omega
        let t : State := { s with var := write s.var fuel (s.var fuel - 1) }
        have paid : run f (.set fuel (.op .sub (.var fuel) (.num 1))) s = .done t := by
          rw [run, if_pos (show Exp.ok s (.op .sub (.var fuel) (.num 1)) from ⟨trivial, trivial⟩), less]
        have fuel_t : t.var fuel = s.var fuel - 1 := by simp only [t, write, if_true]
        have bound_t : t.var bound = t.room := by simp only [t, write, if_neg ne]; exact hr
        have body := hp hb hf (f := f) (s := t) (by omega) (by omega) bound_t hl
        have eq : run f (.seq (.check (.var fuel)) (.seq (.set fuel (.op .sub (.var fuel) (.num 1)))
            (.seq (p.safe low bound fuel) (inside low bound c.reads .skip)))) s =
            run f (.seq (p.safe low bound fuel) (inside low bound c.reads .skip)) t := by
          rw [run, checked, if_neg empty]; simp only; rw [run, paid]
        rw [eq, run]
        cases h : run f (p.safe low bound fuel) t with
        | failed => rw [h] at body; exact body
        | refused => trivial
        | done u =>
          rw [h] at body
          obtain ⟨le, size', room⟩ := body
          have room' : u.room = s.room := room
          simp only
          rcases reads_run (low := low) (f := f) (p := .skip) (e := c) (s := u) size' (by omega) with h | ⟨ok', h⟩ <;> rw [h]
          · trivial
          · rw [run]
            simp only
            have rest := ih u ok' (by omega) (by omega) size' (by omega)
            revert rest
            generalize run f _ u = o
            cases o with
            | failed => exact id
            | refused => exact id
            | done v => exact fun r => ⟨by have := r.1; omega, r.2.1, r.2.2.trans room'⟩
    rw [Stmt.safe, run]
    rcases reads_run (f := f) (p := .skip) (e := c) hr hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run]; exact turn f s ok small lt hr hl
  | check c =>
    intro f s _ _ hr hl
    rw [Stmt.safe]
    rcases reads_run (f := f) (p := .check c) hr hl with h | ⟨ok, h⟩ <;> rw [h]
    · trivial
    · rw [run, if_pos ok]
      split
      · trivial
      · exact ⟨Nat.le_refl _, hr, rfl⟩

/-! ## Whole programs -/

/-- The program `p` with checks.  The words at the addresses `turns` and `total` say how many turns all loops may take together,
and how large the memory is.  The variables 21 and 22 hold these numbers. -/
def Stmt.sandbox (p : Stmt) (low turns total : Nat) : Stmt :=
  .seq (.set 21 (.at (.num turns))) (.seq (.set 22 (.at (.num total))) (p.safe low 22 21))

/-- **What a program answers** from a memory: the variable 15 at the end, or nothing if it refuses. -/
def Stmt.answer (p : Stmt) (turns : Nat) (memory : List Nat) : Option Nat :=
  match run (memory.getD turns 0 + 1) p (begin memory) with
  | .done t => some (t.var 15)
  | _ => none

/-- A program with checks ends, from every memory. -/
theorem sandbox_ends {p : Stmt} {low turns total : Nat} (spares : (p.spares 21 && p.spares 22) = true) {memory : List Nat}
    (size : memory.getD total 0 = memory.length) (few : memory.getD turns 0 < IR.size) (enough : low ≤ memory.length)
    (one : turns < memory.length) (two : total < memory.length) :
    run (memory.getD turns 0 + 1) (p.sandbox low turns total) (begin memory) ≠ .failed := by
  rw [Bool.and_eq_true] at spares
  let s : State := ⟨write (write (fun _ => 0) 21 (memory.getD turns 0)) 22 (memory.getD total 0), fun a => memory.getD a 0,
    memory.length⟩
  have eq : ∀ f, run f (p.sandbox low turns total) (begin memory) = run f (p.safe low 22 21) s := by
    intro f
    rw [Stmt.sandbox, run, run, if_pos (show Exp.ok (begin memory) (.at (.num turns)) from ⟨trivial, one⟩)]
    simp only
    rw [run, run, if_pos ⟨trivial, two⟩]
    rfl
  have := safe_total (low := low) (bound := 22) (fuel := 21) (by decide) spares.2 spares.1 (s := s)
    (Nat.lt_succ_self (memory.getD turns 0)) few size enough
  intro bad
  rw [← eq, bad] at this
  exact this

/-- **The machine code of a program with checks**, from every memory: it stops, and the number in `x1` says whether there is an
answer.  The answer is in `x24`. -/
theorem sandbox_runs {p : Stmt} {low turns total : Nat} (spares : (p.spares 21 && p.spares 22) = true)
    (fits : (p.sandbox low turns total).fits = true) {memory : List Nat} (size : memory.getD total 0 = memory.length)
    (few : memory.getD turns 0 < IR.size) (big : memory.length ≤ 1073741824) (enough : low ≤ memory.length)
    (one : turns < memory.length) (two : total < memory.length) :
    ∃ k c, Machine.run (p.sandbox low turns total).words memory.length k (Machine.boot memory) = some c ∧
      (c.reg 1 = 1 ∧ (p.sandbox low turns total).answer turns memory = some (c.reg 24) ∨
        c.reg 1 = 0 ∧ (p.sandbox low turns total).answer turns memory = none) := by
  obtain ⟨ends, refuses⟩ := compile_correct fits (s := begin memory) big (c := Machine.boot memory) ⟨fun _ _ => rfl, rfl⟩ rfl
  have ended := sandbox_ends (low := low) spares size few enough one two
  unfold Stmt.answer
  cases h : run (memory.getD turns 0 + 1) (p.sandbox low turns total) (begin memory) with
  | failed => exact absurd h ended
  | refused =>
    obtain ⟨k, c, run, zero⟩ := refuses ⟨_, h⟩
    exact ⟨k, c, run, .inr ⟨zero, rfl⟩⟩
  | done t =>
    obtain ⟨k, c, run, one, same⟩ := ends t ⟨_, h⟩
    exact ⟨k, c, run, .inl ⟨one, congrArg some (same.var 15 (by decide)).symm⟩⟩

end DecoderProof.IR
