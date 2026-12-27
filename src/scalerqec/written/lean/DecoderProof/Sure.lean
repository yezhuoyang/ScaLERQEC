import DecoderProof.Partial
/-!
# Programs with checks that have an answer

`wlp` is about the runs that end with an answer.  `wlpOf true` also says that there is one: every address is inside of the memory, no
check fails, and the loops take at most the turns that are left.  This number is in the variable 21, as `Stmt.safe` keeps it there.

`sandbox_sure`: then the program with checks has an answer, and its postcondition holds.
-/
namespace DecoderProof.IR

/-- Every address that the expression reads is inside of the memory. -/
def Exp.within (s : State) (e : Exp) : Prop := ∀ a ∈ e.reads, a.val s < s.room

theorem within_num {s : State} {n : Nat} : (Exp.num n).within s := fun _ h => nomatch h
theorem within_var {s : State} {x : Nat} : (Exp.var x).within s := fun _ h => nomatch h
theorem within_at {s : State} {a : Exp} : (Exp.at a).within s ↔ a.within s ∧ a.val s < s.room := by
  simp only [Exp.within, Exp.reads, List.forall_mem_append, List.forall_mem_singleton]
theorem within_op {s : State} {o : Op} {a b : Exp} : (Exp.op o a b).within s ↔ a.within s ∧ b.within s := by
  simp only [Exp.within, Exp.reads, List.forall_mem_append]

/-- With `sure`, a turn less is left. -/
def tick (sure : Bool) (s : State) : State := if sure then { s with var := write s.var 21 (s.var 21 - 1) } else s

/-- Like `wlp`, and with `sure` the program with checks also ends with an answer. -/
def wlpOf (sure : Bool) : Stmt → (State → Prop) → State → Prop
  | .skip, Q, s => Q s
  | .set x e, Q, s => (sure = true → e.within s) ∧ Q { s with var := write s.var x (e.val s) }
  | .store a e, Q, s => (sure = true → a.within s ∧ e.within s ∧ a.val s < s.room) ∧
      (a.val s < s.room → Q { s with mem := write s.mem (a.val s) (e.val s) })
  | .seq p q, Q, s => wlpOf sure p (wlpOf sure q Q) s
  | .ite c p q, Q, s => (sure = true → c.within s) ∧ (c.val s ≠ 0 → wlpOf sure p Q s) ∧ (c.val s = 0 → wlpOf sure q Q s)
  | .loop c p, Q, s => ∃ I : State → Prop, I s ∧ ∀ t, t.Words → t.room = s.room → I t → (sure = true → c.within t) ∧
      (c.val t ≠ 0 → (sure = true → 0 < t.var 21) ∧ wlpOf sure p I (tick sure t)) ∧ (c.val t = 0 → Q t)
  | .check c, Q, s => (sure = true → c.within s ∧ c.val s ≠ 0) ∧ (c.val s ≠ 0 → Q s)

theorem wlpOf_mono {sure : Bool} {p : Stmt} : ∀ {Q R : State → Prop} {s : State}, (∀ t, Q t → R t) → wlpOf sure p Q s → wlpOf sure p R s := by
  induction p with
  | skip => exact fun h w => h _ w
  | set => exact fun h w => ⟨w.1, h _ w.2⟩
  | store => exact fun h w => ⟨w.1, fun r => h _ (w.2 r)⟩
  | seq p q hp hq => exact fun h w => hp (fun _ => hq h) w
  | ite c p q hp hq => exact fun h w => ⟨w.1, fun n => hp h (w.2.1 n), fun z => hq h (w.2.2 z)⟩
  | loop c p => exact fun h ⟨I, first, turn⟩ => ⟨I, first, fun t w r i => ⟨(turn t w r i).1, (turn t w r i).2.1, fun z => h t ((turn t w r i).2.2 z)⟩⟩
  | check c => exact fun h w => ⟨w.1, fun n => h _ (w.2 n)⟩

/-- Without `sure` it is `wlp`. -/
theorem wlp_of {p : Stmt} : ∀ {Q : State → Prop} {s : State}, wlpOf false p Q s → wlp p Q s := by
  induction p with
  | skip => exact fun h => h
  | set | store => exact fun h => h.2
  | seq p q hp hq =>
    exact fun h => hp (wlpOf_mono (p := p) (fun _ => hq) h)
  | ite c p q hp hq => exact fun h => ⟨fun n => hp (h.2.1 n), fun z => hq (h.2.2 z)⟩
  | loop c p hp => exact fun ⟨I, first, turn⟩ => ⟨I, first, fun t w r i => ⟨fun n => hp ((turn t w r i).2.1 n).2, (turn t w r i).2.2⟩⟩
  | check c => exact fun h => h.2

/-! ## The program with checks -/

/-- The run does not refuse, and what it leaves has this property. -/
private def Outcome.Good (Q : State → Prop) : Outcome → Prop
  | .done t => Q t
  | .refused => False
  | .failed => True

private theorem good_seq {f : Nat} {p q : Stmt} {Q R : State → Prop} {s : State} (h : (run f p s).Good Q)
    (h' : ∀ t, Q t → (run f q t).Good R) : (run f (.seq p q) s).Good R := by
  rw [run]
  cases e : run f p s with
  | done t => rw [e] at h; exact h' t h
  | refused => rw [e] at h; exact h
  | failed => trivial

private theorem good_inside {low bound f : Nat} {p : Stmt} {Q : State → Prop} {s : State} (size : s.var bound = s.room) :
    ∀ {as : List Exp}, (∀ a ∈ as, a.val s < s.room) → (run f p s).Good Q → (run f (inside low bound as p) s).Good Q
  | [], _, h => h
  | a :: as, small, h => by
    rw [inside, List.foldr_cons]
    have rest := good_inside (low := low) size (fun b i => small b (.tail _ i)) h
    split
    · exact rest
    · refine good_seq (Q := (· = s)) ?_ fun t e => e ▸ rest
      rw [run]
      split
      · rw [if_neg]
        · exact rfl
        · show ¬ (if a.val s < s.var bound then 1 else 0) = 0
          rw [size, if_pos (small a (.head _))]; decide
      · trivial

/-- What stays true in a run: all numbers are words, and the size of the memory is known. -/
private structure Kept (r : Nat) (s : State) : Prop where
  words : s.Words
  size : s.var 22 = s.room
  room : s.room = r

/-- **If `wlpOf true` holds, the program with checks has an answer.** -/
theorem safe_sure {low : Nat} {p : Stmt} (small : p.small = true) (hb : p.spares 22 = true) :
    ∀ {f r : Nat} {s : State} {Q : State → Prop}, Kept r s → wlpOf true p Q s → (run f (p.safe low 22 21) s).Good fun t => Q t ∧ Kept r t := by
  induction p with
  | skip => intro f r s Q k h; rw [Stmt.safe, run]; exact ⟨h, k⟩
  | set x e =>
    intro f r s Q k h
    simp only [Stmt.small, Bool.and_eq_true] at small
    simp only [Stmt.spares, bne_iff_ne, ne_eq] at hb
    refine good_inside k.size (h.1 rfl) ?_
    rw [run]; split
    · exact ⟨h.2, ⟨write_lt k.words.1 (val_lt k.words small.2), k.words.2⟩, (if_neg fun e => hb e.symm).trans k.size, k.room⟩
    · trivial
  | store a e =>
    intro f r s Q k h
    simp only [Stmt.small, Bool.and_eq_true] at small
    refine good_inside k.size (List.forall_mem_append.2 ⟨(h.1 rfl).1, List.forall_mem_append.2 ⟨(h.1 rfl).2.1, List.forall_mem_singleton.2 (h.1 rfl).2.2⟩⟩) ?_
    rw [run]; split
    · rename_i ok
      exact ⟨h.2 ok.2.2, ⟨k.words.1, write_lt k.words.2 (val_lt k.words small.2)⟩, k.size, k.room⟩
    · trivial
  | seq p q hp hq =>
    intro f r s Q k h
    simp only [Stmt.small, Stmt.spares, Bool.and_eq_true] at small hb
    exact good_seq (hp small.1 hb.1 k h) fun t h => hq small.2 hb.2 h.2 h.1
  | ite c p q hp hq =>
    intro f r s Q k h
    simp only [Stmt.small, Stmt.spares, Bool.and_eq_true] at small hb
    refine good_inside k.size (h.1 rfl) ?_
    rw [run]; split
    · split
      · exact hq small.2 hb.2 k (h.2.2 ‹_›)
      · exact hp small.1.2 hb.1 k (h.2.1 ‹_›)
    · trivial
  | loop c p hp =>
    intro f r s Q k ⟨I, first, turn⟩
    simp only [Stmt.small, Stmt.spares, Bool.and_eq_true] at small hb
    have each t (k' : Kept r t) := turn t k'.words (k'.room.trans k.room.symm)
    clear turn
    refine good_seq (Q := (· = s)) (good_inside k.size ((each s k first).1 rfl) (by rw [run]; exact rfl)) fun t e => ?_
    subst e
    -- the turns of the loop
    induction f generalizing t with
    | zero =>
      rw [run.eq_def]; simp only
      split
      · split
        · exact ⟨(each _ k first).2.2 ‹_›, k⟩
        · trivial
      · trivial
    | succ f ih =>
      rw [run.eq_def]; simp only
      split
      · split
        · exact ⟨(each _ k first).2.2 ‹_›, k⟩
        · rename_i nz
          obtain ⟨more, w⟩ := (each t k first).2.1 nz
          have k' : Kept r (tick true t) :=
            ⟨⟨write_lt k.words.1 (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (k.words.1 21)), k.words.2⟩, k.size, k.room⟩
          have body : (run f (.seq (.check (.var 21)) (.seq (.set 21 (.op .sub (.var 21) (.num 1)))
              (.seq (p.safe low 22 21) (inside low 22 c.reads .skip)))) t).Good fun u => I u ∧ Kept r u := by
            refine good_seq (Q := (· = t)) ?_ fun u e => ?_
            · rw [run]; split
              · rw [if_neg (show ¬ (Exp.var 21).val t = 0 from Nat.ne_of_gt (more rfl))]; exact rfl
              · trivial
            · subst e
              refine good_seq (Q := (· = tick true u)) ?_ ?_
              · rw [run]; split
                · show ({ u with var := write u.var 21 ((u.var 21 + (size - 1)) % size) } : State) = tick true u
                  have := k.words.1 21
                  have := more rfl
                  rw [show (u.var 21 + (size - 1)) % size = u.var 21 - 1 by unfold size at *; omega]; rfl
                · trivial
              · rintro _ rfl
                exact good_seq (hp small.2 hb k' w) fun v h => good_inside h.2.size ((each v h.2 h.1).1 rfl) (by rw [run]; exact h)
          cases e : run f (.seq (.check (.var 21)) (.seq (.set 21 (.op .sub (.var 21) (.num 1)))
              (.seq (p.safe low 22 21) (inside low 22 c.reads .skip)))) t with
          | done u => rw [e] at body; exact ih u body.2 body.1
          | refused => rw [e] at body; exact body
          | failed => trivial
      · trivial
  | check c =>
    intro f r s Q k h
    refine good_inside k.size (h.1 rfl).1 ?_
    rw [run]; split
    · rw [if_neg (h.1 rfl).2]; exact ⟨h.2 (h.1 rfl).2, k⟩
    · trivial

/-- **The answer of a program with checks**, if `wlpOf true` holds when it starts. -/
theorem sandbox_sure {p : Stmt} {low turns total : Nat} (small : p.small = true) (spares : (p.spares 21 && p.spares 22) = true) {memory : List Nat}
    (words : ∀ w ∈ memory, w < size) (length : memory.getD total 0 = memory.length) (enough : low ≤ memory.length)
    (one : turns < memory.length) (two : total < memory.length) {Q : State → Prop}
    (h : ∀ v : Nat → Nat, v 21 = memory.getD turns 0 → wlpOf true p Q ⟨v, fun a => memory.getD a 0, memory.length⟩) :
    ∃ t, Q t ∧ (p.sandbox low turns total).answer turns memory = some (t.var 15) := by
  have word (a : Nat) : memory.getD a 0 < size := by
    rw [List.getD_eq_getElem?_getD]
    cases eq : memory[a]? with
    | none => decide
    | some w => exact words w (List.mem_of_getElem? eq)
  have ends := sandbox_ends spares length (word turns) enough one two
  have good : (run (memory.getD turns 0 + 1) (p.sandbox low turns total) (begin memory)).Good Q := by
    rw [Stmt.sandbox]
    refine good_seq (Q := (· = ⟨write (fun _ => 0) 21 (memory.getD turns 0), fun a => memory.getD a 0, memory.length⟩)) ?_ ?_
    · rw [run, if_pos (show Exp.ok (begin memory) (.at (.num turns)) from ⟨trivial, one⟩)]; exact rfl
    · rintro _ rfl
      refine good_seq (Q := (· = ⟨write (write (fun _ => 0) 21 (memory.getD turns 0)) 22 (memory.getD total 0), fun a => memory.getD a 0,
        memory.length⟩)) ?_ ?_
      · rw [run, if_pos ⟨trivial, two⟩]; exact rfl
      · rintro _ rfl
        have := safe_sure (low := low) small (Bool.and_eq_true_iff.1 spares).2 (f := memory.getD turns 0 + 1) (r := memory.length) (Q := Q)
          (s := ⟨write (write (fun _ => 0) 21 (memory.getD turns 0)) 22 (memory.getD total 0), fun a => memory.getD a 0, memory.length⟩)
          ⟨⟨write_lt (write_lt (fun _ => by decide) (word _)) (word _), word⟩, length, rfl⟩ (h _ rfl)
        revert this
        cases run (memory.getD turns 0 + 1) (p.safe low 22 21) _ with
        | done t => exact fun h => h.1
        | refused => exact id
        | failed => exact id
  unfold Stmt.answer
  cases e : run (memory.getD turns 0 + 1) (p.sandbox low turns total) (begin memory) with
  | failed => exact absurd e ends
  | refused => rw [e] at good; exact good.elim
  | done t => rw [e] at good; exact ⟨t, good, rfl⟩

end DecoderProof.IR
