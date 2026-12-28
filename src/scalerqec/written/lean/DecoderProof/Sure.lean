import DecoderProof.Partial
/-!
# Programs with checks that have an answer

`wlp` is about the runs that end with an answer.  `wlpOf true` also says that there is one: every address is inside of the memory, no
check fails, and the loops take at most the turns that are left, `State.left`.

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
def tick (sure : Bool) (s : State) : State := if sure then s.tick else s

/-- Like `wlp`, and with `sure` the program with checks also ends with an answer. -/
def wlpOf (sure : Bool) : Stmt → (State → Prop) → State → Prop
  | .skip, Q, s => Q s
  | .set x e, Q, s => (sure = true → e.within s) ∧ Q { s with var := write s.var x (e.val s) }
  | .store a e, Q, s => (sure = true → a.within s ∧ e.within s ∧ a.val s < s.room) ∧
      (a.val s < s.room → Q { s with mem := write s.mem (a.val s) (e.val s) })
  | .seq p q, Q, s => wlpOf sure p (wlpOf sure q Q) s
  | .ite c p q, Q, s => (sure = true → c.within s) ∧ (c.val s ≠ 0 → wlpOf sure p Q s) ∧ (c.val s = 0 → wlpOf sure q Q s)
  | .loop c p, Q, s => ∃ I : State → Prop, I s ∧ ∀ t, t.Words → t.room = s.room → I t → (sure = true → c.within t) ∧
      (c.val t ≠ 0 → (sure = true → 0 < t.left) ∧ wlpOf sure p I (tick sure t)) ∧ (c.val t = 0 → Q t)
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

private theorem Kept.sound {r : Nat} {s : State} (k : Kept r s) : s.Sound := ⟨k.words.1 20, k.words.1 21, k.size⟩

private theorem Kept.tick {r : Nat} {s : State} (k : Kept r s) : Kept r s.tick := by
  have less (x : Nat) : s.var x - 1 < IR.size := Nat.lt_of_le_of_lt (Nat.sub_le _ _) (k.words.1 x)
  refine ⟨⟨?_, k.words.2⟩, k.sound.tick.room, k.room⟩
  unfold State.tick
  by_cases z : s.var 21 = 0
  · simp only [if_pos z]; exact write_lt (write_lt k.words.1 (less 20)) (by decide)
  · simp only [if_neg z]; exact write_lt k.words.1 (less 21)

/-- **If `wlpOf true` holds, the program with checks has an answer.** -/
theorem safe_sure {low : Nat} {p : Stmt} (small : p.small = true) (hb : p.spares 22 = true) :
    ∀ {f r : Nat} {s : State} {Q : State → Prop}, Kept r s → wlpOf true p Q s → (run f (p.safe low) s).Good fun t => Q t ∧ Kept r t := by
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
          have body : (run f (.seq pay (.seq (p.safe low) (inside low 22 c.reads .skip))) t).Good fun u => I u ∧ Kept r u := by
            refine good_seq (Q := (· = t.tick)) (by rw [pay_run k.sound, if_neg (Nat.ne_of_gt (more rfl))]; exact rfl) ?_
            rintro _ rfl
            exact good_seq (hp small.2 hb k.tick w) fun v h => good_inside h.2.size ((each v h.2 h.1).1 rfl) (by rw [run]; exact h)
          cases e : run f (.seq pay (.seq (p.safe low) (inside low 22 c.reads .skip))) t with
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
theorem sandbox_sure {p : Stmt} {low turns total : Nat} (small : p.small = true) (spares : p.free = true) {memory : List Nat}
    (words : ∀ w ∈ memory, w < size) (suited : Suited low turns total memory) {Q : State → Prop}
    (h : ∀ v : Nat → Nat, v 20 * size + v 21 = two memory turns → wlpOf true p Q ⟨v, fun a => memory.getD a 0, memory.length⟩) :
    ∃ t, Q t ∧ (p.sandbox low turns total).answer turns memory = some (t.var 15) := by
  have ends := sandbox_ends spares suited
  have good : (run (two memory turns + 1) (p.sandbox low turns total) (begin memory)).Good Q := by
    simp only [Stmt.free, Bool.and_eq_true] at spares
    rw [sandbox_ready suited.one suited.last]
    have := safe_sure (low := low) small spares.2 (f := two memory turns + 1) (r := memory.length) (Q := Q) (s := ready memory turns total)
      ⟨ready_words words turns total, suited.size, rfl⟩ (h _ rfl)
    revert this
    cases run (two memory turns + 1) (p.safe low) _ with
    | done t => exact fun h => h.1
    | refused => exact id
    | failed => exact id
  unfold Stmt.answer
  cases e : run (two memory turns + 1) (p.sandbox low turns total) (begin memory) with
  | failed => exact absurd e ends
  | refused => rw [e] at good; exact good.elim
  | done t => rw [e] at good; exact ⟨t, good, rfl⟩

end DecoderProof.IR
