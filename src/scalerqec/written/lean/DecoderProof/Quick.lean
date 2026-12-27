import DecoderProof.Partial
/-!
# Running programs in Lean's kernel

The kernel can find out what a program answers: it computes with large numbers fast, and it does little else fast.  So here the
variables are one number and the memory is another one, and a program is a function that goes from such numbers to the answer.

`p.quick` is this function for the program `p`.  It takes the number of turns, what comes afterwards, and the two numbers.
`Stmt.quick_answer` says that it computes the answer of the program.  The kernel executes some ten thousand instructions in a second.

The lowest 64 bits of both numbers mean nothing.  Each write changes them, because the kernel remembers terms by the last bits of their
numbers, and with equal ones it would take a long time to find anything.
-/
namespace DecoderProof.IR

/-! ## Words in one number -/

/-- The word at the place `a`. -/
def word (m a : Nat) : Nat := Nat.mod (Nat.shiftRight m (Nat.add 64 (Nat.mul 32 a))) 4294967296

/-- Another word at the place `a`. -/
def put (m a v : Nat) : Nat :=
  Nat.xor m (Nat.xor (Nat.shiftLeft (Nat.xor (word m a) v) (Nat.add 64 (Nat.mul 32 a))) (Nat.add (Nat.mul 4294967296 a) v))

private theorem word_bit (m a i : Nat) : (word m a).testBit i = (decide (i < 32) && m.testBit (64 + 32 * a + i)) := by
  show ((m >>> (64 + 32 * a)) % 2 ^ 32).testBit i = _
  rw [Nat.testBit_mod_two_pow, Nat.testBit_shiftRight]

theorem word_lt (m a : Nat) : word m a < size := Nat.mod_lt _ (by decide)

private theorem lt_bit {n k i : Nat} (h : n < 2 ^ k) (hi : k ≤ i) : n.testBit i = false :=
  Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) hi))

theorem word_put {m a v : Nat} (ha : a < size) (hv : v < size) (b : Nat) : word (put m a v) b = if b = a then v else word m b := by
  have hv' : v < 2 ^ 32 := hv
  have noise : 4294967296 * a + v < 2 ^ 64 := by unfold size at ha hv; omega
  have value : word m a ^^^ v < 2 ^ 32 := Nat.xor_lt_two_pow (word_lt m a) hv
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [word_bit]
  show (decide (i < 32) && (m ^^^ (((word m a ^^^ v) <<< (64 + 32 * a)) ^^^ (4294967296 * a + v))).testBit (64 + 32 * b + i)) = _
  rw [Nat.testBit_xor, Nat.testBit_xor, Nat.testBit_shiftLeft, lt_bit noise (by omega), Bool.xor_false]
  by_cases hi : i < 32
  · rw [decide_eq_true hi, Bool.true_and]
    split
    · rename_i eq
      subst eq
      rw [show 64 + 32 * b + i - (64 + 32 * b) = i by omega, decide_eq_true (by omega : 64 + 32 * b + i ≥ 64 + 32 * b), Bool.true_and,
        Nat.testBit_xor, word_bit, decide_eq_true hi, Bool.true_and, ← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]
    · rename_i ne
      rw [word_bit, decide_eq_true hi, Bool.true_and]
      by_cases below : b < a
      · rw [decide_eq_false (by omega : ¬ 64 + 32 * b + i ≥ 64 + 32 * a), Bool.false_and, Bool.xor_false]
      · rw [lt_bit value (by omega), Bool.and_false, Bool.xor_false]
  · rw [decide_eq_false hi, Bool.false_and]
    split
    · exact (lt_bit hv' (by omega)).symm
    · exact (lt_bit (show word m b < 2 ^ 32 from word_lt m b) (by omega)).symm

/-! ## Expressions -/

/-- 1 if `a` is less than `b`, else 0. -/
def less (a b : Nat) : Nat := Nat.sub 1 (Nat.sub (Nat.succ a) b)

/-- `Op.eval`, without anything that the kernel has to unfold for long. -/
def quickOp : Op → Nat → Nat → Nat
  | .add, a, b => Nat.mod (Nat.add a b) 4294967296
  | .sub, a, b => Nat.mod (Nat.add a (Nat.sub 4294967296 b)) 4294967296
  | .mul, a, b => Nat.mod (Nat.mul a b) 4294967296
  | .and, a, b => Nat.land a b
  | .or, a, b => Nat.lor a b
  | .xor, a, b => Nat.xor a b
  | .sll, a, b => Nat.mod (Nat.shiftLeft a (Nat.mod b 32)) 4294967296
  | .srl, a, b => Nat.shiftRight a (Nat.mod b 32)
  | .sra, a, b => @Nat.rec (fun _ => Nat) (Nat.shiftRight a (Nat.mod b 32))
      (fun _ _ => Nat.sub 4294967295 (Nat.shiftRight (Nat.sub 4294967295 a) (Nat.mod b 32))) (Nat.shiftRight a 31)
  | .ltu, a, b => less a b
  | .lt, a, b => less (Nat.mod (Nat.add a 2147483648) 4294967296) (Nat.mod (Nat.add b 2147483648) 4294967296)

private theorem less_eq (a b : Nat) : less a b = if a < b then 1 else 0 := by
  show 1 - (a + 1 - b) = _
  split <;> omega

private theorem cases_eq {α : Type} (z s : α) (n : Nat) : @Nat.rec (fun _ => α) z (fun _ _ => s) n = if n = 0 then z else s := by
  cases n <;> rfl

private theorem quickOp_eq (o : Op) (a b : Nat) : quickOp o a b = o.eval a b := by
  cases o
  case ltu => exact less_eq a b
  case lt => exact less_eq _ _
  case sra =>
    show @Nat.rec (fun _ => Nat) _ _ (a >>> 31) = _
    rw [cases_eq]
    simp only [Op.eval, Nat.shiftRight_eq_div_pow a 31]
    by_cases h : a < 2147483648
    · rw [if_pos h, if_pos (by omega)]; rfl
    · rw [if_neg h, if_neg (by omega)]; rfl
  all_goals rfl

/-- The value of an expression, from the variables and the memory. -/
def Exp.quick : Exp → Nat → Nat → Nat
  | .num n, _, _ => n
  | .var x, v, _ => word v x
  | .at a, v, m => word m (a.quick v m)
  | .op o a b, v, m => quickOp o (a.quick v m) (b.quick v m)

/-- The two numbers have the variables and the memory. -/
structure Holds (v m : Nat) (s : State) : Prop where
  var : ∀ x, word v x = s.var x
  mem : ∀ a, word m a = s.mem a

private theorem Holds.words {v m : Nat} {s : State} (h : Holds v m s) : s.Words :=
  ⟨fun x => h.var x ▸ word_lt v x, fun a => h.mem a ▸ word_lt m a⟩

private theorem Exp.quick_eq {v m : Nat} {s : State} (h : Holds v m s) (e : Exp) : e.quick v m = e.val s := by
  induction e with
  | num => rfl
  | var x => exact h.var x
  | «at» a ih => rw [Exp.quick, ih, h.mem, Exp.val]
  | op o a b ha hb => rw [Exp.quick, quickOp_eq, ha, hb, Exp.val]

/-! ## Statements -/

/-- From the turns of the loops, what comes afterwards, the variables and the memory to the answer.  A refusal is the number `2^32`. -/
abbrev Quick := Nat → (Nat → Nat → Nat) → Nat → Nat → Nat

namespace Quick

noncomputable def skip : Quick := fun _ k v m => k v m

/-- The recursor makes the kernel compute the new number at once.  The same below. -/
noncomputable def set (x : Nat) (e : Nat → Nat → Nat) : Quick := fun _ k v m =>
  @Nat.rec (fun _ => Nat) (k 0 m) (fun n _ => k (Nat.succ n) m) (put v x (e v m))

noncomputable def store (a e : Nat → Nat → Nat) : Quick := fun _ k v m =>
  @Nat.rec (fun _ => Nat) (k v 0) (fun n _ => k v (Nat.succ n)) (put m (a v m) (e v m))

noncomputable def seq (p q : Quick) : Quick := fun f k v m => p f (q f k) v m

noncomputable def ite (c : Nat → Nat → Nat) (p q : Quick) : Quick := fun f k v m =>
  @Nat.rec (fun _ => Nat) (q f k v m) (fun _ _ => p f k v m) (c v m)

noncomputable def loop (c : Nat → Nat → Nat) (p : Quick) : Quick := fun f k v m =>
  @Nat.rec (fun _ => Nat → Nat → Nat) (fun v m => @Nat.rec (fun _ => Nat) (k v m) (fun _ _ => 4294967296) (c v m))
    (fun f again v m => @Nat.rec (fun _ => Nat) (k v m) (fun _ _ => p f again v m) (c v m)) f v m

noncomputable def check (c : Nat → Nat → Nat) : Quick := fun _ k v m =>
  @Nat.rec (fun _ => Nat) 4294967296 (fun _ _ => k v m) (c v m)

end Quick

noncomputable def Stmt.quick : Stmt → Quick
  | .skip => .skip
  | .set x e => .set x fun v m => e.quick v m
  | .store a e => .store (fun v m => a.quick v m) fun v m => e.quick v m
  | .seq p q => .seq p.quick q.quick
  | .ite c p q => .ite (fun v m => c.quick v m) p.quick q.quick
  | .loop c p => .loop (fun v m => c.quick v m) p.quick
  | .check c => .check fun v m => c.quick v m

/-- The function does what the outcome of a run says. -/
private def Follows (q : (Nat → Nat → Nat) → Nat) : Outcome → Prop
  | .done t => ∃ v m, Holds v m t ∧ ∀ k, q k = k v m
  | .refused => ∀ k, q k = 4294967296
  | .failed => True

private theorem force_eq (k : Nat → Nat) (n : Nat) : @Nat.rec (fun _ => Nat) (k 0) (fun n _ => k (Nat.succ n)) n = k n := by
  cases n <;> rfl

private theorem quick_follows {p : Stmt} (small : p.small = true) : ∀ {f : Nat} {v m : Nat} {s : State}, Holds v m s →
    Follows (fun k => p.quick f k v m) (run f p s) := by
  induction p with
  | skip => intro f v m s h; rw [run]; exact ⟨v, m, h, fun _ => rfl⟩
  | set x e =>
    intro f v m s h
    simp only [Stmt.small, Bool.and_eq_true, decide_eq_true_eq] at small
    rw [run]
    split
    · refine ⟨put v x (e.quick v m), m, ⟨fun y => ?_, h.mem⟩, fun k => force_eq (fun n => k n m) _⟩
      rw [word_put (by unfold size; omega) (by rw [Exp.quick_eq h]; exact val_lt h.words small.2), Exp.quick_eq h]
      simp only [write, h.var]
    · trivial
  | store a e =>
    intro f v m s h
    simp only [Stmt.small, Bool.and_eq_true] at small
    rw [run]
    split
    · refine ⟨v, put m (a.quick v m) (e.quick v m), ⟨h.var, fun b => ?_⟩, fun k => force_eq (fun n => k v n) _⟩
      rw [Exp.quick_eq h, Exp.quick_eq h, word_put (val_lt h.words small.1) (val_lt h.words small.2)]
      simp only [write, h.mem]
    · trivial
  | seq p q hp hq =>
    intro f v m s h
    simp only [Stmt.small, Bool.and_eq_true] at small
    have one := hp small.1 (f := f) h
    rw [run]
    cases e : run f p s with
    | failed => trivial
    | refused => rw [e] at one; exact fun k => one (q.quick f k)
    | done t =>
      rw [e] at one
      obtain ⟨v', m', h', same⟩ := one
      have two := hq small.2 (f := f) h'
      simp only
      revert two
      generalize run f q t = o
      have eq (k : Nat → Nat → Nat) : (Stmt.seq p q).quick f k v m = q.quick f k v' m' := same (q.quick f k)
      cases o with
      | failed => exact id
      | refused => exact fun two k => (eq k).trans (two k)
      | done u => exact fun ⟨v'', m'', h'', two⟩ => ⟨v'', m'', h'', fun k => (eq k).trans (two k)⟩
  | ite c p q hp hq =>
    intro f v m s h
    simp only [Stmt.small, Bool.and_eq_true] at small
    have eq (k : Nat → Nat → Nat) : (Stmt.ite c p q).quick f k v m = if c.val s = 0 then q.quick f k v m else p.quick f k v m := by
      rw [← Exp.quick_eq h]; exact cases_eq _ _ _
    simp only [eq]
    rw [run]
    by_cases ok : c.ok s
    · rw [if_pos ok]
      by_cases z : c.val s = 0
      · simp only [if_pos z]; exact hq small.2 h
      · simp only [if_neg z]; exact hp small.1.2 h
    · rw [if_neg ok]; trivial
  | loop c p hp =>
    intro f
    simp only [Stmt.small, Bool.and_eq_true] at small
    induction f with
    | zero =>
      intro v m s h
      have eq (k : Nat → Nat → Nat) : (Stmt.loop c p).quick 0 k v m = if c.val s = 0 then k v m else 4294967296 := by
        rw [← Exp.quick_eq h]; exact cases_eq _ _ _
      simp only [eq]
      rw [run]
      by_cases ok : c.ok s
      · rw [if_pos ok]
        by_cases z : c.val s = 0
        · rw [if_pos z]; exact ⟨v, m, h, fun k => if_pos z⟩
        · rw [if_neg z]; trivial
      · rw [if_neg ok]; trivial
    | succ f ih =>
      intro v m s h
      have eq (k : Nat → Nat → Nat) : (Stmt.loop c p).quick (f + 1) k v m =
          if c.val s = 0 then k v m else p.quick f ((Stmt.loop c p).quick f k) v m := by
        rw [← Exp.quick_eq h]; exact cases_eq _ _ _
      simp only [eq]
      rw [run]
      by_cases ok : c.ok s
      · rw [if_pos ok]
        by_cases z : c.val s = 0
        · rw [if_pos z]; exact ⟨v, m, h, fun k => if_pos z⟩
        · simp only [if_neg z]
          have one := hp small.2 (f := f) h
          cases e : run f p s with
          | failed => trivial
          | refused => rw [e] at one; exact fun k => one _
          | done t =>
            rw [e] at one
            obtain ⟨v', m', h', same⟩ := one
            have two := ih h'
            simp only
            revert two
            generalize run f (.loop c p) t = o
            cases o with
            | failed => exact id
            | refused => exact fun two k => (same _).trans (two k)
            | done u => exact fun ⟨v'', m'', h'', two⟩ => ⟨v'', m'', h'', fun k => (same _).trans (two k)⟩
      · rw [if_neg ok]; trivial
  | check c =>
    intro f v m s h
    have eq (k : Nat → Nat → Nat) : (Stmt.check c).quick f k v m = if c.val s = 0 then 4294967296 else k v m := by
      rw [← Exp.quick_eq h]; exact cases_eq _ _ _
    rw [run]
    split
    · split
      · rename_i z; exact fun k => (eq k).trans (if_pos z)
      · rename_i z; exact ⟨v, m, h, fun k => (eq k).trans (if_neg z)⟩
    · trivial

/-- The same for a program with `wp`: the function gives what the program answers, with something true about the end, or the number of
a refusal.  It also gives this number if there are not enough turns. -/
theorem quick_wp {p : Stmt} (small : p.small = true) : ∀ {Q : State → Prop} {f v m : Nat} {s : State}, Holds v m s → wp p Q s →
    (∃ t v' m', Q t ∧ Holds v' m' t ∧ ∀ k, p.quick f k v m = k v' m') ∨ ∀ k, p.quick f k v m = 4294967296 := by
  induction p with
  | skip => exact fun h w => .inl ⟨_, _, _, w, h, fun _ => rfl⟩
  | set x e =>
    intro Q f v m s h w
    simp only [Stmt.small, Bool.and_eq_true, decide_eq_true_eq] at small
    refine .inl ⟨_, put v x (e.quick v m), m, w.2, ⟨fun y => ?_, h.mem⟩, fun k => force_eq (fun n => k n m) _⟩
    rw [word_put (by unfold size; omega) (by rw [Exp.quick_eq h]; exact val_lt h.words small.2), Exp.quick_eq h]
    simp only [write, h.var]
  | store a e =>
    intro Q f v m s h w
    simp only [Stmt.small, Bool.and_eq_true] at small
    refine .inl ⟨_, v, put m (a.quick v m) (e.quick v m), w.2.2.2, ⟨h.var, fun b => ?_⟩, fun k => force_eq (fun n => k v n) _⟩
    rw [Exp.quick_eq h, Exp.quick_eq h, word_put (val_lt h.words small.1) (val_lt h.words small.2)]
    simp only [write, h.mem]
  | seq p q hp hq =>
    intro Q f v m s h w
    simp only [Stmt.small, Bool.and_eq_true] at small
    rcases hp small.1 (f := f) h w with ⟨t, v', m', w', h', same⟩ | none
    · have eq (k : Nat → Nat → Nat) : (Stmt.seq p q).quick f k v m = q.quick f k v' m' := same (q.quick f k)
      simp only [eq]
      exact hq small.2 h' w'
    · exact .inr fun k => none (q.quick f k)
  | ite c p q hp hq =>
    intro Q f v m s h w
    simp only [Stmt.small, Bool.and_eq_true] at small
    have eq (k : Nat → Nat → Nat) : (Stmt.ite c p q).quick f k v m = if c.val s = 0 then q.quick f k v m else p.quick f k v m := by
      rw [← Exp.quick_eq h]; exact cases_eq _ _ _
    simp only [eq]
    by_cases z : c.val s = 0
    · simp only [if_pos z]; exact hq small.2 h (w.2.2 z)
    · simp only [if_neg z]; exact hp small.1.2 h (w.2.1 z)
  | loop c p hp =>
    intro Q f
    simp only [Stmt.small, Bool.and_eq_true] at small
    induction f with
    | zero =>
      intro v m s h ⟨n, w⟩
      have eq (k : Nat → Nat → Nat) : (Stmt.loop c p).quick 0 k v m = if c.val s = 0 then k v m else 4294967296 := by
        rw [← Exp.quick_eq h]; exact cases_eq _ _ _
      simp only [eq]
      by_cases z : c.val s = 0
      · cases n with
        | zero => exact .inl ⟨_, _, _, w.2.2, h, fun _ => if_pos z⟩
        | succ n => exact absurd z w.2.1
      · exact .inr fun _ => if_neg z
    | succ f ih =>
      intro v m s h ⟨n, w⟩
      have eq (k : Nat → Nat → Nat) : (Stmt.loop c p).quick (f + 1) k v m =
          if c.val s = 0 then k v m else p.quick f ((Stmt.loop c p).quick f k) v m := by
        rw [← Exp.quick_eq h]; exact cases_eq _ _ _
      simp only [eq]
      cases n with
      | zero => exact .inl ⟨_, _, _, w.2.2, h, fun _ => if_pos w.2.1⟩
      | succ n =>
        simp only [if_neg w.2.1]
        rcases hp small.2 (f := f) h w.2.2 with ⟨t, v', m', w', h', same⟩ | none
        · simp only [same]; exact ih h' ⟨n, w'⟩
        · exact .inr fun k => none _
  | check c =>
    intro Q f v m s h w
    have eq (k : Nat → Nat → Nat) : (Stmt.check c).quick f k v m = if c.val s = 0 then 4294967296 else k v m := by
      rw [← Exp.quick_eq h]; exact cases_eq _ _ _
    simp only [eq]
    by_cases z : c.val s = 0
    · exact .inr fun _ => if_pos z
    · exact .inl ⟨_, _, _, w.2 z, h, fun _ => if_neg z⟩

/-! ## Whole programs -/

/-- Words as one number, without the 64 bits at the end. -/
def pack : List Nat → Nat
  | [] => 0
  | w :: l => Nat.add w (Nat.mul 4294967296 (pack l))

private theorem pack_word : ∀ {l : List Nat}, l.all (· < size) = true → ∀ a, pack l >>> (32 * a) % size = l.getD a 0
  | [], _, a => by simp [pack]
  | w :: l, h, 0 => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    show (w + 4294967296 * pack l) % size = w
    unfold size at *; omega
  | w :: l, h, a + 1 => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [List.getD_cons_succ, ← pack_word h.2 a]
    show (w + 4294967296 * pack l) >>> (32 * (a + 1)) % size = _
    rw [show 32 * (a + 1) = 32 + 32 * a by omega, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow _ 32,
      show (w + 4294967296 * pack l) / 2 ^ 32 = pack l by unfold size at h; omega]

/-- The state at the start, for a memory with the words `l`. -/
theorem holds_begin {l : List Nat} (h : l.all (· < size) = true) : Holds 0 (Nat.shiftLeft (pack l) 64) (begin l) where
  var x := by show (0 >>> _) % _ = 0; rw [Nat.zero_shiftRight]
  mem a := by
    show ((pack l <<< 64) >>> (64 + 32 * a)) % size = l.getD a 0
    rw [Nat.shiftRight_add, Nat.shiftLeft_shiftRight, pack_word h]

/-- What the program answers, or `2^32` if it refuses. -/
noncomputable def Quick.answer (q : Quick) (turns m : Nat) : Nat := q (Nat.succ (word m turns)) (fun v _ => word v 15) 0 m

/-- **The kernel can compute the answer of a program with checks.** -/
theorem quick_answer {p : Stmt} {low turns total : Nat} (spares : (p.spares 21 && p.spares 22) = true)
    (fits : (p.sandbox low turns total).fits = true) {memory : List Nat} (words : memory.all (· < IR.size) = true)
    (size : memory.getD total 0 = memory.length) (enough : low ≤ memory.length)
    (one : turns < memory.length) (two : total < memory.length) {q : Quick} (same : (p.sandbox low turns total).quick = q) :
    (p.sandbox low turns total).answer turns memory =
      let a := q.answer turns (Nat.shiftLeft (pack memory) 64)
      if a = IR.size then none else some a := by
  subst same
  have few : memory.getD turns 0 < IR.size := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem one]; exact of_decide_eq_true (List.all_eq_true.1 words _ (List.getElem_mem one))
  have start := holds_begin words
  simp only [Stmt.fits, Bool.and_eq_true] at fits
  have does := quick_follows fits.1 (f := memory.getD turns 0 + 1) start
  have ended := sandbox_ends (low := low) spares size few enough one two
  have value : Quick.answer (p.sandbox low turns total).quick turns (Nat.shiftLeft (pack memory) 64) =
      (p.sandbox low turns total).quick (memory.getD turns 0 + 1) (fun v _ => word v 15) 0 (Nat.shiftLeft (pack memory) 64) := by
    rw [Quick.answer, start.mem]; rfl
  simp only [value]
  unfold Stmt.answer
  revert does ended
  generalize run (memory.getD turns 0 + 1) (p.sandbox low turns total) (begin memory) = o
  cases o with
  | failed => exact fun _ bad => absurd rfl bad
  | refused => exact fun does _ => (if_pos (does _)).symm
  | done t =>
    rintro ⟨v, m, h, eq⟩ _
    have eq := (eq fun v _ => word v 15).trans (h.var 15)
    simp only at eq ⊢
    rw [eq, if_neg (Nat.ne_of_lt (h.words.1 15))]

end DecoderProof.IR
