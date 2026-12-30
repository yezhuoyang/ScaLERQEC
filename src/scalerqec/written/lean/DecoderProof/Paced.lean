import DecoderProof.Safe
/-!
# How long a program takes at most

`sandbox_runs` says that a program with checks always stops.  Here is how soon: after at most `K * turns + a` instructions, if its
loops may take `turns` turns together.  The numbers `K` and `a` belong to the program and hold for every memory.

They come from *paces*, one for each instruction: how many instructions follow at most, up to the end of the program or up to the next
turn of a loop, which has `K` for itself.  `paced` checks them.  Whoever writes them down has not to be trusted.  They are one large
number, because the kernel finds a part of a number faster than an element of a list.
-/
namespace DecoderProof.IR
open Machine

/-- The registers with the turns that are left, the high and the low word: those of the variables 20 and 21. -/
abbrev highWord : Nat := 29
abbrev lowWord : Nat := 30

/-- A number with 32 bits for each instruction. -/
abbrev Paces := Nat

/-- How many instructions follow the one at the position `h`. -/
def Paces.pace (w : Paces) (h : Nat) : Nat := (w >>> (32 * h + 2)) % 1073741824

/-- What is known at the position `h`, where `pay` takes one turn from the two words:

| | |
|---|---|
| 0 | nothing |
| 1 | the low word is not 0, or one has been taken from the high word for it |
| 2 | the low word is 0 |
| 3 | the low word is 0, and the high one is not | -/
def Paces.mark (w : Paces) (h : Nat) : Nat := (w >>> (32 * h)) % 4

/-- The instruction at `h` may be followed by the one at `t`.  Nothing leads back to the first two. -/
def Paces.down (w : Paces) (h t : Nat) : Bool :=
  Nat.blt 1 t && Nat.blt (w.pace t) (w.pace h) && (Nat.beq (w.mark t) 0 || Nat.beq (w.mark t) (w.mark h))

/-- The same, but at `t` it is known that `m`. -/
def Paces.finds (w : Paces) (h t m : Nat) : Bool := Nat.blt 1 t && Nat.blt (w.pace t) (w.pace h) && (Nat.beq (w.mark t) 0 || Nat.beq (w.mark t) m)

/-- The instruction at `h` keeps the pace.  Only four kinds touch the two words: those that take one from the high or the low word, where this
is right, and the branches that find out whether they are 0. -/
def Paces.keeps (w : Paces) (K h : Nat) : Ins → Bool
  | .ebreak => 0 < w.pace h
  | .opi o d a k =>
    if d = lowWord then o = .add && a = lowWord && k = size - 1 && w.mark h == 1 && w.mark (h + 1) == 0 && w.pace (h + 1) < w.pace h + K
    else if d = highWord then o = .add && a = highWord && k = size - 1 && w.mark h == 3 && w.mark (h + 1) == 1 && w.pace (h + 1) < w.pace h
    else w.down h (h + 1)
  | .op _ d _ _ | .lui d _ | .lw d _ _ => d != lowWord && d != highWord && w.down h (h + 1)
  | .sw .. => w.down h (h + 1)
  | .beq a b n =>
    if a = lowWord ∧ b = 0 then w.finds h (h + n).toNat 2 && w.finds h (h + 1) 1
    else if a = highWord ∧ b = 0 ∧ w.mark h = 2 then w.down h (h + n).toNat && w.finds h (h + 1) 3
    else w.down h (h + n).toNat && w.down h (h + 1)
  | .jump n => w.down h (h + n).toNat

/-- All instructions from the position `h` on keep the pace. -/
def Paces.paced (w : Paces) (K : Nat) : List Ins → Nat → Bool
  | [], _ => true
  | i :: l, h => w.keeps K h i && w.paced K l (h + 1)

private theorem paced_at {w : Paces} {K : Nat} : ∀ {l : List Ins} {h j : Nat} {i : Ins}, w.paced K l h = true → l[j]? = some i →
    w.keeps K (h + j) i = true
  | [], _, _, _, _, e => by simp at e
  | _ :: _, h, 0, _, p, e => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at e
    simp only [Paces.paced, Bool.and_eq_true] at p
    exact e ▸ p.1
  | _ :: _, h, j + 1, _, p, e => by
    simp only [Paces.paced, Bool.and_eq_true] at p
    have := paced_at p.2 (j := j) (by simpa using e)
    rwa [Nat.add_assoc, Nat.add_comm 1 j] at this

/-! ## Each step costs one -/

/-- The turns that are left in the registers. -/
def _root_.DecoderProof.Machine.CPU.left (c : CPU) : Nat := c.reg highWord * size + c.reg lowWord

/-- The turns that are left, or, where one is just being taken, the number that they were. -/
private def due (w : Paces) (c : CPU) : Nat :=
  if w.mark c.pc = 1 then c.reg highWord * size + (c.reg lowWord + (size - 1)) % size + 1 else c.left

/-- What is known in the state `c`, after the first two steps. -/
private structure Fine (w : Paces) (c : CPU) : Prop where
  begun : 1 < c.pc
  high : c.reg highWord < size
  low : c.reg lowWord < size
  two : w.mark c.pc = 2 → c.reg lowWord = 0
  three : w.mark c.pc = 3 → c.reg lowWord = 0 ∧ c.reg highWord ≠ 0

private def cost (w : Paces) (K : Nat) (c : CPU) : Nat := K * due w c + w.pace c.pc

/-- The number that is due is at least the one that is left, and the same if the low word is not 0. -/
private theorem left_due {w : Paces} {c : CPU} (f : Fine w c) : c.left ≤ due w c ∧ (c.reg lowWord ≠ 0 → due w c = c.left) := by
  have := f.low
  unfold due CPU.left
  split
  · by_cases z : c.reg lowWord = 0
    · rw [z]; unfold size; exact ⟨by omega, fun h => absurd rfl h⟩
    · rw [show (c.reg lowWord + (size - 1)) % size = c.reg lowWord - 1 by unfold size at *; omega]; omega
  · exact ⟨Nat.le_refl _, fun _ => rfl⟩

/-- A step that leaves both words alone, to a place where `m` is known. -/
private theorem finds_ok {w : Paces} {K m : Nat} {c c' : CPU} (f : Fine w c) (sameH : c'.reg highWord = c.reg highWord) (sameL : c'.reg lowWord = c.reg lowWord)
    (d : w.finds c.pc c'.pc m = true) (one : m = 1 → w.mark c.pc = 1 ∨ c.reg lowWord ≠ 0) (two : m = 2 → c.reg lowWord = 0)
    (three : m = 3 → c.reg lowWord = 0 ∧ c.reg highWord ≠ 0) : Fine w c' ∧ cost w K c' < cost w K c := by
  simp only [Paces.finds, Bool.and_eq_true, Bool.or_eq_true, Nat.blt_eq, Nat.beq_eq] at d
  obtain ⟨⟨begun, less⟩, known⟩ := d
  refine ⟨⟨begun, sameH ▸ f.high, sameL ▸ f.low, fun e => ?_, fun e => ?_⟩, ?_⟩
  · rw [sameL]; exact two (by omega)
  · rw [sameL, sameH]; exact three (by omega)
  · have : due w c' ≤ due w c := by
      by_cases e : w.mark c'.pc = 1
      · have eq : due w c' = c.reg highWord * size + (c.reg lowWord + (size - 1)) % size + 1 := by rw [due, if_pos e, sameH, sameL]
        rcases one (by omega) with o | o
        · rw [eq, due, if_pos o]; exact Nat.le_refl _
        · rw [eq, (left_due f).2 o, CPU.left, show (c.reg lowWord + (size - 1)) % size = c.reg lowWord - 1 by have := f.low; unfold size at *; omega]; omega
      · rw [show due w c' = c.left by rw [due, if_neg e, CPU.left, sameH, sameL]; rfl]; exact (left_due f).1
    unfold cost
    exact Nat.add_lt_add_of_le_of_lt (Nat.mul_le_mul_left K this) less

private theorem down_ok {w : Paces} {K : Nat} {c c' : CPU} (f : Fine w c) (sameH : c'.reg highWord = c.reg highWord) (sameL : c'.reg lowWord = c.reg lowWord)
    (d : w.down c.pc c'.pc = true) : Fine w c' ∧ cost w K c' < cost w K c :=
  finds_ok (m := w.mark c.pc) f sameH sameL d .inl f.two f.three

private theorem go_pc {c c' : CPU} {n : Int} (e : c.go n = some c') : c'.pc = (c.pc + n).toNat ∧ c'.reg = c.reg := by
  unfold CPU.go at e
  split at e
  · cases e; exact ⟨rfl, rfl⟩
  · cases e

private theorem put_same {c : CPU} {d v : Nat} : (c.put d v).reg d = v := by simp [CPU.put, write]

/-- One is taken from a register, where 0 becomes the largest word. -/
private theorem less_one {c : CPU} {r : Nat} (h : r ≠ 0) : Op.add.eval (c.get r) (size - 1) = (c.reg r + (size - 1)) % size := by
  rw [CPU.get, if_neg h, Op.eval]

private theorem step_ok {w : Paces} {K room : Nat} {c c' : CPU} {i : Ins} (f : Fine w c) (k : w.keeps K c.pc i = true)
    (e : i.act room c = some c') : Fine w c' ∧ cost w K c' < cost w K c := by
  have put {r d v : Nat} (hd : d ≠ r) : (c.put d v).reg r = c.reg r := by simp [CPU.put, write, Ne.symm hd]
  cases i with
  | ebreak => cases e
  | op o d a b | lui d k | lw d a k =>
    simp only [Paces.keeps, Bool.and_eq_true, bne_iff_ne, ne_eq] at k
    simp only [Ins.act] at e
    first
      | (cases e; exact down_ok f (put k.1.2) (put k.1.1) k.2)
      | (split at e
         · cases e; exact down_ok f (put k.1.2) (put k.1.1) k.2
         · cases e)
  | sw a b n =>
    simp only [Ins.act] at e
    split at e
    · cases e; exact down_ok f rfl rfl k
    · cases e
  | jump n =>
    obtain ⟨pc, reg⟩ := go_pc e
    exact down_ok f (by rw [reg]) (by rw [reg]) (by rw [pc]; exact k)
  | beq a b n =>
    simp only [Ins.act] at e
    simp only [Paces.keeps] at k
    by_cases l : a = lowWord ∧ b = 0
    · rw [if_pos l, Bool.and_eq_true] at k
      obtain ⟨rfl, rfl⟩ := l
      split at e
      · rename_i zero
        obtain ⟨pc, reg⟩ := go_pc e
        exact finds_ok (m := 2) f (by rw [reg]) (by rw [reg]) (by rw [pc]; exact k.1) (fun h => nomatch h) (fun _ => zero) fun h => nomatch h
      · rename_i other
        cases e
        exact finds_ok (m := 1) f rfl rfl k.2 (fun _ => .inr other) (fun h => nomatch h) fun h => nomatch h
    rw [if_neg l] at k
    by_cases h : a = highWord ∧ b = 0 ∧ w.mark c.pc = 2
    · rw [if_pos h, Bool.and_eq_true] at k
      obtain ⟨rfl, rfl, known⟩ := h
      split at e
      · obtain ⟨pc, reg⟩ := go_pc e
        exact down_ok f (by rw [reg]) (by rw [reg]) (by rw [pc]; exact k.1)
      · rename_i other
        cases e
        exact finds_ok (m := 3) f rfl rfl k.2 (fun h => nomatch h) (fun h => nomatch h) fun _ => ⟨f.two known, other⟩
    · rw [if_neg h, Bool.and_eq_true] at k
      split at e
      · obtain ⟨pc, reg⟩ := go_pc e
        exact down_ok f (by rw [reg]) (by rw [reg]) (by rw [pc]; exact k.1)
      · cases e; exact down_ok f rfl rfl k.2
  | opi o d a n =>
    simp only [Ins.act] at e
    simp only [Paces.keeps] at k
    cases e
    by_cases l : d = lowWord
    · rw [if_pos l] at k
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at k
      obtain ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, one⟩, zero⟩, less⟩ := k
      have value : (c.put d (Op.add.eval (c.get lowWord) (size - 1))).reg lowWord = (c.reg lowWord + (size - 1)) % size := by
        rw [l, put_same, less_one (by decide)]
      have other : (c.put d (Op.add.eval (c.get lowWord) (size - 1))).reg highWord = c.reg highWord := put (by rw [l]; decide)
      have at_ : (c.put d (Op.add.eval (c.get lowWord) (size - 1))).pc = c.pc + 1 := rfl
      refine ⟨⟨Nat.lt_succ_of_lt f.begun, other ▸ f.high, value ▸ Nat.mod_lt _ (by decide), fun e => ?_, fun e => ?_⟩, ?_⟩
      · rw [at_, zero] at e; cases e
      · rw [at_, zero] at e; cases e
      · have new : due w (c.put d (Op.add.eval (c.get lowWord) (size - 1))) = c.reg highWord * size + (c.reg lowWord + (size - 1)) % size := by
          rw [due, at_, zero, if_neg (by decide), CPU.left, value, other]
        have old : due w c = c.reg highWord * size + (c.reg lowWord + (size - 1)) % size + 1 := by rw [due, if_pos one]
        unfold cost
        rw [new, old, at_, show ∀ a, K * (a + 1) = K * a + K from fun a => Nat.mul_succ K a]
        omega
    rw [if_neg l] at k
    by_cases h : d = highWord
    · rw [if_pos h] at k
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at k
      obtain ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, three⟩, one⟩, less⟩ := k
      obtain ⟨zero, some⟩ := f.three three
      have big := f.high
      have value : (c.put d (Op.add.eval (c.get highWord) (size - 1))).reg highWord = c.reg highWord - 1 := by
        rw [h, put_same, less_one (by decide)]
        unfold size at *; omega
      have other : (c.put d (Op.add.eval (c.get highWord) (size - 1))).reg lowWord = 0 := (put (by rw [h]; decide)).trans zero
      have at_ : (c.put d (Op.add.eval (c.get highWord) (size - 1))).pc = c.pc + 1 := rfl
      refine ⟨⟨Nat.lt_succ_of_lt f.begun, by rw [value]; omega, by rw [other]; decide, fun _ => other, fun e => ?_⟩, ?_⟩
      · rw [at_, one] at e; cases e
      · have new : due w (c.put d (Op.add.eval (c.get highWord) (size - 1))) = due w c := by
          rw [due, at_, if_pos one, due, if_neg (by rw [three]; decide), CPU.left, value, other, zero]
          unfold size; omega
        unfold cost
        rw [new, at_]
        exact Nat.add_lt_add_left less _
    · rw [if_neg h] at k
      exact down_ok f (put h) (put l) k

/-- More steps do not change the end. -/
private theorem run_longer {code : List Nat} {room : Nat} {c' : CPU} : ∀ {n m : Nat} {c : CPU}, n ≤ m →
    Machine.run code room n c = some c' → Machine.run code room m c = some c'
  | 0, _, _, _, e => by cases e
  | n + 1, 0, _, le, _ => absurd le (by omega)
  | n + 1, m + 1, c, le, e => by
    rw [Machine.run] at e ⊢
    split at e
    · cases e
    · exact e
    · rename_i i ne _
      cases h : i.act room c with
      | none => rw [h] at e; cases e
      | some d =>
        rw [h] at e
        exact run_longer (Nat.le_of_succ_le_succ le) e

private theorem paced_run {w : Paces} {K room : Nat} {L : List Ins} (fits : L.all Ins.fits = true) (paced : w.paced K (L.drop 2) 2 = true)
    {c' : CPU} : ∀ {n : Nat} {c : CPU}, Fine w c → Machine.run (L.map encode) room n c = some c' →
      Machine.run (L.map encode) room (cost w K c) c = some c'
  | 0, _, _, e => by cases e
  | n + 1, c, f, e => by
    rw [Machine.run] at e
    have look : ∀ i, fetch (L.map encode) c = some i → w.keeps K c.pc i = true := by
      intro i h
      rw [fetch, List.getElem?_map] at h
      cases g : L[c.pc]? with
      | none => rw [g] at h; cases h
      | some j =>
        rw [g] at h
        simp only [Option.map_some, Option.bind_some, decode_encode (List.all_eq_true.1 fits j (List.mem_of_getElem? g))] at h
        cases h
        obtain ⟨r, hr⟩ : ∃ r, c.pc = 2 + r := ⟨c.pc - 2, by have := f.begun; omega⟩
        rw [hr] at g ⊢
        exact paced_at paced (by rw [List.getElem?_drop]; exact g)
    cases g : fetch (L.map encode) c with
    | none => rw [g] at e; cases e
    | some i =>
      have keeps := look i g
      rw [g] at e
      by_cases stop : i = .ebreak
      · subst stop
        have := of_decide_eq_true keeps
        obtain ⟨r, hr⟩ : ∃ r, cost w K c = r + 1 := ⟨cost w K c - 1, by unfold cost; omega⟩
        rw [hr, Machine.run, g]
        exact e
      · have e : (i.act room c).bind (Machine.run (L.map encode) room n) = some c' := by
          cases i <;> first | exact e | exact absurd rfl stop
        cases h : i.act room c with
        | none => rw [h] at e; cases e
        | some d =>
          rw [h] at e
          obtain ⟨fine, less⟩ := step_ok f keeps h
          have := paced_run fits paced fine e
          obtain ⟨r, hr⟩ : ∃ r, cost w K c = r + 1 := ⟨cost w K c - 1, by omega⟩
          rw [hr, Machine.run, g]
          have := run_longer (m := r) (by omega) this
          cases i <;> first | (simp only [h, Option.bind_some]; exact this) | exact absurd rfl stop

private theorem Stmt.sandbox_first {p : Stmt} {low turns total : Nat} (near : turns + 1 < 512) :
    ∃ l, (p.sandbox low turns total).instructions = .lw lowWord 0 (4 * turns) :: .lw highWord 0 (4 * (turns + 1)) :: l := by
  unfold Stmt.instructions Stmt.sandbox
  simp only [Stmt.code, Exp.code, Exp.near, if_pos near, if_pos (Nat.lt_of_succ_lt near), List.cons_append, List.nil_append]
  exact ⟨_, rfl⟩

/-- Load a word at a constant address. -/
private theorem load_step {l : List Ins} {r a room n : Nat} {c c' : CPU} (good : (Ins.lw r 0 (4 * a)).fits = true) (here : l[c.pc]? = some (.lw r 0 (4 * a)))
    (near : a < 512) (inside : a < room) (run : Machine.run (l.map encode) room (n + 1) c = some c') :
    ∀ m, Machine.run (l.map encode) room (m + 1) c = Machine.run (l.map encode) room m (c.put r (c.mem a)) ∧
      Machine.run (l.map encode) room n (c.put r (c.mem a)) = some c' := by
  have g : fetch (l.map encode) c = some (.lw r 0 (4 * a)) := by
    rw [fetch, List.getElem?_map, here]; exact decode_encode good
  have act : (Ins.lw r 0 (4 * a)).act room c = some (c.put r (c.mem a)) := by
    have i : (c.get 0 + 4 * a) % IR.size = 4 * a := by
      simp only [CPU.get, if_true, Nat.zero_add]; exact Nat.mod_eq_of_lt (by unfold IR.size; omega)
    simp only [Ins.act, i]
    rw [if_pos ⟨by omega, by omega⟩, show 4 * a / 4 = a by omega]
  have next (m : Nat) : Machine.run (l.map encode) room (m + 1) c = Machine.run (l.map encode) room m (c.put r (c.mem a)) := by
    rw [Machine.run, g]; simp only [act, Option.bind_some]
  exact fun m => ⟨next m, next n ▸ run⟩

/-- **A program with checks stops in time.**  From a memory whose word `total` is its length and whose words `turns` and `turns + 1` say how
many turns all loops may take together, the machine code stops after at most `K` instructions for each turn and `a` others.  It stops with the
answer of the program, or with none if the program has none. -/
theorem sandbox_in_time {p : Stmt} {low turns total : Nat} (spares : p.free = true)
    (fits : (p.sandbox low turns total).fits = true) (w : Paces) (K : Nat) (near : turns + 1 < 512)
    (paced : w.paced K ((p.sandbox low turns total).instructions.drop 2) 2 = true) (free : w.mark 2 = 0)
    {memory : List Nat} (suited : Suited low turns total memory) (big : memory.length ≤ 1073741824) :
    ∃ c, Machine.run (p.sandbox low turns total).words memory.length (K * two memory turns + w.pace 2 + 2)
        (Machine.boot memory) = some c ∧
      (c.reg 1 = 1 ∧ (p.sandbox low turns total).answer turns memory = some (c.reg 24) ∨
        c.reg 1 = 0 ∧ (p.sandbox low turns total).answer turns memory = none) := by
  obtain ⟨k, c, run, ends⟩ := sandbox_runs spares fits suited big
  refine ⟨c, ?_, ends⟩
  have good : (p.sandbox low turns total).instructions.all Ins.fits = true := by
    simp only [Stmt.fits, Bool.and_eq_true] at fits; exact fits.2
  obtain ⟨l, first⟩ := Stmt.sandbox_first (p := p) (low := low) (total := total) near
  rw [Stmt.words, first] at run ⊢
  rw [first] at good paced
  simp only [List.all_cons, Bool.and_eq_true] at good
  cases k with
  | zero => cases run
  | succ k =>
    obtain ⟨same, run⟩ := load_step good.1 rfl (Nat.lt_of_succ_lt near) (Nat.lt_of_succ_lt suited.one) run (K * two memory turns + w.pace 2 + 1)
    rw [same]
    cases k with
    | zero => cases run
    | succ k =>
      obtain ⟨same, run⟩ := load_step good.2.1 rfl near suited.one run (K * two memory turns + w.pace 2)
      rw [same]
      have := paced_run (w := w) (K := K) (room := memory.length) (L := .lw lowWord 0 (4 * turns) :: .lw highWord 0 (4 * (turns + 1)) :: l)
        (by simp only [List.all_cons, Bool.and_eq_true]; exact good) paced
        (c := ((Machine.boot memory).put lowWord (memory.getD turns 0)).put highWord (memory.getD (turns + 1) 0))
        ⟨Nat.lt_succ_self 1, suited.high, suited.few, fun m => absurd (free.symm.trans m) (by decide),
          fun m => absurd (free.symm.trans m) (by decide)⟩ run
      rw [show K * two memory turns + w.pace 2 = cost w K (((Machine.boot memory).put lowWord (memory.getD turns 0)).put highWord (memory.getD (turns + 1) 0)) by
        rw [cost, due, show CPU.pc _ = 2 from rfl, free, if_neg (by decide)]; rfl]
      exact this

end DecoderProof.IR
