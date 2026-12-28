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

/-- The register with the turns that are left: that of the variable 21. -/
def meter : Nat := 30

/-- A number with 32 bits for each instruction. -/
abbrev Paces := Nat

/-- For the instruction at the position `h`: how many follow, and in the lowest bit whether it is known here that turns are left. -/
def Paces.at (w : Paces) (h : Nat) : Nat × Bool :=
  ((w >>> (32 * h + 1)) % 2147483648, Nat.beq ((w >>> (32 * h)) % 2) 1)

/-- The instruction at `h` may be followed by the one at `t`.  Nothing leads back to the first one. -/
def Paces.down (w : Paces) (h t : Nat) : Bool := t != 0 && (w.at t).1 < (w.at h).1 && (!(w.at t).2 || (w.at h).2)

/-- The instruction at `h` keeps the pace.  Only two kinds touch the meter: one that takes a turn from it, where turns are left, and a
branch that finds out whether there are any. -/
def Paces.keeps (w : Paces) (K h : Nat) : Ins → Bool
  | .ebreak => 0 < (w.at h).1
  | .opi o d a k => if d = meter then o = .add && a = meter && k = size - 1 && (w.at h).2 && !(w.at (h + 1)).2 &&
      (w.at (h + 1)).1 < (w.at h).1 + K else w.down h (h + 1)
  | .op _ d _ _ | .lui d _ | .lw d _ _ => d != meter && w.down h (h + 1)
  | .sw .. => w.down h (h + 1)
  | .beq a b n => if a = meter ∧ b = 0 then w.down h (h + n).toNat && !(w.at (h + n).toNat).2 &&
      (w.at (h + 1)).1 < (w.at h).1 else w.down h (h + n).toNat && w.down h (h + 1)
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

/-- What is known in the state `c`, after the first step. -/
private structure Fine (w : Paces) (c : CPU) : Prop where
  begun : c.pc ≠ 0
  small : c.reg meter < size
  left : (w.at c.pc).2 = true → c.reg meter ≠ 0

private def cost (w : Paces) (K : Nat) (c : CPU) : Nat := K * c.reg meter + (w.at c.pc).1

private theorem down_ok {w : Paces} {K : Nat} {c c' : CPU} (f : Fine w c) (same : c'.reg meter = c.reg meter)
    (d : w.down c.pc c'.pc = true) : Fine w c' ∧ cost w K c' < cost w K c := by
  simp only [Paces.down, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, Bool.not_eq_true', bne_iff_ne, ne_eq] at d
  refine ⟨⟨d.1.1, same ▸ f.small, fun m => same ▸ f.left (d.2.resolve_left (by simp [m]))⟩, ?_⟩
  unfold cost
  rw [same]
  omega

private theorem go_pc {c c' : CPU} {n : Int} (e : c.go n = some c') : c'.pc = (c.pc + n).toNat ∧ c'.reg = c.reg := by
  unfold CPU.go at e
  split at e
  · cases e; exact ⟨rfl, rfl⟩
  · cases e

private theorem step_ok {w : Paces} {K room : Nat} {c c' : CPU} {i : Ins} (f : Fine w c) (k : w.keeps K c.pc i = true)
    (e : i.act room c = some c') : Fine w c' ∧ cost w K c' < cost w K c := by
  have put {d v : Nat} (hd : d ≠ meter) : (c.put d v).reg meter = c.reg meter := by simp [CPU.put, write, Ne.symm hd]
  cases i with
  | ebreak => cases e
  | op o d a b | lui d k | lw d a k =>
    simp only [Paces.keeps, Bool.and_eq_true, bne_iff_ne, ne_eq] at k
    simp only [Ins.act] at e
    first
      | (cases e; exact down_ok f (put k.1) k.2)
      | (split at e
         · cases e; exact down_ok f (put k.1) k.2
         · cases e)
  | sw a b n =>
    simp only [Ins.act] at e
    split at e
    · cases e; exact down_ok f rfl k
    · cases e
  | jump n =>
    obtain ⟨pc, reg⟩ := go_pc e
    exact down_ok f (by rw [reg]) (by rw [pc]; exact k)
  | beq a b n =>
    simp only [Ins.act] at e
    simp only [Paces.keeps] at k
    by_cases h : a = meter ∧ b = 0
    · rw [if_pos h] at k
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at k
      obtain ⟨rfl, rfl⟩ := h
      split at e
      · obtain ⟨pc, reg⟩ := go_pc e
        exact down_ok f (by rw [reg]) (by rw [pc]; exact k.1.1)
      · rename_i other
        cases e
        exact ⟨⟨Nat.succ_ne_zero _, f.small, fun _ => other⟩, by unfold cost; exact Nat.add_lt_add_left k.2 _⟩
    · rw [if_neg h, Bool.and_eq_true] at k
      split at e
      · obtain ⟨pc, reg⟩ := go_pc e
        exact down_ok f (by rw [reg]) (by rw [pc]; exact k.1)
      · cases e; exact down_ok f rfl k.2
  | opi o d a n =>
    simp only [Ins.act] at e
    simp only [Paces.keeps] at k
    cases e
    by_cases h : d = meter
    · rw [if_pos h] at k
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at k
      obtain ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, m⟩, m'⟩, less⟩ := k
      have some := f.left m
      have small := f.small
      have value : (c.put d (Op.add.eval (c.get meter) (size - 1))).reg meter = c.reg meter - 1 := by
        simp only [CPU.put, write, h, if_true, Op.eval, CPU.get, meter, show (30 : Nat) = 0 ↔ False by decide, if_false] at *
        unfold size at *
        omega
      refine ⟨⟨Nat.succ_ne_zero _, by rw [value]; omega, fun m => ?_⟩, ?_⟩
      · rw [show (c.put d (Op.add.eval (c.get meter) (size - 1))).pc = c.pc + 1 from rfl, m'] at m; cases m
      · unfold cost
        rw [value, show (c.put d (Op.add.eval (c.get meter) (size - 1))).pc = c.pc + 1 from rfl]
        obtain ⟨r, hr⟩ : ∃ r, c.reg meter = r + 1 := ⟨c.reg meter - 1, by omega⟩
        rw [hr, Nat.add_sub_cancel, Nat.mul_succ]
        omega
    · rw [if_neg h] at k
      exact down_ok f (put h) k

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

private theorem paced_run {w : Paces} {K room : Nat} {L : List Ins} (fits : L.all Ins.fits = true) (paced : w.paced K (L.drop 1) 1 = true)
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
        obtain ⟨r, hr⟩ : ∃ r, c.pc = 1 + r := ⟨c.pc - 1, by have := f.begun; omega⟩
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

private theorem Stmt.sandbox_first {p : Stmt} {low turns total : Nat} (near : turns < 512) :
    ∃ l, (p.sandbox low turns total).instructions = .lw meter 0 (4 * turns) :: l := by
  unfold Stmt.instructions Stmt.sandbox
  simp only [Stmt.code, Exp.code, Exp.near, if_pos near, List.cons_append, List.nil_append]
  exact ⟨_, rfl⟩

/-- **A program with checks stops in time.**  From a memory whose word `total` is its length and whose word `turns` says how many turns
all loops may take together, the machine code stops after at most `K` instructions for each turn and `a` others.  It stops with the
answer of the program, or with none if the program has none. -/
theorem sandbox_in_time {p : Stmt} {low turns total : Nat} (spares : (p.spares 21 && p.spares 22) = true)
    (fits : (p.sandbox low turns total).fits = true) (w : Paces) (K : Nat) (near : turns < 512)
    (paced : w.paced K ((p.sandbox low turns total).instructions.drop 1) 1 = true) (free : (w.at 1).2 = false)
    {memory : List Nat} (size : memory.getD total 0 = memory.length)
    (few : memory.getD turns 0 < IR.size) (big : memory.length ≤ 1073741824) (enough : low ≤ memory.length)
    (one : turns < memory.length) (two : total < memory.length) :
    ∃ c, Machine.run (p.sandbox low turns total).words memory.length (K * memory.getD turns 0 + (w.at 1).1 + 1)
        (Machine.boot memory) = some c ∧
      (c.reg 1 = 1 ∧ (p.sandbox low turns total).answer turns memory = some (c.reg 24) ∨
        c.reg 1 = 0 ∧ (p.sandbox low turns total).answer turns memory = none) := by
  obtain ⟨k, c, run, ends⟩ := sandbox_runs spares fits size few big enough one two
  refine ⟨c, ?_, ends⟩
  have good : (p.sandbox low turns total).instructions.all Ins.fits = true := by
    simp only [Stmt.fits, Bool.and_eq_true] at fits; exact fits.2
  obtain ⟨l, first⟩ : ∃ l, (p.sandbox low turns total).instructions = .lw meter 0 (4 * turns) :: l := by
    have := Stmt.sandbox_first (p := p) (low := low) (total := total) near
    exact ⟨_, this.choose_spec⟩
  rw [Stmt.words, first] at run ⊢
  rw [first] at good paced
  cases k with
  | zero => cases run
  | succ k =>
    have g : fetch ((Ins.lw meter 0 (4 * turns) :: l).map encode) (Machine.boot memory) = some (.lw meter 0 (4 * turns)) := by
      rw [fetch, List.map_cons]
      exact decode_encode (List.all_eq_true.1 good _ List.mem_cons_self)
    have act : (Ins.lw meter 0 (4 * turns)).act memory.length (Machine.boot memory) =
        some ((Machine.boot memory).put meter (memory.getD turns 0)) := by
      have i : ((Machine.boot memory).get 0 + 4 * turns) % IR.size = 4 * turns := by
        simp only [CPU.get, if_true, Nat.zero_add]; exact Nat.mod_eq_of_lt (by unfold IR.size; omega)
      simp only [Ins.act, i]
      rw [if_pos ⟨by omega, by omega⟩, show 4 * turns / 4 = turns by omega]
      rfl
    rw [Machine.run, g] at run ⊢
    simp only [act, Option.bind_some] at run ⊢
    have := paced_run (L := .lw meter 0 (4 * turns) :: l) (w := w) (K := K) good (room := memory.length)
      paced (c := (Machine.boot memory).put meter (memory.getD turns 0)) ⟨Nat.one_ne_zero, by simpa [CPU.put, write] using few,
        fun m => by rw [show ((Machine.boot memory).put meter _).pc = 1 from rfl, free] at m; cases m⟩ run
    simpa [cost, CPU.put, write, Machine.boot] using this

end DecoderProof.IR
