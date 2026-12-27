import DecoderProof.IR
/-!
# From DecoderIR with memory and loops to RV32IM

`Stmt.words p` is the machine code of the program `p`.  Variable `x` lives in the register `x(9 + x)`, and the word at the
address `i` of the program at the byte address `4 * i`.  The registers `x1` to `x8` are for parts of expressions.  At the end
`x1` is one, or it is zero if the program refuses.

**`compile_correct`**: from the same variables and memory, the machine code ends like the program, with the same variables and
the same memory.
-/
namespace DecoderProof.IR
open Machine

/-! ## The compiler -/

/-- Load a constant. -/
def constant (d n : Nat) : List Ins :=
  if n < 2048 then [.opi .add d 0 n] else [.lui d ((n + 2048) / 4096 * 4096 % size), .opi .add d d (extend (n % 4096))]

/-- The value is in a register already. -/
def Exp.direct : Exp → Bool
  | .var _ | .num 0 => true
  | _ => false

/-- The register with the value of an expression. -/
def Exp.place : Exp → Nat → Nat
  | .var x, _ => 9 + x
  | .num 0, _ => 0
  | _, t => 1 + t

/-- The form of an operation with a constant. -/
def short (o : Op) (k : Nat) : Option (Op × Nat) :=
  match o with
  | .mul => none
  | .sub => if 0 < k ∧ k ≤ 2048 then some (.add, size - k) else none
  | .sll | .srl | .sra => if k < 32 then some (o, k) else none
  | _ => if k < 2048 then some (o, k) else none

/-- An operation with a constant, if there is an instruction for it. -/
def Exp.short : Op → Exp → Option (Op × Nat)
  | o, .num k => IR.short o k
  | _, _ => none

/-- The address in bytes of a word at a constant address, if one instruction can reach it. -/
def Exp.near : Exp → Option Nat
  | .num k => if k < 512 then some (4 * k) else none
  | _ => none

/-- Put the value of an expression into the register `d`, with help of the registers from `1 + t` on. -/
def Exp.code : Exp → Nat → Nat → List Ins
  | .num n, d, _ => constant d n
  | .var x, d, _ => [.op .or d (9 + x) 0]
  | .at a, d, t => match a.near with
    | some k => [.lw d 0 k]
    | none => (if a.direct then [] else a.code (1 + t) t) ++ [.opi .sll (1 + t) (a.place t) 2, .lw d (1 + t) 0]
  | .op o a b, d, t => (if a.direct then [] else a.code (1 + t) t) ++
    match b.short o with
    | some (o', k) => [.opi o' d (a.place t) k]
    | none => (if b.direct then [] else b.code (2 + t) (1 + t)) ++ [.op o d (a.place t) (b.place (1 + t))]

/-- Have the value of an expression in the register `e.place t`. -/
def Exp.load (e : Exp) (t : Nat) : List Ins := if e.direct then [] else e.code (1 + t) t

/-- If the register `r` is zero, skip the next `m` instructions.  A branch reaches 1024 instructions; if the way is `far`, it is
a branch to a jump. -/
def leave (far : Bool) (r : Nat) (m : Int) : List Ins :=
  if far then [.beq r 0 2, .jump 2, .jump (m + 1)] else [.beq r 0 (m + 1)]

theorem leave_length (far : Bool) (r : Nat) (m : Int) : (leave far r m).length = if far then 3 else 1 := by cases far <;> rfl

/-- How many instructions a statement becomes.  The number `far` says whether the end of the program is far from its checks. -/
def Stmt.length (far : Bool) : Stmt → Nat
  | .skip => 0
  | .set x e => (e.code (9 + x) 0).length
  | .store a e => match a.near with
    | some _ => (e.load 1).length + 1
    | none => (a.load 0).length + (e.load 1).length + 2
  | .seq p q => p.length far + q.length far
  | .ite c p q => (c.load 0).length + (if 1000 ≤ p.length far then 3 else 1) + p.length far + 1 + q.length far
  | .loop c p => (c.load 0).length + (if 1000 ≤ p.length far then 3 else 1) + p.length far + 1
  | .check c => (c.load 0).length + if far then 3 else 1

/-- The code of a statement at the position `h`.  A check that fails goes to the position `stop`. -/
def Stmt.code (stop : Nat) (far : Bool) : Stmt → Nat → List Ins
  | .skip, _ => []
  | .set x e, _ => e.code (9 + x) 0
  | .store a e, _ => match a.near with
    | some k => e.load 1 ++ [.sw 0 (e.place 1) k]
    | none => a.load 0 ++ ([.opi .sll 1 (a.place 0) 2] ++ (e.load 1 ++ [.sw 1 (e.place 1) 0]))
  | .seq p q, h => p.code stop far h ++ q.code stop far (h + p.length far)
  | .ite c p q, h =>
    let a := c.load 0
    let l := leave (1000 ≤ p.length far) (c.place 0) (p.length far + 1)
    a ++ (l ++ (p.code stop far (h + a.length + l.length) ++ ([.jump (q.length far + 1)] ++
      q.code stop far (h + a.length + l.length + p.length far + 1))))
  | .loop c p, h =>
    let a := c.load 0
    let l := leave (1000 ≤ p.length far) (c.place 0) (p.length far + 1)
    a ++ (l ++ (p.code stop far (h + a.length + l.length) ++ [.jump (-(a.length + l.length + p.length far : Nat))]))
  | .check c, h =>
    let a := c.load 0
    a ++ leave far (c.place 0) (stop - (h + a.length + if far then 3 else 1 : Nat))

/-- Whether the end of the program can be too far away for a branch. -/
def Stmt.far (p : Stmt) : Bool := 1000 ≤ p.length false

/-- The instructions of a program. -/
def Stmt.instructions (p : Stmt) : List Ins :=
  p.code (p.length p.far + 2) p.far 0 ++ [.opi .add 1 0 1, .ebreak, .opi .add 1 0 0, .ebreak]

/-- The machine code of a program. -/
def Stmt.words (p : Stmt) : List Nat := p.instructions.map encode

/-- The registers suffice for the expression. -/
def Exp.fits : Exp → Nat → Bool
  | .num n, t => t < 8 && n < size
  | .var x, _ => x < 23
  | .at a, t => t < 8 && a.fits t
  | .op _ a b, t => t < 8 && a.fits t && b.fits (1 + t)

def Stmt.small : Stmt → Bool
  | .skip => true
  | .set x e => x < 23 && e.fits 0
  | .store a e => a.fits 0 && e.fits 1
  | .seq p q => p.small && q.small
  | .ite c p q => c.fits 0 && p.small && q.small
  | .loop c p => c.fits 0 && p.small
  | .check c => c.fits 0

/-- The compiler can translate the program: there are enough registers, and all jumps are short enough. -/
def Stmt.fits (p : Stmt) : Bool := p.small && p.instructions.all Ins.fits

/-! ## Several steps of the processor -/

section
variable {L : List Ins} {room : Nat}

/-- One step. -/
def next (code : List Nat) (room : Nat) (c : CPU) : Option CPU := (fetch code c).bind (·.act room c)

/-- The processor gets from `c` to `c'` in some steps. -/
inductive Go (code : List Nat) (room : Nat) : CPU → CPU → Prop
  | rest (c : CPU) : Go code room c c
  | step {c c' c'' : CPU} (h : next code room c = some c') (t : Go code room c' c'') : Go code room c c''

theorem Go.trans {code : List Nat} {c c' c'' : CPU} (h : Go code room c c') (t : Go code room c' c'') : Go code room c c'' := by
  induction h with
  | rest => exact t
  | step h _ ih => exact .step h (ih t)

/-- The instructions `l` are in `L` from the position `h` on. -/
def Here (L : List Ins) (h : Nat) (l : List Ins) : Prop := ∀ i v, l[i]? = some v → L[h + i]? = some v

theorem Here.left {h : Nat} {l l' : List Ins} (H : Here L h (l ++ l')) : Here L h l := fun i v e =>
  H i v (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.1 e).1]; exact e)

theorem Here.right {h : Nat} {l l' : List Ins} (H : Here L h (l ++ l')) : Here L (h + l.length) l' := fun i v e => by
  rw [Nat.add_assoc]
  exact H _ v (by rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]; exact e)

/-- One instruction. -/
theorem Here.act {h : Nat} {i : Ins} {l : List Ins} {c c' : CPU} (H : Here L h (i :: l)) (good : L.all Ins.fits = true)
    (at_ : c.pc = h) (e : i.act room c = some c') : Go (L.map encode) room c c' := by
  have mem : L[h]? = some i := H 0 i rfl
  have fits := List.all_eq_true.1 good i (List.mem_of_getElem? mem)
  refine .step ?_ (.rest _)
  rw [next, fetch, at_, List.getElem?_map, mem]
  simp only [Option.map_some, Option.bind_some, decode_encode fits, e]

/-! ## Expressions -/

private theorem size_pos : 0 < size := by decide

theorem short_eval {o o' : Op} {k k' : Nat} (h : IR.short o k = some (o', k')) (a : Nat) : o'.eval a k' = o.eval a k := by
  unfold IR.short at h
  split at h
  · cases h
  · split at h
    · cases h; rfl
    · cases h
  all_goals
    split at h
    · cases h; rfl
    · cases h

/-- The processor has the variables and the memory of the program. -/
structure Match (c : CPU) (s : State) : Prop where
  var : ∀ x < 23, c.reg (9 + x) = s.var x
  mem : c.mem = s.mem

/-- After the code for a value: it is in the register `d`, and only registers for parts of expressions from `1 + t` on have
changed. -/
structure Has (c c' : CPU) (len d t v : Nat) : Prop where
  pc : c'.pc = c.pc + len
  mem : c'.mem = c.mem
  value : c'.reg d = v
  other : ∀ r, r ≠ d → (r < 1 + t ∨ 9 ≤ r) → c'.reg r = c.reg r

theorem Match.of {c c' : CPU} {s : State} (m : Match c s) (mem : c'.mem = c.mem) (reg : ∀ r, 9 ≤ r → c'.reg r = c.reg r) :
    Match c' s := ⟨fun x hx => by rw [reg _ (Nat.le_add_right 9 x)]; exact m.var x hx, mem.trans m.mem⟩

private theorem constant_eq {n : Nat} (h : n < size) :
    ((n + 2048) / 4096 * 4096 % size + extend (n % 4096)) % size = n := by
  unfold size at h
  unfold extend size
  split <;> omega

variable {s : State} (good : L.all Ins.fits = true) (big : s.room ≤ 1073741824)
include good

theorem constant_ok {h d n : Nat} {c : CPU} (H : Here L h (constant d n)) (at_ : c.pc = h) (hd : d ≠ 0) (small : n < size) (t : Nat) :
    ∃ c', Go (L.map encode) room c c' ∧ Has c c' (constant d n).length d t n := by
  unfold constant at H ⊢
  split at H
  · rename_i low
    refine ⟨c.put d n, H.act good at_ ?_, ?_⟩
    · simp only [Ins.act, CPU.get, if_true, Op.eval, Nat.zero_add, Nat.mod_eq_of_lt small]
    · rw [if_pos low]
      exact ⟨rfl, rfl, by simp [CPU.put, write], fun r hr _ => by simp [CPU.put, write, hr]⟩
  · rename_i high
    rw [if_neg high]
    have one := H.act (room := room) (c := c) good at_ rfl
    have H' := Here.right (l := [_]) H
    refine ⟨_, one.trans (H'.act good (by rw [← at_]; rfl) rfl), ⟨rfl, rfl, ?_, fun r hr _ => ?_⟩⟩
    · simp only [CPU.put, write, if_true, CPU.get, if_neg hd, Op.eval, constant_eq small]
    · simp [CPU.put, write, hr]

/-- After the code that has a value ready in the register `r`. -/
structure Loaded (c c' : CPU) (len t r v : Nat) : Prop where
  pc : c'.pc = c.pc + len
  mem : c'.mem = c.mem
  value : c'.get r = v
  other : ∀ r, r < 1 + t ∨ 9 ≤ r → c'.reg r = c.reg r

omit good in
private theorem place_free {e : Exp} {t : Nat} (h : e.fits t = true) (direct : e.direct = false) : e.place t = 1 + t ∧ t < 8 := by
  cases e with
  | var x => cases direct
  | num n =>
    simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at h
    cases n with
    | zero => cases direct
    | succ n => exact ⟨rfl, h.1⟩
  | «at» a => simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at h; exact ⟨rfl, h.1⟩
  | op o a b => simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at h; exact ⟨rfl, h.1.1⟩

omit good in
private theorem place_kept {e : Exp} {t : Nat} (h : e.fits t = true) : e.place t < 1 + (1 + t) ∨ 9 ≤ e.place t := by
  cases direct : e.direct with
  | false => have := place_free h direct; omega
  | true =>
    cases e with
    | var x => exact .inr (Nat.le_add_right 9 x)
    | num n => cases n with
      | zero => exact .inl (show 0 < 1 + (1 + t) by omega)
      | succ n => cases direct
    | «at» => cases direct
    | op => cases direct

omit good in
private theorem times_four {v : Nat} (h : v < 1073741824) : v <<< (2 % 32) % size = 4 * v := by
  rw [show 2 % 32 = 2 from rfl, Nat.shiftLeft_eq]; unfold size; omega

omit good in
/-- The value of an expression is ready, once its own code does what it should. -/
theorem Exp.load_of {e : Exp} {h t : Nat} {c : CPU} (H : Here L h (e.load t)) (m : Match c s) (fits : e.fits t = true)
    (code : e.direct = false → Here L h (e.code (1 + t) t) →
      ∃ c', Go (L.map encode) s.room c c' ∧ Has c c' (e.code (1 + t) t).length (1 + t) t (e.val s)) :
    ∃ c', Go (L.map encode) s.room c c' ∧ Loaded c c' (e.load t).length t (e.place t) (e.val s) := by
  unfold Exp.load at H ⊢
  cases direct : e.direct with
  | true =>
    refine ⟨c, .rest c, ⟨rfl, rfl, ?_, fun _ _ => rfl⟩⟩
    cases e with
    | var x =>
      simp only [Exp.fits, decide_eq_true_eq] at fits
      have ne : ¬ 9 + x = 0 := by omega
      exact (if_neg ne).trans (m.var x fits)
    | num n =>
      cases n with
      | zero => rfl
      | succ n => cases direct
    | «at» => cases direct
    | op => cases direct
  | false =>
    rw [direct, if_neg (by decide)] at H
    obtain ⟨c', go, has⟩ := code direct H
    rw [if_neg (by decide)]
    obtain ⟨place, low⟩ := place_free fits direct
    refine ⟨c', go, has.pc, has.mem, ?_, fun r hr => has.other r (by omega) hr⟩
    rw [place, CPU.get, if_neg (by omega)]
    exact has.value

omit good in
private theorem near_eq {a : Exp} {k : Nat} (h : a.near = some k) : k = 4 * a.val s ∧ a.val s < 512 := by
  unfold Exp.near at h
  split at h
  · split at h
    · rename_i low; cases h; exact ⟨rfl, low⟩
    · cases h
  · cases h

include big in
/-- The code of an expression puts its value into the register. -/
theorem Exp.code_ok {e : Exp} {h d t : Nat} {c : CPU} (H : Here L h (e.code d t)) (at_ : c.pc = h) (hd : d ≠ 0) (m : Match c s)
    (fits : e.fits t = true) (ok : e.ok s) :
    ∃ c', Go (L.map encode) s.room c c' ∧ Has c c' (e.code d t).length d t (e.val s) := by
  induction e generalizing h d t c with
  | num n =>
    simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    exact constant_ok good H at_ hd fits.2 t
  | var x =>
    simp only [Exp.fits, decide_eq_true_eq] at fits
    refine ⟨_, H.act good at_ rfl, ⟨rfl, rfl, ?_, fun r hr _ => ?_⟩⟩
    · simp only [CPU.put, write, if_true, CPU.get, Op.eval, Nat.or_zero, Exp.val]
      rw [if_neg (by omega)]
      exact m.var x fits
    · simp [CPU.put, write, hr]
  | «at» a ih =>
    cases near : a.near with
    | some k =>
      obtain ⟨rfl, low⟩ := near_eq (s := s) near
      have eq : (Exp.at a).code d t = [.lw d 0 (4 * a.val s)] := by simp only [Exp.code, near]
      rw [eq] at H ⊢
      refine ⟨c.put d (s.mem (a.val s)), H.act good at_ ?_, ⟨rfl, rfl, ?_, fun r hr _ => ?_⟩⟩
      · have := ok.2
        simp only [Ins.act, CPU.get, if_true, Nat.zero_add, Nat.mod_eq_of_lt (show 4 * a.val s < size by unfold size; omega), m.mem,
          show 4 * a.val s / 4 = a.val s by omega]
        rw [if_pos (by omega)]
      · simp [CPU.put, write, Exp.val]
      · simp [CPU.put, write, hr]
    | none =>
    have eq : (Exp.at a).code d t = a.load t ++ [.opi .sll (1 + t) (a.place t) 2, .lw d (1 + t) 0] := by
      simp only [Exp.code, near]; rfl
    rw [eq] at H ⊢
    simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_of H.left m fits.2 fun _ H => ih H at_ (by omega) m fits.2 ok.1
    have two := H.right.act (room := s.room) good (by rw [l₁.pc, at_]) (c' := c₁.put (1 + t) (4 * a.val s)) (by
      have := ok.2
      simp only [Ins.act, l₁.value, Op.eval, times_four (show a.val s < 1073741824 by omega)])
    have three := (Here.right (l := [_]) H.right).act (room := s.room) good (c := c₁.put (1 + t) (4 * a.val s))
      (by rw [← at_]; simp only [CPU.put, l₁.pc]; rfl) (c' := (c₁.put (1 + t) (4 * a.val s)).put d (s.mem (a.val s))) (by
      have := ok.2
      simp only [Ins.act, CPU.get, CPU.put, write, if_true, Nat.add_zero, if_neg (show ¬ 1 + t = 0 by omega),
        Nat.mod_eq_of_lt (show 4 * a.val s < size by unfold size; omega), l₁.mem, m.mem,
        show 4 * a.val s / 4 = a.val s by omega]
      rw [if_pos (by omega)])
    refine ⟨_, go₁.trans (two.trans three), ⟨?_, l₁.mem, ?_, fun r hr other => ?_⟩⟩
    · show c₁.pc + 1 + 1 = c.pc + (a.load t ++ _).length
      rw [l₁.pc, List.length_append]; rfl
    · simp [CPU.put, write, Exp.val]
    · simp only [CPU.put, write, if_neg hr]
      rw [if_neg (by omega)]
      exact l₁.other r other
  | op o a b iha ihb =>
    simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    obtain ⟨⟨low, fa⟩, fb⟩ := fits
    cases short : b.short o with
    | some x =>
      obtain ⟨o', k⟩ := x
      have eq : (Exp.op o a b).code d t = a.load t ++ [.opi o' d (a.place t) k] := by
        simp only [Exp.code, short]; rfl
      rw [eq] at H ⊢
      obtain ⟨c₁, go₁, l₁⟩ := Exp.load_of H.left m fa fun _ H => iha H at_ (by omega) m fa ok.1
      have two := H.right.act (room := s.room) good (by rw [l₁.pc, at_]) (c := c₁) rfl
      refine ⟨_, go₁.trans two, ⟨?_, l₁.mem, ?_, fun r hr other => ?_⟩⟩
      · show c₁.pc + 1 = _
        rw [l₁.pc, List.length_append]; rfl
      · unfold Exp.short at short
        split at short
        · simp [CPU.put, write, Exp.val, l₁.value, short_eval short]
        · cases short
      · simp only [CPU.put, write, if_neg hr]
        exact l₁.other r other
    | none =>
      have eq : (Exp.op o a b).code d t = a.load t ++ (b.load (1 + t) ++ [.op o d (a.place t) (b.place (1 + t))]) := by
        simp only [Exp.code, short, Exp.load, show 1 + (1 + t) = 2 + t by omega]
      rw [eq] at H ⊢
      obtain ⟨c₁, go₁, l₁⟩ := Exp.load_of H.left m fa fun _ H => iha H at_ (by omega) m fa ok.1
      have m₁ : Match c₁ s := m.of l₁.mem fun r hr => l₁.other r (.inr hr)
      obtain ⟨c₂, go₂, l₂⟩ := Exp.load_of H.right.left m₁ fb fun _ H =>
        ihb H (by rw [l₁.pc, at_]) (by omega) m₁ fb ok.2
      have three := H.right.right.act (room := s.room) good (by rw [l₂.pc, l₁.pc, at_]) (c := c₂) rfl
      have kept : c₂.get (a.place t) = a.val s := by
        rw [← l₁.value, CPU.get, CPU.get, l₂.other _ (place_kept fa)]
      refine ⟨_, go₁.trans (go₂.trans three), ⟨?_, l₂.mem.trans l₁.mem, ?_, fun r hr other => ?_⟩⟩
      · show c₂.pc + 1 = _
        rw [l₂.pc, l₁.pc, List.length_append, List.length_append]; simp only [List.length_singleton]; omega
      · simp [CPU.put, write, Exp.val, kept, l₂.value]
      · simp only [CPU.put, write, if_neg hr]
        exact (l₂.other r (by omega)).trans (l₁.other r other)

include big in
theorem Exp.load_ok {e : Exp} {h t : Nat} {c : CPU} (H : Here L h (e.load t)) (at_ : c.pc = h) (m : Match c s)
    (fits : e.fits t = true) (ok : e.ok s) :
    ∃ c', Go (L.map encode) s.room c c' ∧ Loaded c c' (e.load t).length t (e.place t) (e.val s) :=
  Exp.load_of H m fits fun _ H => Exp.code_ok good big H at_ (by omega) m fits ok

/-! ## Statements -/

omit good in
theorem Stmt.code_length (p : Stmt) (stop : Nat) (far : Bool) (h : Nat) : (p.code stop far h).length = p.length far := by
  induction p generalizing h with
  | skip | set => rfl
  | store a e =>
    cases near : a.near <;> simp only [Stmt.code, Stmt.length, near, List.length_append, List.length_singleton]
    omega
  | seq p q hp hq => simp only [Stmt.code, Stmt.length, List.length_append, hp, hq]
  | ite c p q hp hq =>
    simp only [Stmt.code, Stmt.length, List.length_append, List.length_singleton, hp, hq, leave_length, decide_eq_true_eq]; omega
  | loop c p hp =>
    simp only [Stmt.code, Stmt.length, List.length_append, List.length_singleton, hp, leave_length, decide_eq_true_eq]; omega
  | check c => simp only [Stmt.code, Stmt.length, List.length_append, leave_length]

omit good in
private theorem go_eq {c : CPU} {n : Int} {k : Nat} (h : (c.pc : Int) + n = k) : c.go n = some { c with pc := k } := by
  unfold CPU.go
  rw [h, if_pos (Int.natCast_nonneg k)]; rfl

/-- The branch is taken if the register is zero. -/
private theorem leave_ok {far : Bool} {h r k : Nat} {m : Int} {c : CPU} (H : Here L h (leave far r m)) (at_ : c.pc = h)
    (to : ((h + (leave far r m).length : Nat) : Int) + m = k) :
    (c.get r = 0 → Go (L.map encode) room c { c with pc := k }) ∧
      (c.get r ≠ 0 → Go (L.map encode) room c { c with pc := h + (leave far r m).length }) := by
  subst at_
  cases far with
  | false =>
    change ((c.pc + 1 : Nat) : Int) + m = k at to
    constructor
    · intro z
      refine H.act good rfl ?_
      simp only [Ins.act, z]
      rw [if_pos (by rfl)]
      exact go_eq (by omega)
    · intro z
      refine H.act good rfl ?_
      simp only [Ins.act]
      exact if_neg z
  | true =>
    change ((c.pc + 3 : Nat) : Int) + m = k at to
    have H' : Here L c.pc [.beq r 0 2, .jump 2, .jump (m + 1)] := H
    constructor
    · intro z
      have one := H'.act (room := room) good rfl (c := c) (c' := { c with pc := c.pc + 2 }) (by
        simp only [Ins.act, z]
        rw [if_pos (by rfl)]
        exact go_eq rfl)
      exact one.trans ((Here.right (l := [_, _]) H').act good rfl (go_eq (by change ((c.pc + 2 : Nat) : Int) + _ = _; omega)))
    · intro z
      have one := H'.act (room := room) good rfl (c := c) (c' := { c with pc := c.pc + 1 }) (by
        simp only [Ins.act]
        exact if_neg z)
      exact one.trans ((Here.right (l := [_]) H').act good rfl (go_eq rfl))

/-- **The code of a statement does what the statement does.** -/
theorem Stmt.code_ok {stop f : Nat} {far : Bool} {p : Stmt} {s : State} : ∀ {h : Nat} {c : CPU}, Here L h (p.code stop far h) →
    c.pc = h → Match c s → p.small = true → s.room ≤ 1073741824 →
    (∀ t, run f p s = .done t → t.room = s.room ∧
      ∃ c', Go (L.map encode) s.room c c' ∧ Match c' t ∧ c'.pc = h + p.length far) ∧
    (run f p s = .refused → ∃ c', Go (L.map encode) s.room c c' ∧ c'.pc = stop) := by
  induction f, p, s using run.induct with
  | case1 f s =>
    intro h c H at_ m _ _
    rw [run]
    refine ⟨fun t e => ?_, fun e => (by cases e)⟩
    cases e
    exact ⟨rfl, c, .rest c, m, at_⟩
  | case2 f s x e ok =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true, decide_eq_true_eq] at small
    rw [run, if_pos ok]
    refine ⟨fun t e' => ?_, fun e' => (by cases e')⟩
    cases e'
    obtain ⟨c', go, has⟩ := Exp.code_ok good big H at_ (by omega) m small.2 ok
    refine ⟨rfl, c', go, ⟨fun y hy => ?_, has.mem.trans m.mem⟩, by rw [has.pc, at_]; rfl⟩
    by_cases e' : y = x
    · subst e'; simp only [write, if_true]; exact has.value
    · simp only [write, if_neg e']; exact (has.other _ (by omega) (.inr (by omega))).trans (m.var y hy)
  | case3 f s x e bad => intro h c _ _ _ _ _; rw [run, if_neg bad]; exact ⟨fun _ e => (by cases e), fun e => (by cases e)⟩
  | case4 f s a e ok =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    rw [run, if_pos ok]
    refine ⟨fun t e' => ?_, fun e' => (by cases e')⟩
    cases e'
    cases near : a.near with
    | some k =>
      obtain ⟨rfl, low⟩ := near_eq (s := s) near
      have eq : (Stmt.store a e).code stop far h = e.load 1 ++ [.sw 0 (e.place 1) (4 * a.val s)] := by simp only [Stmt.code, near]
      rw [← Stmt.code_length _ stop far h]
      rw [eq] at H ⊢
      obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.2 ok.2.1
      have two := H.right.act (room := s.room) good (by rw [l₁.pc, at_])
        (c' := { c₁ with pc := c₁.pc + 1, mem := write s.mem (a.val s) (e.val s) }) (by
        have := ok.2.2
        simp only [Ins.act, l₁.value, show c₁.get 0 = 0 from rfl, Nat.zero_add, l₁.mem, m.mem,
          Nat.mod_eq_of_lt (show 4 * a.val s < size by unfold size; omega), show 4 * a.val s / 4 = a.val s by omega]
        rw [if_pos (by omega)])
      refine ⟨rfl, _, go₁.trans two, ⟨fun y hy => (l₁.other _ (.inr (by omega))).trans (m.var y hy), rfl⟩, ?_⟩
      simp only [l₁.pc, at_, List.length_append, List.length_singleton]
      omega
    | none =>
    have eq : (Stmt.store a e).code stop far h =
        a.load 0 ++ ([.opi .sll 1 (a.place 0) 2] ++ (e.load 1 ++ [.sw 1 (e.place 1) 0])) := by simp only [Stmt.code, near]
    rw [← Stmt.code_length _ stop far h]
    rw [eq] at H ⊢
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.1 ok.1
    have two := H.right.left.act (room := s.room) good (by rw [l₁.pc, at_]) (c' := c₁.put 1 (4 * a.val s)) (by
      have := ok.2.2
      simp only [Ins.act, l₁.value, Op.eval, times_four (show a.val s < 1073741824 by omega)])
    have m₂ : Match (c₁.put 1 (4 * a.val s)) s := m.of l₁.mem fun r hr => by
      simp only [CPU.put, write]; rw [if_neg (by omega)]; exact l₁.other r (.inr hr)
    obtain ⟨c₃, go₃, l₃⟩ := Exp.load_ok good big H.right.right.left (by simp only [CPU.put, l₁.pc, at_]; rfl) m₂ small.2 ok.2.1
    have one : c₃.get 1 = 4 * a.val s := by
      show c₃.reg 1 = _
      rw [l₃.other 1 (.inl (by omega))]; rfl
    have four := H.right.right.right.act (room := s.room) good (by rw [l₃.pc]; simp only [CPU.put, l₁.pc, at_]; rfl)
      (c' := { c₃ with pc := c₃.pc + 1, mem := write s.mem (a.val s) (e.val s) }) (by
      have := ok.2.2
      simp only [Ins.act, one, l₃.value, Nat.add_zero, Nat.mod_eq_of_lt (show 4 * a.val s < size by unfold size; omega),
        show 4 * a.val s / 4 = a.val s by omega, l₃.mem, m₂.mem]
      rw [if_pos (by omega)])
    refine ⟨rfl, _, go₁.trans (two.trans (go₃.trans four)), ⟨fun y hy => ?_, rfl⟩, ?_⟩
    · exact (l₃.other _ (.inr (by omega))).trans (m₂.var y hy)
    · show c₃.pc + 1 = _
      rw [l₃.pc]
      simp only [CPU.put, l₁.pc, at_, List.length_append, List.length_singleton]
      omega
  | case5 f s a e bad => intro h c _ _ _ _ _; rw [run, if_neg bad]; exact ⟨fun _ e => (by cases e), fun e => (by cases e)⟩
  | case6 f s p q t e hp hq =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    have run_eq : run f (.seq p q) s = run f q t := by rw [run, e]
    obtain ⟨room, c₁, go₁, m₁, pc₁⟩ := (hp H.left at_ m small.1 big).1 t e
    have after := hq (by have := H.right; rwa [Stmt.code_length] at this) pc₁ m₁ small.2 (by omega)
    rw [run_eq, ← room]
    refine ⟨fun u e' => ?_, fun e' => ?_⟩
    · obtain ⟨r, c₂, go₂, m₂, pc₂⟩ := after.1 u e'
      exact ⟨r, c₂, (room ▸ go₁).trans go₂, m₂, by rw [pc₂, Stmt.length, Nat.add_assoc]⟩
    · obtain ⟨c₂, go₂, pc₂⟩ := after.2 e'
      exact ⟨c₂, (room ▸ go₁).trans go₂, pc₂⟩
  | case7 f s p q e hp =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    have before := hp H.left at_ m small.1 big
    have run_eq : run f (.seq p q) s = run f p s := by
      rw [run]; cases r : run f p s with
      | done t => exact absurd r (e t)
      | _ => rfl
    rw [run_eq]
    exact ⟨fun t r => absurd r (e t), before.2⟩
  | case8 f s b p q ok z hq =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    rw [run, if_pos ok, if_pos z]
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.1.1 ok
    have m₁ : Match c₁ s := m.of l₁.mem fun r hr => l₁.other r (.inr hr)
    have jump := (leave_ok (room := s.room) good H.right.left (by rw [l₁.pc, at_])
      (k := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1)
      (by omega)).1 (l₁.value.trans z)
    have after := hq (h := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1)
      (by have := H.right.right.right.right; rwa [Stmt.code_length] at this)
      (c := { c₁ with pc := _ }) rfl ⟨m₁.var, m₁.mem⟩ small.2 big
    refine ⟨fun u e' => ?_, fun e' => ?_⟩
    · obtain ⟨r, c₂, go₂, m₂, pc₂⟩ := after.1 u e'
      refine ⟨r, c₂, go₁.trans (jump.trans go₂), m₂, ?_⟩
      rw [pc₂]; simp only [Stmt.length, leave_length, decide_eq_true_eq]; omega
    · obtain ⟨c₂, go₂, pc₂⟩ := after.2 e'
      exact ⟨c₂, go₁.trans (jump.trans go₂), pc₂⟩
  | case9 f s b p q ok z hp =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    rw [run, if_pos ok, if_neg z]
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.1.1 ok
    have m₁ : Match c₁ s := m.of l₁.mem fun r hr => l₁.other r (.inr hr)
    have pass := (leave_ok (room := s.room) good H.right.left (by rw [l₁.pc, at_])
      (k := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1)
      (by omega)).2 (l₁.value.symm ▸ z)
    have inside := hp (c := { c₁ with pc := _ }) H.right.right.left rfl ⟨m₁.var, m₁.mem⟩ small.1.2 big
    refine ⟨fun u e' => ?_, fun e' => ?_⟩
    · obtain ⟨r, c₂, go₂, m₂, pc₂⟩ := inside.1 u e'
      have jump := H.right.right.right.left.act (room := s.room) good (c := c₂) (by rw [pc₂, Stmt.code_length])
        (go_eq (k := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1 +
          q.length far) (by rw [pc₂]; omega))
      refine ⟨r, _, go₁.trans (pass.trans (go₂.trans jump)), ⟨m₂.var, m₂.mem⟩, ?_⟩
      simp only [Stmt.length, leave_length, decide_eq_true_eq]; omega
    · obtain ⟨c₂, go₂, pc₂⟩ := inside.2 e'
      exact ⟨c₂, go₁.trans (pass.trans go₂), pc₂⟩
  | case10 f s c p q bad => intro h c _ _ _ _ _; rw [run, if_neg bad]; exact ⟨fun _ e => (by cases e), fun e => (by cases e)⟩
  | case11 f s b p ok z =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    rw [run.eq_def]
    simp only [if_pos ok, if_pos z]
    refine ⟨fun t e => ?_, fun e => (by cases e)⟩
    cases e
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.1 ok
    have m₁ : Match c₁ s := m.of l₁.mem fun r hr => l₁.other r (.inr hr)
    have jump := (leave_ok (room := s.room) good H.right.left (by rw [l₁.pc, at_])
      (k := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1)
      (by omega)).1 (l₁.value.trans z)
    refine ⟨rfl, _, go₁.trans jump, ⟨m₁.var, m₁.mem⟩, ?_⟩
    simp only [Stmt.length, leave_length, decide_eq_true_eq]; omega
  | case12 s c p ok z => intro h _ _ _ _ _ _; rw [run, if_pos ok, if_neg z]; exact ⟨fun _ e => (by cases e), fun e => (by cases e)⟩
  | case13 s b p ok z f t e hp hq =>
    intro h c H at_ m small big
    have small' := small
    simp only [Stmt.small, Bool.and_eq_true] at small
    have run_eq : run (f + 1) (.loop b p) s = run f (.loop b p) t := by rw [run, if_pos ok, if_neg z]; simp only [e]
    rw [run_eq]
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.1 ok
    have m₁ : Match c₁ s := m.of l₁.mem fun r hr => l₁.other r (.inr hr)
    have pass := (leave_ok (room := s.room) good H.right.left (by rw [l₁.pc, at_])
      (k := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1)
      (by omega)).2 (l₁.value.symm ▸ z)
    obtain ⟨room, c₂, go₂, m₂, pc₂⟩ := (hp (c := { c₁ with pc := _ }) H.right.right.left rfl ⟨m₁.var, m₁.mem⟩ small.2 big).1 t e
    have jump := H.right.right.right.act (room := s.room) good (c := c₂) (by rw [pc₂, Stmt.code_length])
      (go_eq (k := h) (by rw [pc₂]; omega))
    have go := go₁.trans (pass.trans (go₂.trans jump))
    have after := hq (c := { c₂ with pc := h }) H rfl ⟨m₂.var, m₂.mem⟩ small' (by omega)
    rw [room] at after
    refine ⟨fun u e' => ?_, fun e' => ?_⟩
    · obtain ⟨r, c₃, go₃, m₃, pc₃⟩ := after.1 u e'
      exact ⟨r, c₃, go.trans go₃, m₃, pc₃⟩
    · obtain ⟨c₃, go₃, pc₃⟩ := after.2 e'
      exact ⟨c₃, go.trans go₃, pc₃⟩
  | case14 s b p ok z f e hp =>
    intro h c H at_ m small big
    simp only [Stmt.small, Bool.and_eq_true] at small
    have run_eq : run (f + 1) (.loop b p) s = run f p s := by
      rw [run, if_pos ok, if_neg z]
      cases r : run f p s with
      | done t => exact absurd r (e t)
      | _ => rfl
    rw [run_eq]
    refine ⟨fun t r => absurd r (e t), fun e' => ?_⟩
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small.1 ok
    have m₁ : Match c₁ s := m.of l₁.mem fun r hr => l₁.other r (.inr hr)
    have pass := (leave_ok (room := s.room) good H.right.left (by rw [l₁.pc, at_])
      (k := h + (b.load 0).length + (leave (1000 ≤ p.length far) (b.place 0) (p.length far + 1)).length + p.length far + 1)
      (by omega)).2 (l₁.value.symm ▸ z)
    obtain ⟨c₂, go₂, pc₂⟩ := (hp (c := { c₁ with pc := _ }) H.right.right.left rfl ⟨m₁.var, m₁.mem⟩ small.2 big).2 e'
    exact ⟨c₂, go₁.trans (pass.trans go₂), pc₂⟩
  | case15 f s c p bad => intro h _ _ _ _ _ _; rw [run.eq_def]; simp only [if_neg bad]; exact ⟨fun _ e => (by cases e), fun e => (by cases e)⟩
  | case16 f s b ok z =>
    intro h c H at_ m small big
    rw [run, if_pos ok, if_pos z]
    refine ⟨fun _ e => (by cases e), fun _ => ?_⟩
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small ok
    exact ⟨_, go₁.trans ((leave_ok (room := s.room) good H.right (by rw [l₁.pc, at_]) (k := stop)
      (by rw [leave_length]; omega)).1 (l₁.value.trans z)), rfl⟩
  | case17 f s b ok z =>
    intro h c H at_ m small big
    rw [run, if_pos ok, if_neg z]
    refine ⟨fun t e => ?_, fun e => (by cases e)⟩
    cases e
    obtain ⟨c₁, go₁, l₁⟩ := Exp.load_ok good big H.left at_ m small ok
    have pass := (leave_ok (room := s.room) good H.right (by rw [l₁.pc, at_]) (k := stop)
      (by rw [leave_length]; omega)).2 (l₁.value.symm ▸ z)
    refine ⟨rfl, _, go₁.trans pass, ⟨fun x hx => (l₁.other _ (.inr (by omega))).trans (m.var x hx), l₁.mem.trans m.mem⟩, ?_⟩
    simp only [Stmt.length, leave_length]; omega
  | case18 f s c bad => intro h _ _ _ _ _ _; rw [run, if_neg bad]; exact ⟨fun _ e => (by cases e), fun e => (by cases e)⟩

/-! ## Whole programs -/

omit good in
private theorem go_run {c c' : CPU} (go : Go (L.map encode) room c c') (stop : L[c'.pc]? = some .ebreak) :
    ∃ n, Machine.run (L.map encode) room n c = some c' := by
  induction go with
  | rest c =>
    have : fetch (L.map encode) c = some .ebreak := by rw [fetch, List.getElem?_map, stop]; exact decode_encode (i := .ebreak) rfl
    exact ⟨1, by rw [Machine.run, this]⟩
  | step h _ ih =>
    obtain ⟨n, e⟩ := ih stop
    refine ⟨n + 1, ?_⟩
    rw [Machine.run]
    unfold next at h
    cases f : fetch (L.map encode) _ with
    | none => rw [f] at h; cases h
    | some i =>
      rw [f] at h
      simp only [Option.bind_some] at h
      cases i <;> first | (simp only [h, Option.bind_some]; exact e) | cases h
end

/-- **The compiler is right.**  The processor starts with the variables and the memory of the program.  If the program ends, then
the processor stops with the number one in `x1`, and with the same variables and the same memory.  If the program refuses,
then the processor stops with the number zero in `x1`. -/
theorem compile_correct {p : Stmt} (fits : p.fits = true) {s : State} (big : s.room ≤ 1073741824) {c : CPU} (m : Match c s)
    (start : c.pc = 0) :
    (∀ t, Ends p s t → ∃ n c', Machine.run p.words s.room n c = some c' ∧ c'.reg 1 = 1 ∧ Match c' t) ∧
    (Refuses p s → ∃ n c', Machine.run p.words s.room n c = some c' ∧ c'.reg 1 = 0) := by
  simp only [Stmt.fits, Bool.and_eq_true] at fits
  obtain ⟨small, good⟩ := fits
  have all : Here p.instructions 0 p.instructions := fun i v e => by rw [Nat.zero_add]; exact e
  have rest := all.right
  rw [Nat.zero_add, Stmt.code_length] at rest
  constructor
  · rintro t ⟨f, e⟩
    obtain ⟨_, c₁, go, m₁, pc⟩ := (Stmt.code_ok good all.left start m small big).1 t e
    rw [Nat.zero_add] at pc
    have one := rest.act (room := s.room) good pc (c' := c₁.put 1 1) rfl
    obtain ⟨n, h⟩ := go_run (go.trans one) (by simp only [CPU.put, pc]; exact rest 1 _ rfl)
    refine ⟨n, _, h, rfl, ⟨fun x hx => ?_, m₁.mem⟩⟩
    simp only [CPU.put, write]
    rw [if_neg (by omega)]
    exact m₁.var x hx
  · rintro ⟨f, e⟩
    obtain ⟨c₁, go, pc⟩ := (Stmt.code_ok good all.left start m small big).2 e
    have two : Here p.instructions (p.length p.far + 2) [.opi .add 1 0 0, .ebreak] :=
      Here.right (l := [.opi .add 1 0 1, .ebreak]) rest
    have one := two.act (room := s.room) good pc (c' := c₁.put 1 0) rfl
    obtain ⟨n, h⟩ := go_run (go.trans one) (by simp only [CPU.put, pc]; exact two 1 _ rfl)
    exact ⟨n, _, h, rfl⟩

end DecoderProof.IR
