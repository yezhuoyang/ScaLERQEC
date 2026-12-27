/-!
# A processor

What the instructions of RV32IM do that the compiler in `DecoderProof.Compile` uses.  The code is a list of words of 32 bits, as
in the memory of a processor, and every step reads one word and decodes it.  The numbers of the fields are those of the RISC-V
instruction set manual.

Addresses in the data memory are bytes, and only whole words are read and written: `mem i` is the word at the address `4 * i`.
A step outside the memory, or to an address that is not a multiple of four, is a fault.  The processor stops at `ebreak`.
-/
namespace DecoderProof.IR

/-- Operations on words of 32 bits: the instructions of RV32IM with these names. -/
inductive Op where
  | add | sub | mul | and | or | xor | sll | srl | sra | ltu | lt
deriving DecidableEq, Repr

/-- The words are the numbers below this one. -/
abbrev size : Nat := 4294967296

/-- The word with the other sign bit: words with a sign are compared like this. -/
def lift (a : Nat) : Nat := (a + 2147483648) % size

def Op.eval : Op → Nat → Nat → Nat
  | .add, a, b => (a + b) % size
  | .sub, a, b => (a + (size - b)) % size
  | .mul, a, b => a * b % size
  | .and, a, b => a &&& b
  | .or, a, b => a ||| b
  | .xor, a, b => a ^^^ b
  | .sll, a, b => a <<< (b % 32) % size
  | .srl, a, b => a >>> (b % 32)
  | .sra, a, b => if a < 2147483648 then a >>> (b % 32) else size - 1 - (size - 1 - a) >>> (b % 32)
  | .ltu, a, b => if a < b then 1 else 0
  | .lt, a, b => if lift a < lift b then 1 else 0

/-- A function with another value at one place. -/
def write (f : Nat → Nat) (i v : Nat) : Nat → Nat := fun j => if j = i then v else f j

end DecoderProof.IR

namespace DecoderProof.Machine
open IR

/-! ## Instructions -/

/-- `d`, `a` and `b` are registers, `k` is a word, and `n` counts instructions, backwards if it is negative. -/
inductive Ins where
  | op (o : Op) (d a b : Nat)
  /-- The same with a constant.  `sub` and `mul` have no such form. -/
  | opi (o : Op) (d a k : Nat)
  | lui (d k : Nat)
  | lw (d a k : Nat)
  | sw (a b k : Nat)
  | beq (a b : Nat) (n : Int)
  /-- A jump that saves no address. -/
  | jump (n : Int)
  | ebreak
deriving DecidableEq, Repr

/-- The fields `funct3` and `funct7`. -/
def fields : Op → Nat × Nat
  | .add => (0, 0) | .sub => (0, 32) | .mul => (0, 1) | .and => (7, 0) | .or => (6, 0) | .xor => (4, 0)
  | .sll => (1, 0) | .srl => (5, 0) | .sra => (5, 32) | .ltu => (3, 0) | .lt => (2, 0)

def isShift : Op → Bool
  | .sll | .srl | .sra => true
  | _ => false

/-- The word of an instruction. -/
def encode : Ins → Nat
  | .op o d a b => 51 + 128 * d + 4096 * (fields o).1 + 32768 * a + 1048576 * b + 33554432 * (fields o).2
  | .opi o d a k => 19 + 128 * d + 4096 * (fields o).1 + 32768 * a + 1048576 * (k % 4096) + 33554432 * (fields o).2
  | .lui d k => 55 + 128 * d + k
  | .lw d a k => 3 + 128 * d + 8192 + 32768 * a + 1048576 * (k % 4096)
  | .sw a b k => 35 + 128 * (k % 32) + 8192 + 32768 * a + 1048576 * b + 33554432 * (k % 4096 / 32)
  | .beq a b n =>
    let k := (4 * n % 8192).toNat
    99 + 128 * (k / 2048 % 2 + 2 * (k / 2 % 16)) + 32768 * a + 1048576 * b + 33554432 * (k / 32 % 64 + 64 * (k / 4096))
  | .jump n =>
    let k := (4 * n % 2097152).toNat
    111 + 4096 * (k / 4096 % 256) + 1048576 * (k / 2048 % 2 + 2 * (k / 2 % 1024) + 2048 * (k / 1048576))
  | .ebreak => 1048691

/-- A number of `2 * h` values, read with a sign. -/
def signed (h k : Nat) : Int := if k < h then k else (k : Int) - (2 * h : Nat)

/-- The word with the sign of a number of 12 bits. -/
def extend (k : Nat) : Nat := if k < 2048 then k else k + (size - 4096)

/-- The offset of a branch in instructions, if it is one. -/
def whole (k : Int) : Option Int := if k % 4 = 0 then some (k / 4) else none

/-- The instruction of a word, if the word is one of those above. -/
def decode (w : Nat) : Option Ins :=
  let d := w / 128 % 32
  let f := w / 4096 % 8
  let a := w / 32768 % 32
  let b := w / 1048576 % 32
  let u := w / 33554432
  let k := w / 1048576
  if size ≤ w then none else
  match w % 128 with
  | 51 => match f, u with
    | 0, 0 => some (.op .add d a b)
    | 0, 32 => some (.op .sub d a b)
    | 0, 1 => some (.op .mul d a b)
    | 7, 0 => some (.op .and d a b)
    | 6, 0 => some (.op .or d a b)
    | 4, 0 => some (.op .xor d a b)
    | 1, 0 => some (.op .sll d a b)
    | 5, 0 => some (.op .srl d a b)
    | 5, 32 => some (.op .sra d a b)
    | 3, 0 => some (.op .ltu d a b)
    | 2, 0 => some (.op .lt d a b)
    | _, _ => none
  | 19 => match f with
    | 0 => some (.opi .add d a (extend k))
    | 7 => some (.opi .and d a (extend k))
    | 6 => some (.opi .or d a (extend k))
    | 4 => some (.opi .xor d a (extend k))
    | 3 => some (.opi .ltu d a (extend k))
    | 2 => some (.opi .lt d a (extend k))
    | 1 => if u = 0 then some (.opi .sll d a b) else none
    | _ => if u = 0 then some (.opi .srl d a b) else if u = 32 then some (.opi .sra d a b) else none
  | 55 => some (.lui d (w / 4096 * 4096))
  | 3 => if f = 2 then some (.lw d a (extend k)) else none
  | 35 => if f = 2 then some (.sw a b (extend (32 * u + d))) else none
  | 99 => if f = 0 then
      (whole (signed 4096 (4096 * (u / 64) + 2048 * (d % 2) + 32 * (u % 64) + 2 * (d / 2)))).map (.beq a b) else none
  | 111 => if d = 0 then (whole (signed 1048576
      (1048576 * (k / 2048) + 4096 * (w / 4096 % 256) + 2048 * (k % 2) + 2 * (k / 2 % 1024)))).map .jump else none
  | 115 => if w = 1048691 then some .ebreak else none
  | _ => none

/-- The instruction fits into a word. -/
def Ins.fits : Ins → Bool
  | .op _ d a b => d < 32 && a < 32 && b < 32
  | .opi o d a k => d < 32 && a < 32 && o != .sub && o != .mul &&
      if isShift o then k < 32 else k < 2048 || (size - 2048 ≤ k && k < size)
  | .lui d k => d < 32 && k % 4096 == 0 && k < size
  | .lw d a k => d < 32 && a < 32 && (k < 2048 || (size - 2048 ≤ k && k < size))
  | .sw a b k => a < 32 && b < 32 && (k < 2048 || (size - 2048 ≤ k && k < size))
  | .beq a b n => a < 32 && b < 32 && -1024 ≤ n && n < 1024
  | .jump n => -262144 ≤ n && n < 262144
  | .ebreak => true

/-- The fields of a word. -/
private theorem parts_of {w p d f a b u : Nat} (h : w = p + 128 * d + 4096 * f + 32768 * a + 1048576 * b + 33554432 * u)
    (hp : p < 128) (hd : d < 32) (hf : f < 8) (ha : a < 32) (hb : b < 32) (hu : u < 128) :
    w % 128 = p ∧ w / 128 % 32 = d ∧ w / 4096 % 8 = f ∧ w / 32768 % 32 = a ∧ w / 1048576 % 32 = b ∧ w / 33554432 = u ∧
      w / 1048576 = b + 32 * u ∧ ¬ size ≤ w := by unfold size; omega

private theorem extend_low {k : Nat} (h : k < 2048 ∨ (4294965248 ≤ k ∧ k < size)) : extend (k % 4096) = k := by
  unfold size at h
  unfold extend size
  split <;> omega

private theorem whole_four (n : Int) : whole (4 * n) = some n := by
  unfold whole
  rw [if_pos (by omega)]
  congr 1
  omega

private theorem halved {u v t : Nat} (hu : u < 2) (hv : v < 1024) :
    (u + 2 * v + 2048 * t) / 2048 = t ∧ (u + 2 * v + 2048 * t) % 2 = u ∧ (u + 2 * v + 2048 * t) / 2 % 1024 = v := by
  rw [show (u + 2 * v + 2048 * t) / 2 = v + 1024 * t by omega]
  omega

/-- The processor reads what the compiler has written. -/
theorem decode_encode {i : Ins} (h : i.fits = true) : decode (encode i) = some i := by
  cases i with
  | op o d a b =>
    simp only [Ins.fits, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨hd, ha⟩, hb⟩ := h
    obtain ⟨h₀, h₁, h₂, h₃, h₄, h₅, _, h₇⟩ := parts_of (w := encode (.op o d a b)) rfl (by decide) hd (by cases o <;> decide) ha hb
      (by cases o <;> decide)
    generalize encode (.op o d a b) = w at *
    cases o <;> simp only [fields] at h₂ h₅ <;> simp only [decode, if_neg h₇, h₀, h₁, h₂, h₃, h₄, h₅]
  | opi o d a k =>
    simp only [Ins.fits, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨hd, ha⟩, h1⟩, h2⟩, hk⟩ := h
    by_cases shift : isShift o = true
    · rw [if_pos shift] at hk
      have hk : k < 32 := by simpa using hk
      obtain ⟨h₀, h₁, h₂, h₃, h₄, h₅, _, h₇⟩ := parts_of (w := encode (.opi o d a k)) (p := 19) (f := (fields o).1) (b := k)
        (u := (fields o).2) (by simp only [encode]; rw [Nat.mod_eq_of_lt (by omega : k < 4096)]) (by decide) hd
        (by cases o <;> decide) ha hk (by cases o <;> decide)
      generalize encode (.opi o d a k) = w at *
      cases o <;> first | (exact absurd shift (by decide)) | skip
      all_goals simp only [fields] at h₂ h₅; simp only [decode, if_neg h₇, h₀, h₁, h₂, h₃, h₄, h₅, if_true]
      rfl
    · rw [if_neg shift] at hk
      have hk : k < 2048 ∨ (4294965248 ≤ k ∧ k < size) := by
        simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hk; exact hk
      have none : (fields o).2 = 0 := by cases o <;> first | rfl | contradiction | exact absurd rfl shift
      obtain ⟨h₀, h₁, h₂, h₃, _, _, h₆, h₇⟩ := parts_of (w := encode (.opi o d a k)) (p := 19) (f := (fields o).1)
        (b := k % 4096 % 32) (u := k % 4096 / 32) (by simp only [encode, none]; omega) (by decide) hd (by cases o <;> decide) ha (by omega) (by omega)
      rw [show k % 4096 % 32 + 32 * (k % 4096 / 32) = k % 4096 by omega] at h₆
      generalize encode (.opi o d a k) = w at *
      cases o <;> simp only [fields] at h₂ none <;> first | contradiction | exact absurd rfl shift |
        simp only [decode, if_neg h₇, h₀, h₁, h₂, h₃, h₆, extend_low hk]
  | lui d k =>
    simp only [Ins.fits, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
    unfold size at h
    have h₀ : (55 + 128 * d + k) % 128 = 55 := by omega
    have h₁ : (55 + 128 * d + k) / 128 % 32 = d := by omega
    have h₂ : (55 + 128 * d + k) / 4096 * 4096 = k := by omega
    simp only [encode, decode, h₀, h₁, h₂]
    rw [if_neg (by unfold size; omega)]
  | lw d a k =>
    simp only [Ins.fits, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨hd, ha⟩, hk⟩ := h
    obtain ⟨h₀, h₁, h₂, h₃, _, _, h₆, h₇⟩ := parts_of (w := encode (.lw d a k)) (p := 3) (f := 2) (b := k % 4096 % 32) (u := k % 4096 / 32)
      (by simp only [encode]; omega) (by decide) hd (by decide) ha (by omega) (by omega)
    rw [show k % 4096 % 32 + 32 * (k % 4096 / 32) = k % 4096 by omega] at h₆
    simp only [decode, if_neg h₇, h₀, h₁, h₂, h₃, h₆, extend_low hk, if_true]
  | sw a b k =>
    simp only [Ins.fits, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨ha, hb⟩, hk⟩ := h
    obtain ⟨h₀, h₁, h₂, h₃, h₄, h₅, _, h₇⟩ := parts_of (w := encode (.sw a b k)) (p := 35) (d := k % 32) (f := 2) (u := k % 4096 / 32)
      (by simp only [encode]) (by decide) (by omega) (by decide) ha hb (by omega)
    simp only [decode, if_neg h₇, h₀, h₁, h₂, h₃, h₄, h₅, if_true]
    rw [show 32 * (k % 4096 / 32) + k % 32 = k % 4096 by omega, extend_low hk]
  | beq a b n =>
    simp only [Ins.fits, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨⟨ha, hb⟩, lo⟩, hi⟩ := h
    generalize hk : (4 * n % 8192).toNat = k
    have small : k < 8192 := by omega
    obtain ⟨h₀, h₁, h₂, h₃, h₄, h₅, _, h₇⟩ := parts_of (w := encode (.beq a b n)) (p := 99) (d := k / 2048 % 2 + 2 * (k / 2 % 16)) (f := 0)
      (u := k / 32 % 64 + 64 * (k / 4096)) (by simp only [encode, hk]; rfl) (by decide) (by omega) (by decide) ha hb (by omega)
    have h₈ : (k / 32 % 64 + 64 * (k / 4096)) / 64 = k / 4096 := by omega
    have h₉ : (k / 32 % 64 + 64 * (k / 4096)) % 64 = k / 32 % 64 := by omega
    have j₀ : (k / 2048 % 2 + 2 * (k / 2 % 16)) % 2 = k / 2048 % 2 := by omega
    have j₁ : (k / 2048 % 2 + 2 * (k / 2 % 16)) / 2 = k / 2 % 16 := by omega
    have even : k % 2 = 0 := by omega
    clear h₀ h₁ h₂ h₃ h₄ h₅ h₇
    have all : 4096 * (k / 4096) + 2048 * (k / 2048 % 2) + 32 * (k / 32 % 64) + 2 * (k / 2 % 16) = k := by omega
    have back : signed 4096 k = 4 * n := by unfold signed; split <;> omega
    obtain ⟨h₀, h₁, h₂, h₃, h₄, h₅, _, h₇⟩ := parts_of (w := encode (.beq a b n)) (p := 99) (d := k / 2048 % 2 + 2 * (k / 2 % 16)) (f := 0)
      (u := k / 32 % 64 + 64 * (k / 4096)) (by simp only [encode, hk]; rfl) (by decide) (by omega) (by decide) ha hb (by omega)
    simp only [decode, if_neg h₇, h₀, h₁, h₂, h₃, h₄, h₅, h₈, h₉, j₀, j₁, all, back, whole_four, if_true]
    rfl
  | jump n =>
    simp only [Ins.fits, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨lo, hi⟩ := h
    generalize hk : (4 * n % 2097152).toNat = k
    have small : k < 2097152 := by omega
    have hw : encode (.jump n) = 111 + 4096 * (k / 4096 % 256) + 1048576 * (k / 2048 % 2 + 2 * (k / 2 % 1024) + 2048 * (k / 1048576)) := by
      simp only [encode, hk]
    generalize encode (.jump n) = w at *
    have h₀ : w % 128 = 111 := by omega
    have h₁ : w / 128 % 32 = 0 := by omega
    have h₂ : w / 4096 % 256 = k / 4096 % 256 := by omega
    have h₃ : w / 1048576 = k / 2048 % 2 + 2 * (k / 2 % 1024) + 2048 * (k / 1048576) := by omega
    have h₄ : ¬ size ≤ w := by unfold size; omega
    have parts := And.intro h₀ (And.intro h₁ (And.intro h₂ (And.intro h₃ h₄)))
    clear hw
    obtain ⟨j₀, j₁, j₂⟩ := halved (u := k / 2048 % 2) (v := k / 2 % 1024) (t := k / 1048576) (Nat.mod_lt _ (by decide))
      (Nat.mod_lt _ (by decide))
    clear h₀ h₁ h₂ h₃ h₄
    have even : k % 2 = 0 := by omega
    have all : 1048576 * (k / 1048576) + 4096 * (k / 4096 % 256) + 2048 * (k / 2048 % 2) + 2 * (k / 2 % 1024) = k := by
      rw [show k / 1048576 = k / 4096 / 256 by rw [Nat.div_div_eq_div_mul], show k / 4096 = k / 2048 / 2 by rw [Nat.div_div_eq_div_mul],
        show k / 2048 = k / 2 / 1024 by rw [Nat.div_div_eq_div_mul]]
      omega
    have back : signed 1048576 k = 4 * n := by unfold signed; split <;> omega
    obtain ⟨h₀, h₁, h₂, h₃, h₄⟩ := parts
    simp only [decode, h₀, h₁, h₂, h₃, if_neg h₄, j₀, j₁, j₂, all, back, whole_four, if_true]
    rfl
  | ebreak => rfl

/-! ## Steps -/

/-- Registers, data memory, and the number of the next instruction. -/
structure CPU where
  pc : Nat
  reg : Nat → Nat
  mem : Nat → Nat

/-- The processor before its first step, with the words of `memory` from the address zero on. -/
def boot (memory : List Nat) : CPU := ⟨0, fun _ => 0, fun a => memory.getD a 0⟩

/-- Register `x0` is always zero. -/
def CPU.get (c : CPU) (a : Nat) : Nat := if a = 0 then 0 else c.reg a

/-- The next instruction, after a result for the register `d`. -/
def CPU.put (c : CPU) (d v : Nat) : CPU := { c with pc := c.pc + 1, reg := write c.reg d v }

/-- Go to another instruction. -/
def CPU.go (c : CPU) (n : Int) : Option CPU := if 0 ≤ c.pc + n then some { c with pc := (c.pc + n).toNat } else none

/-- What an instruction does, in a memory of `room` words.  There is no result if it is a fault. -/
def Ins.act (room : Nat) (c : CPU) : Ins → Option CPU
  | .op o d a b => some (c.put d (o.eval (c.get a) (c.get b)))
  | .opi o d a k => some (c.put d (o.eval (c.get a) k))
  | .lui d k => some (c.put d k)
  | .lw d a k =>
    let i := (c.get a + k) % size
    if i % 4 = 0 ∧ i / 4 < room then some (c.put d (c.mem (i / 4))) else none
  | .sw a b k =>
    let i := (c.get a + k) % size
    if i % 4 = 0 ∧ i / 4 < room then some { c with pc := c.pc + 1, mem := write c.mem (i / 4) (c.get b) } else none
  | .beq a b n => if c.get a = c.get b then c.go n else some { c with pc := c.pc + 1 }
  | .jump n => c.go n
  | .ebreak => none

/-- The instruction that comes next. -/
def fetch (code : List Nat) (c : CPU) : Option Ins := code[c.pc]?.bind decode

/-- Run `code` until it stops, for at most `n` instructions. -/
def run (code : List Nat) (room : Nat) : Nat → CPU → Option CPU
  | 0, _ => none
  | n + 1, c => match fetch code c with
    | none => none
    | some .ebreak => some c
    | some i => (i.act room c).bind (run code room n)

end DecoderProof.Machine
