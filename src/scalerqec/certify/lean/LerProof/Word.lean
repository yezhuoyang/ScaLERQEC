import LerProof.Marks
import LerProof.Check
/-!
# Decoders as word programs

A program is a list of instructions on registers that hold 32-bit words, without branches.  Its running time is therefore
a number that does not depend on the syndrome: the total price of its instructions.  Belief propagation, relay belief
propagation and ordered statistics decoding can be written this way.

The kernel runs a program on all syndromes at once.  A register becomes a table with a lane for each syndrome, and one
instruction becomes a few operations on big numbers.  What comes out is the bit table of the decoder, from which
`LerProof.Marks` gets the logical error rate.
-/
namespace LerProof.Word
open DecoderProof
open Exact (look)

/-! ## Programs -/

/-- Instructions on 32-bit words.  The first number is the register for the result. -/
inductive Instr where
  /-- The constant `c`. -/
  | imm (d c : Nat)
  | add (d a b : Nat)
  | sub (d a b : Nat)
  | xor (d a b : Nat)
  | or (d a b : Nat)
  | and (d a b : Nat)
  /-- One if `a < b` for unsigned words, else zero. -/
  | ltu (d a b : Nat)
  /-- One if `a < b` for signed words, else zero. -/
  | lt (d a b : Nat)
  /-- Shift right by `k`, filling with zeros. -/
  | srl (d a k : Nat)
  /-- Shift right by `k`, filling with the sign. -/
  | sra (d a k : Nat)
  /-- Register `a` if register `c` is odd, else register `b`. -/
  | sel (d c a b : Nat)
deriving Repr, DecidableEq

/-- What the instruction computes from the registers, and where it goes. -/
def Instr.result (r : Nat → Nat) : Instr → Nat × Nat
  | .imm d c => (d, c % 2 ^ 32)
  | .add d a b => (d, (r a + r b) % 2 ^ 32)
  | .sub d a b => (d, (r a + 2 ^ 32 - r b) % 2 ^ 32)
  | .xor d a b => (d, r a ^^^ r b)
  | .or d a b => (d, r a ||| r b)
  | .and d a b => (d, r a &&& r b)
  | .ltu d a b => (d, if r a < r b then 1 else 0)
  | .lt d a b => (d, if r a ^^^ 2 ^ 31 < r b ^^^ 2 ^ 31 then 1 else 0)
  | .srl d a k => (d, r a >>> k)
  | .sra d a k => (d, ((r a ^^^ 2 ^ 31) >>> k + 2 ^ 32 - 2 ^ 31 >>> k) % 2 ^ 32)
  | .sel d c a b => (d, if r c % 2 = 1 then r a else r b)

/-- Run a program from the given registers. -/
def run (P : List Instr) (r : Nat → Nat) : Nat → Nat :=
  P.foldl (fun r i => fun j => if j = (i.result r).1 then (i.result r).2 else r j) r

/-- Number of RV32I instructions for one instruction if the registers live in memory: load the operands, compute, and
store the result.  A constant takes two instructions, and a selection takes five: `andi`, `neg`, `xor`, `and`, `xor`. -/
def Instr.price : Instr → Nat
  | .imm .. => 2 + 1
  | .srl .. => 1 + 1 + 1
  | .sra .. => 1 + 1 + 1
  | .sel .. => 3 + 5 + 1
  | _ => 2 + 1 + 1

/-- Running time of a program, the same for every input. -/
def time : List Instr → Nat
  | [] => 0
  | i :: P => i.price + time P

/-- The decoder that a program describes.  The program starts with the first 32 detectors of `sel`, packed into register 0,
and zero in all other registers.  Its answer is the last bit of register `out`. -/
def decoder (sel : List Nat) (P : List Instr) (out : Nat) (s : Nat) : Nat :=
  run P (fun j => if j = 0 then select sel s % 2 ^ 32 else 0) out % 2

/-! ## All syndromes at once -/

/-- Registers as tables with `2^n` lanes of 33 bits.  A register is `none` if its content is not known. -/
abbrev Regs := Tree (Option Nat)

/-- Replace entry `i`. -/
noncomputable def put {α : Type} (t : Tree α) (i : Nat) (v : α) : Tree α :=
  Tree.rec .leaf (fun l k a r l' r' => cond (Nat.beq i k) (.node l k v r) (cond (Nat.blt i k) (.node l' k a r) (.node l k a r'))) t

/-- Continue with the content of register `i`. -/
noncomputable def read (t : Regs) (i : Nat) (k : Nat → Bool) : Bool := Option.rec false k (t.get i)

/-- Constants for `2^n` lanes: `one` has a one in each lane. -/
structure Lanes where
  one : Nat

namespace Lanes
variable (L : Lanes)

/-- The spare bit of each lane, and all other bits. -/
def guard : Nat := Nat.shiftLeft L.one 32
def words : Nat := Nat.mul L.one 4294967295

def plus (a b : Nat) : Nat := Nat.land (Nat.add a b) L.words
def minus (a b : Nat) : Nat := Nat.land (Nat.sub (Nat.lor a L.guard) b) L.words
def less (a b : Nat) : Nat :=
  Nat.shiftRight (Nat.land (Nat.sub (Nat.sub (Nat.lor b L.guard) a) L.one) L.guard) 32
/-- Exchange the order of negative and nonnegative words. -/
def turn (a : Nat) : Nat := Nat.xor a (Nat.shiftLeft L.one 31)
def down (a k : Nat) : Nat := Nat.land (Nat.shiftRight a k) (Nat.mul L.one (Nat.sub (Nat.pow 2 (Nat.sub 32 k)) 1))
def choose (c a b : Nat) : Nat := Nat.xor b (Nat.land (Nat.xor a b) (Nat.mul (Nat.land c L.one) 4294967295))

/-- One instruction on tables.  The comparison with zero makes the kernel evaluate the result at once. -/
noncomputable def step (i : Instr) (t : Regs) (k : Regs → Bool) : Bool :=
  let store (d v : Nat) : Bool := cond (Nat.ble 0 v) (k (put t d (some v))) false
  let two (d a b : Nat) (f : Nat → Nat → Nat) : Bool := read t a fun x => read t b fun y => store d (f x y)
  Instr.rec
    (fun d c => cond (Nat.blt c 4294967296) (store d (Nat.mul L.one c)) false)
    (fun d a b => two d a b L.plus)
    (fun d a b => two d a b L.minus)
    (fun d a b => two d a b Nat.xor)
    (fun d a b => two d a b Nat.lor)
    (fun d a b => two d a b Nat.land)
    (fun d a b => two d a b L.less)
    (fun d a b => two d a b fun x y => L.less (L.turn x) (L.turn y))
    (fun d a c => read t a fun x => cond (Nat.ble c 32) (store d (L.down x c)) false)
    (fun d a c => read t a fun x => cond (Nat.ble c 31)
      (store d (L.minus (L.down (L.turn x) c) (Nat.shiftLeft L.one (Nat.sub 31 c)))) false)
    (fun d c a b => read t c fun z => two d a b (L.choose z)) i

noncomputable def steps (P : List Instr) : Regs → (Regs → Bool) → Bool :=
  List.rec (fun t k => k t) (fun i _ ih t k => L.step i t fun t => ih t k) P

end Lanes

/-- The registers `t` agree with what is claimed about them in `claim`, where `none` claims nothing. -/
noncomputable def agrees (t claim : Regs) : Bool :=
  claim.all fun i v => Option.rec true (fun v => read t i fun x => Nat.beq x v) v

/-- One stage of a run on all syndromes, and its price. -/
noncomputable def stageOk (L : Lanes) (P : List Instr) (t t' : Regs) (c : Nat) : Bool :=
  Nat.beq (time P) c && L.steps P t fun u => agrees u t'

/-- A run of the whole program on all syndromes, stage by stage. -/
inductive Runs (L : Lanes) : List Instr → Regs → Regs → Nat → Prop
  | done {t : Regs} : Runs L [] t t 0
  | more {P Q : List Instr} {t u v : Regs} {c d : Nat} (h : stageOk L P t u c = true) (rest : Runs L Q u v d) :
      Runs L (P ++ Q) t v (Nat.add c d)

/-- Lane `x` holds the number `x`, for `x < 2^n`. -/
def ramp : Nat → Nat
  | 0 => 0
  | n + 1 => Nat.add (ramp n) (Nat.shiftLeft (Nat.add (ramp n) (rep 33 (Nat.pow 2 n) n)) (Nat.mul 33 (Nat.pow 2 n)))

/-- The registers `0 … count-1` at the start: register 0 holds the syndrome, the others are zero or unknown. -/
noncomputable def startOk (n count : Nat) (L : Lanes) (t : Regs) : Bool :=
  Nat.ble n 32 && Nat.blt 0 count && Nat.beq L.one (rep 33 1 n) && t.fills 0 count
    && t.all fun i v => Option.rec true (fun v => Nat.beq v (cond (Nat.beq i 0) (ramp n) 0)) v

/-- The table `T` holds the last bits of register `out`. -/
noncomputable def answerOk (n : Nat) (L : Lanes) (t : Regs) (out T : Nat) : Bool :=
  Nat.blt T (Nat.pow 2 (Nat.pow 2 n)) && read t out fun v => Nat.beq (Nat.land v L.one) (Vec.widen 33 n T)

/-! ## Registers -/

/-- Replacing an entry at a node. -/
private theorem put_node {α : Type} (l r : Tree α) (k : Nat) (a : α) (i : Nat) (v : α) : put (.node l k a r) i v =
    if i = k then .node l k v r else if i < k then .node (put l i v) k a r else .node l k a (put r i v) := by
  show cond (Nat.beq i k) (Tree.node l k v r)
    (cond (Nat.blt i k) (Tree.node (put l i v) k a r) (Tree.node l k a (put r i v))) = _
  simp only [Bool.cond_eq_ite, Nat.beq_eq, Nat.blt_eq]

/-- Storing `v` in register `i` changes no other register.  The tree need not be sorted. -/
private theorem get_put {t : Regs} {i j v w : Nat} (h : (put t i (some v)).get j = some w) :
    if j = i then w = v else t.get j = some w := by
  induction t with
  | leaf => cases h
  | node l k a r il ir => grind [put_node, Tree.get_node]

/-- A test of all entries, for a known register. -/
private theorem all_known {t : Regs} {p : Nat → Option Nat → Bool} (h : t.all p = true) {i v : Nat}
    (hv : t.get i = some v) : p i (some v) = true := by
  induction t with
  | leaf => cases hv
  | node l k a r il ir => grind [Tree.all_node, Tree.get_node]

/-- Only known registers can be read. -/
private theorem read_sound {t : Regs} {i : Nat} {k : Nat → Bool} (h : read t i k = true) :
    ∃ v, t.get i = some v ∧ k v = true := by
  rw [read] at h
  cases e : t.get i with
  | none => rw [e] at h; cases h
  | some v => rw [e] at h; exact ⟨v, rfl, h⟩

/-- A test that has to be passed before the rest is evaluated. -/
private theorem cond_sound {b c : Bool} (h : cond b c false = true) : b = true ∧ c = true := by
  cases b with
  | false => cases h
  | true => exact ⟨rfl, h⟩

/-! ## Tables of words -/

/-- Exclusive or acts on each lane. -/
private theorem lane_xor (k x y j : Nat) : lane k (x ^^^ y) j = lane k x j ^^^ lane k y j := by
  simp only [lane, Nat.shiftRight_xor_distrib, Nat.xor_mod_two_pow]

/-- After a shift, the low bits of a lane are the high bits that it had before. -/
private theorem lane_shift {k c : Nat} (hc : c ≤ k) (v x : Nat) :
    lane k (v >>> c) x % 2 ^ (k - c) = lane k v x >>> c := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, testBit_lane, testBit_lane, Nat.testBit_shiftRight,
    Nat.add_left_comm c]
  by_cases hi : c + i < k
  · simp [hi, show i < k by omega, show i < k - c by omega]
  · simp [hi, show ¬ i < k - c by omega]

/-- The lanes of `v` are the words `f 0 … f (N-1)`. -/
private structure Words (N v : Nat) (f : Nat → Nat) : Prop where
  lanes (x : Nat) : lane 33 v x = if x < N then f x else 0
  small (x : Nat) : x < N → f x < 2 ^ 32

section
variable {N a b z : Nat} {f g q : Nat → Nat}

/-- The spare bits of a table of words are clear. -/
private theorem Words.lt (ha : Words N a f) (x : Nat) : lane 33 a x < 2 ^ 32 := by
  rw [ha.lanes]; split
  · exact ha.small x ‹_›
  · decide

/-- Exclusive or of two tables. -/
private theorem Words.xor (ha : Words N a f) (hb : Words N b g) : Words N (a ^^^ b) fun x => f x ^^^ g x :=
  ⟨fun x => by rw [lane_xor, ha.lanes, hb.lanes]; split <;> rfl,
    fun x hx => Nat.xor_lt_two_pow (ha.small x hx) (hb.small x hx)⟩

/-- Bitwise or of two tables. -/
private theorem Words.or (ha : Words N a f) (hb : Words N b g) : Words N (a ||| b) fun x => f x ||| g x :=
  ⟨fun x => by rw [lane_or, ha.lanes, hb.lanes]; split <;> rfl,
    fun x hx => Nat.or_lt_two_pow (ha.small x hx) (hb.small x hx)⟩

/-- Bitwise and of two tables. -/
private theorem Words.and (ha : Words N a f) (hb : Words N b g) : Words N (a &&& b) fun x => f x &&& g x :=
  ⟨fun x => by rw [lane_and, ha.lanes, hb.lanes]; split <;> rfl, fun x hx => Nat.and_lt_two_pow _ (hb.small x hx)⟩

variable {L : Lanes} (hL : L.one = fill 33 1 N)
include hL

/-- The same number in each lane. -/
private theorem lane_const {c : Nat} (hc : c < 2 ^ 33) (x : Nat) : lane 33 (L.one * c) x = if x < N then c else 0 := by
  have one := lane_fill (by decide : 1 < 2 ^ 33) N
  rw [hL, Nat.mul_comm, lane_mul fun j => by rw [one]; split <;> omega, one]
  split <;> simp

/-- A mask that keeps the last `m` bits of each lane. -/
private theorem lane_mask {m : Nat} (hm : m ≤ 33) (v x : Nat) :
    lane 33 (v &&& L.one * (2 ^ m - 1)) x = if x < N then lane 33 v x % 2 ^ m else 0 := by
  have := Nat.pow_le_pow_right Nat.zero_lt_two hm
  have := Nat.two_pow_pos m
  rw [lane_and, lane_const hL (by omega)]
  split
  · exact Nat.and_two_pow_sub_one_eq_mod _ m
  · exact Nat.and_zero _

/-- The last bit of each word. -/
private theorem Words.last (ha : Words N a f) (x : Nat) : lane 33 (a &&& L.one) x = if x < N then f x % 2 else 0 := by
  have := lane_mask hL (m := 1) (by decide) a x
  rw [show 2 ^ 1 - 1 = 1 from rfl, Nat.mul_one, ha.lanes] at this
  rw [this]; split <;> rfl

/-- With the spare bits of `a` set, a difference borrows from no lane. -/
private theorem Words.diff (ha : Words N a f) (hb : Words N b g) (x : Nat) :
    lane 33 ((a ||| L.guard) - b) x = if x < N then f x + 2 ^ 32 - g x else 0 := by
  have top (j : Nat) : lane 33 (a ||| L.guard) j = if j < N then f j + 2 ^ 32 else 0 := by
    show lane 33 (a ||| L.one <<< 32) j = _
    rw [lane_or, Nat.shiftLeft_eq, lane_const hL (by decide), ha.lanes]
    split
    · exact Nat.or_two_pow_eq_add_of_lt (ha.small j ‹_›)
    · rfl
  rw [lane_sub fun j => ?_, top, hb.lanes]
  · split <;> rfl
  · rw [top, hb.lanes]; split
    · have := hb.small j ‹_›; omega
    · exact Nat.le_refl 0

/-- A constant. -/
private theorem Words.const {c : Nat} (hc : c < 2 ^ 32) : Words N (L.one * c) fun _ => c % 2 ^ 32 :=
  ⟨fun x => by rw [lane_const hL (by omega), Nat.mod_eq_of_lt hc], fun _ _ => Nat.mod_lt _ (by decide)⟩

/-- Addition: the mask removes the carries. -/
private theorem Words.plus (ha : Words N a f) (hb : Words N b g) :
    Words N (L.plus a b) fun x => (f x + g x) % 2 ^ 32 := by
  refine ⟨fun x => ?_, fun x _ => Nat.mod_lt _ (by decide)⟩
  have sum := lane_add (k := 33) (x := a) (y := b) fun j => by have := ha.lt j; have := hb.lt j; omega
  show lane 33 ((a + b) &&& L.one * (2 ^ 32 - 1)) x = _
  rw [lane_mask hL (by decide), sum, ha.lanes, hb.lanes]; split <;> rfl

/-- Subtraction: the mask removes what is left of the spare bits. -/
private theorem Words.minus (ha : Words N a f) (hb : Words N b g) :
    Words N (L.minus a b) fun x => (f x + 2 ^ 32 - g x) % 2 ^ 32 := by
  refine ⟨fun x => ?_, fun x _ => Nat.mod_lt _ (by decide)⟩
  show lane 33 (((a ||| L.guard) - b) &&& L.one * (2 ^ 32 - 1)) x = _
  rw [lane_mask hL (by decide), ha.diff hL hb]; split <;> rfl

/-- Comparison: the spare bit of `b + 2^32 - a - 1` is set where `a < b`. -/
private theorem Words.less (ha : Words N a f) (hb : Words N b g) :
    Words N (L.less a b) fun x => if f x < g x then 1 else 0 := by
  refine ⟨fun x => ?_, fun x _ => by split <;> decide⟩
  have one := lane_const hL (c := 1) (by decide)
  rw [Nat.mul_one] at one
  have diff := lane_sub (k := 33) (x := (b ||| L.guard) - a) (y := L.one) fun j => by
    rw [hb.diff hL ha, one]; split
    · have := ha.small j ‹_›; omega
    · exact Nat.le_refl 0
  have e : L.less a b = ((b ||| L.guard) - a - L.one) >>> 32 &&& L.one * (2 ^ (33 - 32) - 1) := by
    show (((b ||| L.guard) - a - L.one) &&& L.one <<< 32) >>> 32 = _
    rw [Nat.shiftRight_and_distrib, Nat.shiftLeft_shiftRight, show 2 ^ (33 - 32) - 1 = 1 from rfl, Nat.mul_one]
  rw [e, lane_mask hL (by decide), lane_shift (by decide), diff, hb.diff hL ha, one]
  split
  · have := ha.small x ‹_›; have := hb.small x ‹_›
    rw [Nat.shiftRight_eq_div_pow]; split <;> omega
  · rfl

/-- All sign bits are flipped. -/
private theorem Words.turn (ha : Words N a f) : Words N (L.turn a) fun x => f x ^^^ 2 ^ 31 := by
  refine ⟨fun x => ?_, fun x hx => Nat.xor_lt_two_pow (ha.small x hx) (by decide)⟩
  show lane 33 (a ^^^ L.one <<< 31) x = _
  rw [lane_xor, Nat.shiftLeft_eq, lane_const hL (by decide), ha.lanes]; split <;> rfl

/-- Shift to the right: the mask removes what came in from the next lane. -/
private theorem Words.down {c : Nat} (hc : c ≤ 32) (ha : Words N a f) : Words N (L.down a c) fun x => f x >>> c := by
  refine ⟨fun x => ?_, fun x hx => Nat.lt_of_le_of_lt (Nat.shiftRight_le _ _) (ha.small x hx)⟩
  show lane 33 (a >>> c &&& L.one * (2 ^ (32 - c) - 1)) x = _
  rw [lane_mask hL (by omega), ← Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (by omega : 32 - c ≤ 33 - c)),
    lane_shift (by omega), ha.lanes]
  split
  · rw [Nat.shiftRight_eq_div_pow]
    refine Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul ?_)
    rw [← Nat.pow_add, Nat.add_sub_cancel' hc]; exact ha.small x ‹_›
  · rfl

/-- The sign bit after a shift, in each lane. -/
private theorem Words.sign {c : Nat} (hc : c ≤ 31) : Words N (L.one <<< (31 - c)) fun _ => 2 ^ 31 >>> c := by
  have lt : 2 ^ (31 - c) < 2 ^ 32 := Nat.pow_lt_pow_right (by decide) (by omega)
  rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.pow_div hc Nat.two_pos]
  exact ⟨lane_const hL (by omega), fun _ _ => lt⟩

/-- Selection: the mask is full where `z` is odd, and empty elsewhere. -/
private theorem Words.choose (hz : Words N z q) (ha : Words N a f) (hb : Words N b g) :
    Words N (L.choose z a b) fun x => if q x % 2 = 1 then f x else g x := by
  have hc := ha.xor hb
  have odd := hz.last hL
  refine ⟨fun x => ?_, fun x hx => ?_⟩
  · show lane 33 (b ^^^ (a ^^^ b) &&& (z &&& L.one) * (2 ^ 32 - 1)) x = _
    rw [lane_xor, lane_and, Nat.mul_comm, lane_mul fun j => by rw [odd]; split <;> omega, odd, hc.lanes, hb.lanes]
    split
    · rcases Nat.mod_two_eq_zero_or_one (q x) with e | e
      · simp [e]
      · rw [e, if_pos rfl, Nat.mul_one, Nat.and_two_pow_sub_one_of_lt_two_pow (hc.small x ‹_›), Nat.xor_comm (f x),
          ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    · rfl
  · split
    · exact ha.small x hx
    · exact hb.small x hx

end

/-! ## Instructions -/

/-- What the tables `t` say is true: register `i` holds the word `r x i` for the syndrome `x`. -/
private def Holds (N : Nat) (t : Regs) (r : Nat → Nat → Nat) : Prop :=
  ∀ i v, t.get i = some v → Words N v fun x => r x i

section
variable {N : Nat} {t : Regs} {r : Nat → Nat → Nat} (ht : Holds N t r)
include ht

/-- Store a result. -/
private theorem Holds.store {d v : Nat} {f : Nat → Nat} (hv : Words N v f) :
    Holds N (put t d (some v)) fun x j => if j = d then f x else r x j := by
  intro j w hw
  have hw := get_put hw
  by_cases e : j = d
  · simp only [if_pos e] at hw ⊢; rwa [hw]
  · simp only [if_neg e] at hw ⊢; exact ht j w hw

/-- Read two registers and store a result. -/
private theorem Holds.two {d a b : Nat} {op : Nat → Nat → Nat} {k : Regs → Bool}
    (h : (read t a fun x => read t b fun y => cond (Nat.ble 0 (op x y)) (k (put t d (some (op x y)))) false) = true) :
    ∃ v w, Words N v (fun x => r x a) ∧ Words N w (fun x => r x b) ∧ k (put t d (some (op v w))) = true := by
  obtain ⟨v, hv, h⟩ := read_sound h
  obtain ⟨w, hw, h⟩ := read_sound h
  exact ⟨v, w, ht a v hv, ht b w hw, (cond_sound h).2⟩

/-- One instruction. -/
private theorem Holds.step {L : Lanes} (hL : L.one = fill 33 1 N) {i : Instr} {k : Regs → Bool}
    (h : L.step i t k = true) :
    ∃ u, k u = true ∧ Holds N u fun x j => if j = (i.result (r x)).1 then (i.result (r x)).2 else r x j := by
  cases i with
  | imm d c =>
    obtain ⟨hc, h⟩ := cond_sound h
    exact ⟨_, (cond_sound h).2, ht.store (.const hL (Nat.le_of_ble_eq_true hc))⟩
  | add d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store (hv.plus hL hw)⟩
  | sub d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store (hv.minus hL hw)⟩
  | xor d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store (hv.xor hw)⟩
  | or d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store (hv.or hw)⟩
  | and d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store (hv.and hw)⟩
  | ltu d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store (hv.less hL hw)⟩
  | lt d a b => obtain ⟨v, w, hv, hw, h⟩ := ht.two h; exact ⟨_, h, ht.store ((hv.turn hL).less hL (hw.turn hL))⟩
  | srl d a c =>
    obtain ⟨v, hv, h⟩ := read_sound h
    obtain ⟨hc, h⟩ := cond_sound h
    exact ⟨_, (cond_sound h).2, ht.store ((ht a v hv).down hL (Nat.le_of_ble_eq_true hc))⟩
  | sra d a c =>
    obtain ⟨v, hv, h⟩ := read_sound h
    obtain ⟨hc, h⟩ := cond_sound h
    have hc : c ≤ 31 := Nat.le_of_ble_eq_true hc
    have high := ((ht a v hv).turn hL).down hL (Nat.le_succ_of_le hc)
    exact ⟨_, (cond_sound h).2, ht.store (high.minus hL (.sign hL hc))⟩
  | sel d c a b =>
    obtain ⟨z, hz, h⟩ := read_sound h
    obtain ⟨v, w, hv, hw, h⟩ := ht.two h
    exact ⟨_, h, ht.store ((ht c z hz).choose hL hv hw)⟩

end

/-! ## Runs -/

/-- The first part of a program, then the rest. -/
private theorem run_append (P Q : List Instr) (r : Nat → Nat) : run (P ++ Q) r = run Q (run P r) := List.foldl_append

/-- Running times add up. -/
private theorem time_append (P Q : List Instr) : time (P ++ Q) = time P + time Q := by
  induction P with
  | nil => rw [List.nil_append, time, Nat.zero_add]
  | cons i P ih => rw [List.cons_append, time, time, ih, Nat.add_assoc]

section
variable {N : Nat} {t u : Regs} {r : Nat → Nat → Nat} {L : Lanes}

/-- What is claimed after a stage is true. -/
private theorem Holds.agrees (ht : Holds N t r) (h : agrees t u = true) : Holds N u r := by
  intro i v hv
  obtain ⟨w, hw, e⟩ := read_sound (all_known h hv)
  exact Nat.eq_of_beq_eq_true e ▸ ht i w hw

/-- The instructions of a stage. -/
private theorem Holds.steps (hL : L.one = fill 33 1 N) (ht : Holds N t r) {P : List Instr} {k : Regs → Bool}
    (h : L.steps P t k = true) : ∃ u, k u = true ∧ Holds N u fun x => run P (r x) := by
  induction P generalizing t r with
  | nil => exact ⟨t, h, ht⟩
  | cons i P ih =>
    obtain ⟨u, h, ht⟩ := ht.step hL (k := fun t => L.steps P t k) h
    exact ih ht h

/-- All stages. -/
private theorem Runs.holds (hL : L.one = fill 33 1 N) {P : List Instr} {c : Nat} (h : Runs L P t u c)
    (ht : Holds N t r) : Holds N u (fun x => run P (r x)) ∧ time P = c := by
  induction h generalizing r with
  | done => exact ⟨ht, rfl⟩
  | more h _ ih =>
    simp only [stageOk, Bool.and_eq_true, Nat.beq_eq] at h
    obtain ⟨w, hw, ht⟩ := ht.steps hL h.2
    obtain ⟨hv, e⟩ := ih (ht.agrees hw)
    exact ⟨by simpa only [run_append] using hv, by rw [time_append, h.1, e]; rfl⟩

end

/-! ## Start and end -/

/-- Lane `x` of the ramp is `x`. -/
private theorem lane_ramp {n : Nat} (hn : n ≤ 32) (x : Nat) : lane 33 (ramp n) x = if x < 2 ^ n then x else 0 := by
  induction n generalizing x with
  | zero => rw [ramp, lane, Nat.zero_shiftRight, Nat.zero_mod]; split <;> omega
  | succ n ih =>
    have ih := ih (Nat.le_of_succ_le hn)
    have le := Nat.pow_le_pow_right Nat.zero_lt_two hn
    rw [Nat.pow_succ] at le
    have const := lane_fill (show 2 ^ n < 2 ^ 33 by omega) (2 ^ n)
    have high (j : Nat) : lane 33 (ramp n + fill 33 (2 ^ n) (2 ^ n)) j = if j < 2 ^ n then j + 2 ^ n else 0 := by
      rw [lane_add fun j => by rw [ih, const]; split <;> omega, ih, const]; split <;> rfl
    show lane 33 (ramp n + (ramp n + rep 33 (2 ^ n) n) <<< (33 * 2 ^ n)) x = _
    rw [rep_eq, Nat.pow_succ, lane_add fun j => by rw [ih, lane_shiftLeft, high]; grind, ih, lane_shiftLeft, high]
    grind

/-- What is known at the start: register 0 holds the syndrome, and the others are zero. -/
private theorem Holds.start {n count : Nat} {L : Lanes} {t : Regs} (h : startOk n count L t = true) :
    L.one = fill 33 1 (2 ^ n) ∧ Holds (2 ^ n) t fun x i => if i = 0 then x else 0 := by
  simp only [startOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨hn, _⟩, one⟩, _⟩, regs⟩ := h
  refine ⟨one.trans (rep_eq ..), fun i v hv => ?_⟩
  cases i with
  | zero =>
    rw [show v = ramp n from Nat.eq_of_beq_eq_true (all_known regs hv)]
    exact ⟨lane_ramp hn, fun x hx => Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right Nat.zero_lt_two hn)⟩
  | succ i =>
    rw [show v = 0 from Nat.eq_of_beq_eq_true (all_known regs hv)]
    exact ⟨fun x => by simp [lane], fun x _ => by simp⟩

/-- The last bits of register `out` are the bits of `T`. -/
private theorem Holds.answer {n : Nat} {L : Lanes} (hL : L.one = fill 33 1 (2 ^ n)) {t : Regs} {r : Nat → Nat → Nat}
    (ht : Holds (2 ^ n) t r) {out T : Nat} (h : answerOk n L t out T = true) {x : Nat} (hx : x < 2 ^ n) :
    r x out % 2 = T >>> x % 2 := by
  simp only [answerOk, Bool.and_eq_true, Nat.blt_eq] at h
  obtain ⟨v, hv, e⟩ := read_sound h.2
  have last := (ht out v hv).last hL x
  rw [show v &&& L.one = Vec.widen 33 n T from Nat.eq_of_beq_eq_true e, (Vec.lane_widen (by decide) h.1).2 x hx,
    if_pos hx] at last
  rw [← last, Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]
  cases T.testBit x <;> rfl

/-- The program is the table decoder `T`, and its running time is `c`. -/
theorem Runs.sound {n count : Nat} {L : Lanes} {P : List Instr} {t u : Regs} {c out T : Nat} (hs : startOk n count L t = true)
    (h : Runs L P t u c) (ha : answerOk n L u out T = true) {sel : List Nat} (hn : sel.length = n) :
    decoder sel P out = look sel T ∧ time P = c := by
  obtain ⟨hL, start⟩ := Holds.start hs
  obtain ⟨ht, e⟩ := h.holds hL start
  have few : n ≤ 32 := by simp only [startOk, Bool.and_eq_true, Nat.ble_eq] at hs; exact hs.1.1.1.1
  refine ⟨funext fun s => ?_, e⟩
  have lt : select sel s < 2 ^ n := hn ▸ select_lt sel s
  rw [decoder, Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le lt (Nat.pow_le_pow_right Nat.zero_lt_two few))]
  exact ht.answer hL ha lt

end LerProof.Word
