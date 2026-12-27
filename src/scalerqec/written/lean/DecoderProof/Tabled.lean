import DecoderProof.Paced
import DecoderProof.Quick
import DecoderProof.Graph
/-!
# A program as the decoder of a circuit

A decoder is a program in DecoderIR and the tables that it finds in its memory: the errors of the circuit, for example.  The syndrome
comes after the tables.  `Tabled` is such a pair, and `Tabled.decoder` is the function that it computes.  For every syndrome it has an
answer or none.

* `Tabled.runs`: the machine code stops with this answer, or without one.
* `Tabled.in_time`: how many instructions it takes at most.
* `Tabled.answers`: the kernel can compute answers.  So a table of them can be proved (`Tabled.table`), and that few errors are always
  corrected (`Tabled.corrects_of`).
-/
namespace DecoderProof.IR

/-- A program, the addresses for `Stmt.sandbox`, the memory before the syndrome, and the number of detectors. -/
structure Tabled where
  program : Stmt
  low : Nat
  turns : Nat
  total : Nat
  tables : List Nat
  detectors : Nat

namespace Tabled

/-- The program with its checks. -/
def whole (L : Tabled) : Stmt := L.program.sandbox L.low L.turns L.total

/-- The words of a syndrome. -/
def split (n s : Nat) : List Nat := (List.range ((n + 31) / 32)).map fun k => s / 2 ^ (32 * k) % IR.size

/-- The memory for a syndrome. -/
def image (L : Tabled) (s : Nat) : List Nat := L.tables ++ split L.detectors s

/-- **The decoder.** -/
def decoder (L : Tabled) (s : Nat) : Option Nat := L.whole.answer L.turns (L.image s)

/-- The program leaves the variables of its checks alone, and the compiler can translate it. -/
def sound (L : Tabled) : Bool :=
  L.program.spares 21 && L.program.spares 22 && L.whole.fits && L.turns < L.low && L.total < L.low && L.turns < 512

/-- The tables are words, and one of them is the size of the memory. -/
def sized (L : Tabled) : Bool :=
  let n := L.tables.length + (L.detectors + 31) / 32
  L.low ≤ L.tables.length && n ≤ 1073741824 && L.tables.all (· < IR.size) && L.tables.getD L.total 0 == n

variable {L : Tabled}

private theorem split_length (n s : Nat) : (split n s).length = (n + 31) / 32 := by simp [split]

private theorem image_length (s : Nat) : (L.image s).length = L.tables.length + (L.detectors + 31) / 32 := by
  rw [image, List.length_append, split_length]

private theorem image_getD {k : Nat} (h : k < L.tables.length) (s : Nat) : (L.image s).getD k 0 = L.tables.getD k 0 := by
  simp only [image, List.getD_eq_getElem?_getD, List.getElem?_append_left h]

/-- What the two checks say about the memory. -/
structure Good (L : Tabled) (s : Nat) : Prop where
  spares : (L.program.spares 21 && L.program.spares 22) = true
  fits : L.whole.fits = true
  size : (L.image s).getD L.total 0 = (L.image s).length
  words : (L.image s).all (· < IR.size) = true
  turns : (L.image s).getD L.turns 0 = L.tables.getD L.turns 0
  few : L.tables.getD L.turns 0 < IR.size
  big : (L.image s).length ≤ 1073741824
  enough : L.low ≤ (L.image s).length
  one : L.turns < (L.image s).length
  two : L.total < (L.image s).length
  near : L.turns < 512

theorem good (h : L.sound = true) (t : L.sized = true) (s : Nat) : Good L s := by
  simp only [sound, sized, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h t
  obtain ⟨⟨⟨⟨⟨a, b⟩, fits⟩, one⟩, two⟩, near⟩ := h
  obtain ⟨⟨⟨long, big⟩, words⟩, size⟩ := t
  have length := image_length (L := L) s
  refine ⟨by rw [a, b]; rfl, fits, by rw [image_getD (by omega), size, length], ?_, image_getD (by omega) s, ?_, by omega, by omega,
    by omega, by omega, near⟩
  · rw [image, List.all_append, words, Bool.true_and, split, List.all_map, List.all_eq_true]
    exact fun k _ => decide_eq_true (Nat.mod_lt _ (by decide))
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]
    exact of_decide_eq_true (List.all_eq_true.1 words _ (List.getElem_mem _))

/-- **The machine code is the decoder**, for every syndrome: it stops, and it has the same answer in `x24`, and a one in `x1`, or a
zero there if there is no answer. -/
theorem runs (h : L.sound = true) (t : L.sized = true) (s : Nat) :
    ∃ k c, Machine.run L.whole.words (L.image s).length k (Machine.boot (L.image s)) = some c ∧
      (c.reg 1 = 1 ∧ L.decoder s = some (c.reg 24) ∨ c.reg 1 = 0 ∧ L.decoder s = none) := by
  have g := good h t s
  exact sandbox_runs g.spares g.fits g.size (g.turns ▸ g.few) g.big g.enough g.one g.two

/-- **The machine code is the decoder, and it stops in time**: after at most `K` instructions for each turn that its loops may take,
and as many others as the paces `w` say. -/
theorem in_time (h : L.sound = true) (t : L.sized = true) (w : Paces) (K : Nat) (paced : w.paced K (L.whole.instructions.drop 1) 1 = true)
    (free : (w.at 1).2 = false) {most : Nat} (same : K * L.tables.getD L.turns 0 + (w.at 1).1 + 1 = most) (s : Nat) :
    ∃ c, Machine.run L.whole.words (L.image s).length most (Machine.boot (L.image s)) = some c ∧
      (c.reg 1 = 1 ∧ L.decoder s = some (c.reg 24) ∨ c.reg 1 = 0 ∧ L.decoder s = none) := by
  subst same
  have g := good h t s
  have := sandbox_in_time g.spares g.fits w K g.near paced free g.size (g.turns ▸ g.few) g.big g.enough g.one g.two
  rwa [g.turns] at this

/-! ## Answers by the kernel -/

private theorem pack_append (l l' : List Nat) : pack (l ++ l') = pack l + pack l' * 2 ^ (32 * l.length) := by
  induction l with
  | nil => simp [pack]
  | cons w l ih =>
    rw [List.cons_append]
    show w + 4294967296 * pack (l ++ l') = w + 4294967296 * pack l + _
    rw [ih, List.length_cons, Nat.mul_add, Nat.mul_add, Nat.pow_add, Nat.add_assoc]
    congr 2
    rw [show (2 : Nat) ^ (32 * 1) = 4294967296 by decide]; ac_rfl

private theorem pack_split (n s : Nat) (h : s < 2 ^ n) : pack (split n s) = s := by
  have all : ∀ m s, s < 2 ^ (32 * m) → pack ((List.range m).map fun k => s / 2 ^ (32 * k) % IR.size) = s := by
    intro m
    induction m with
    | zero => intro s h; simp only [Nat.mul_zero, Nat.pow_zero, Nat.lt_one_iff] at h; subst h; rfl
    | succ m ih =>
      intro s h
      rw [List.range_succ_eq_map, List.map_cons, List.map_map]
      show s / 2 ^ (32 * 0) % IR.size + 4294967296 * pack _ = s
      have rest : ((fun k => s / 2 ^ (32 * k) % IR.size) ∘ Nat.succ) = fun k => s / 4294967296 / 2 ^ (32 * k) % IR.size := by
        funext k
        show s / 2 ^ (32 * (k + 1)) % _ = _
        rw [Nat.div_div_eq_div_mul, show 32 * (k + 1) = 32 + 32 * k by omega, Nat.pow_add]
      rw [rest, ih _ (by rw [show 32 * (m + 1) = 32 * m + 32 by omega, Nat.pow_add] at h; exact Nat.div_lt_of_lt_mul (by omega))]
      simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one, IR.size]
      omega
  exact all _ s (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) (by omega)))

/-- What the number from `Quick.answer` means: `2^32` is no answer. -/
def reading (a : Nat) : Option Nat := if a = IR.size then none else some a

/-- For all pairs of a syndrome and a number in `l`, the program gives this number.  `B` is the number for the tables, and the syndrome
begins at the bit `K` of the memory. -/
noncomputable def _root_.DecoderProof.IR.Quick.gives (q : Quick) (turns B K : Nat) (l : List (Nat × Nat)) : Bool :=
  @List.rec _ (fun _ => Bool) true (fun r _ rest =>
    @Bool.rec (fun _ => Bool) false rest (Nat.beq (q.answer turns (Nat.add B (Nat.shiftLeft r.1 K))) r.2)) l

private theorem gives_sound {q : Quick} {turns B K : Nat} : ∀ {l : List (Nat × Nat)}, q.gives turns B K l = true →
    ∀ r ∈ l, q.answer turns (B + r.1 <<< K) = r.2
  | [], _, _, h => by cases h
  | x :: l, g, r, h => by
    have step : q.gives turns B K (x :: l) =
      @Bool.rec (fun _ => Bool) false (q.gives turns B K l) (Nat.beq (q.answer turns (B + x.1 <<< K)) x.2) := rfl
    rw [step] at g
    cases e : Nat.beq (q.answer turns (B + x.1 <<< K)) x.2 with
    | false => rw [e] at g; cases g
    | true =>
      rw [e] at g
      rcases List.mem_cons.1 h with rfl | h
      · exact Nat.eq_of_beq_eq_true e
      · exact gives_sound g r h

/-- **Answers that the kernel has computed** are those of the decoder. -/
theorem answers (h : L.sound = true) (t : L.sized = true) {q : Quick} (same : L.whole.quick = q) {B K : Nat}
    (base : Nat.beq (Nat.shiftLeft (pack L.tables) 64) B = true) (place : Nat.beq (64 + 32 * L.tables.length) K = true)
    {l : List (Nat × Nat)} (small : l.all (fun r => Nat.blt r.1 (2 ^ L.detectors)) = true) (right : q.gives L.turns B K l = true) :
    ∀ r ∈ l, L.decoder r.1 = reading r.2 := by
  intro r hr
  have g := good h t r.1
  have small : r.1 < 2 ^ L.detectors := Nat.le_of_ble_eq_true (List.all_eq_true.1 small r hr)
  have eq := gives_sound right r hr
  have memory : Nat.shiftLeft (pack (L.image r.1)) 64 = B + r.1 <<< K := by
    rw [← Nat.eq_of_beq_eq_true base, ← Nat.eq_of_beq_eq_true place, image, pack_append, pack_split _ _ small]
    show (pack L.tables + r.1 * 2 ^ (32 * L.tables.length)) <<< 64 = pack L.tables <<< 64 + r.1 <<< (64 + 32 * L.tables.length)
    simp only [Nat.shiftLeft_eq, Nat.add_mul, Nat.pow_add]
    rw [Nat.mul_assoc, Nat.mul_comm (2 ^ (32 * L.tables.length))]
  rw [decoder, whole, quick_answer g.spares g.fits g.words g.size g.enough g.one g.two same]
  simp only
  rw [memory, eq, reading]

/-- A table of all answers.  Where the program has none, the table has a zero. -/
theorem table {l : List (Nat × Nat)} (all : ∀ r ∈ l, L.decoder r.1 = reading r.2) {want : Nat → Nat} {N : Nat}
    (same : (List.range N).map (fun v => (v, want v)) = l.map fun r => (r.1, r.2 % IR.size)) (few : l.all (fun r => Nat.ble r.2 IR.size) = true) :
    ∀ v < N, (L.decoder v).getD 0 = want v := by
  intro v hv
  have mem : (v, want v) ∈ l.map fun r => (r.1, r.2 % IR.size) := same ▸ List.mem_map.2 ⟨v, List.mem_range.2 hv, rfl⟩
  obtain ⟨r, hr, e⟩ := List.mem_map.1 mem
  obtain ⟨rfl, value⟩ := Prod.mk.inj e
  rw [all r hr, reading, ← value]
  have := Nat.le_of_ble_eq_true (List.all_eq_true.1 few r hr)
  split
  · rename_i no; rw [no, Nat.mod_self]; rfl
  · rw [Nat.mod_eq_of_lt (by omega)]; rfl

/-! ## Errors that a decoder corrects -/

/-- What some errors flip together: detectors and observables. -/
def together : List (Nat × Nat) → Nat × Nat
  | [] => (0, 0)
  | e :: l => (e.1 ^^^ (together l).1, e.2 ^^^ (together l).2)

/-- The decoder corrects every set of at most `t` of these errors: it finds the observables that they flip. -/
def corrects (L : Tabled) (errors : List (Nat × Nat)) (t : Nat) : Prop :=
  ∀ S : List (Nat × Nat), S.Sublist errors → S.length ≤ t → L.decoder (together S).1 = some (together S).2

/-- What all sets of at most `t` errors flip. -/
def sums : List (Nat × Nat) → Nat → List (Nat × Nat)
  | [], _ | _ :: _, 0 => [(0, 0)]
  | e :: l, t + 1 => sums l (t + 1) ++ (sums l t).map fun x => (Nat.xor e.1 x.1, Nat.xor e.2 x.2)

private theorem mem_sums : ∀ {errors S : List (Nat × Nat)} {t : Nat}, S.Sublist errors → S.length ≤ t → together S ∈ sums errors t
  | [], S, t, h, _ => by rw [List.sublist_nil.1 h]; simp [sums, together]
  | e :: l, S, 0, _, h => by rw [List.length_eq_zero_iff.1 (Nat.le_zero.1 h)]; simp [sums, together]
  | e :: l, S, t + 1, h, len => by
    rw [sums, List.mem_append]
    cases h with
    | cons _ h => exact .inl (mem_sums h len)
    | cons_cons _ h => exact .inr (List.mem_map.2 ⟨_, mem_sums h (Nat.le_of_succ_le_succ len), rfl⟩)

/-- If the kernel has computed the right answer for each of these sums, the decoder corrects the errors. -/
theorem corrects_of {l errors : List (Nat × Nat)} {t : Nat} (all : ∀ r ∈ l, L.decoder r.1 = reading r.2) (same : sums errors t = l)
    (few : l.all (fun r => Nat.blt r.2 IR.size) = true) : L.corrects errors t := by
  intro S h len
  have mem := same ▸ mem_sums h len
  rw [all _ mem, reading, if_neg (Nat.ne_of_lt (Nat.le_of_ble_eq_true (List.all_eq_true.1 few _ mem)))]

end Tabled
end DecoderProof.IR
