import LogicalQ.Code
import LogicalQ.Derivation
import LogicalQ.Numbers
import Mathlib.Data.List.GetD
/-!
# Certificates for codes

Python writes down a code and, beside it, what makes its proof short:

* for every independent check an error that only this check sees, and for the others, of which checks they are the product;
* for the distance `d` one of two things.
  A table: what the checks see, and what then happens to the logical qubits.  An error on fewer than `d` qubits is the product of two
  errors on about half as many qubits.  If no check sees it, then the checks see the same for both halves.  So, if the table is right for
  all errors of half the size, both do the same to the logical qubits, and the product does nothing.
  Or copies: every logical operator in many ways, each one times some checks.  An error that changes the logical qubit anticommutes with
  all of these copies, so it touches each of them; and if one qubit can touch at most `m` copies, then it needs more than `d - 1` qubits.

Nobody has to read this file.  It ends with one rule for each promise, and these speak only of things from `Code.lean`.  The functions that Lean computes
are written with recursors, because its kernel is twice as fast with them.
-/
namespace LogicalQ
variable {n k : ℕ}

/-! ## Words that commute -/

theorem odd_zero (k : ℕ) : odd k 0 = false := by induction k <;> simp_all [odd]
theorem meet_xor (u v w : BitVec n) : meet (u ^^^ v) w = (meet u w ^^ meet v w) := by
  simp only [meet_eq, ← odd_xor, BitVec.toNat_and, BitVec.toNat_xor, Nat.and_xor_distrib_right]
theorem meet_swap (u v : BitVec n) : meet u v = meet v u := by simp only [meet_eq, BitVec.and_comm]
theorem meet_none (v : BitVec n) : meet 0 v = false := by simp [meet_eq, odd_zero]

namespace Word
theorem comm_swap (p q : Word n) : p.comm q = q.comm p := by simp only [comm]; cases meet p.z q.x <;> cases meet q.z p.x <;> rfl
theorem comm_one (e : Word n) : (one : Word n).comm e = true := by
  have h := meet_none e.x; have k := meet_none e.z; rw [meet_swap] at k; simpa [comm, one] using h.trans k.symm
theorem mul_comm' (p q e : Word n) : (p.mul q).comm e = (p.comm e == q.comm e) := by
  simp only [comm, mul, meet_xor, meet_swap e.z (p.x ^^^ q.x), meet_swap e.z p.x, meet_swap e.z q.x]
  cases meet p.z e.x <;> cases meet q.z e.x <;> cases meet p.x e.z <;> cases meet q.x e.z <;> rfl

theorem span_comm {e : Word n} : ∀ {l : List (Word n)}, (∀ s ∈ l, s.comm e = true) → ∀ m, (span l m).comm e = true
  | [], _, _ => comm_one e
  | s :: l, h, m => by
    have ih := span_comm (l := l) (fun t k => h t (List.mem_cons_of_mem s k)) (m / 2)
    rw [span]; split
    · rw [mul_comm', h s List.mem_cons_self, ih]; rfl
    · exact ih

/-- Every operator has a word. -/
theorem all (e : Pauli n) : ∃ w : Word n, w.pauli = e := by
  have h : ∀ f : Fin n → ZMod 2, ∃ v : BitVec n, bits v = f := by
    intro f
    refine ⟨(BitVec.ofBoolListLE (List.ofFn fun q => decide (f q ≠ 0))).setWidth n, funext fun q => ?_⟩
    have two : ∀ a : ZMod 2, (if a ≠ 0 then 1 else 0) = a := by decide
    rw [← two (f q), bits, BitVec.testBit_toNat, BitVec.getLsbD_setWidth, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD]
    simp
  obtain ⟨x, hx⟩ := h e.x; obtain ⟨z, hz⟩ := h e.z
  exact ⟨⟨e.a, x, z⟩, by simp only [pauli, hx, hz]⟩
end Word

/-! ## All pairs at once

To compare every word of a list with every word of another one takes `m²` steps, and for a hundred words the kernel needs gigabytes for them.  So one
list is written into one long number, and the kernel compares a word with all of them in one step. -/

/-- Numbers of `2 ^ j` bits side by side in one number, the first one at the lowest bits. -/
def pack (j : ℕ) : List ℕ → ℕ
  | [] => 0
  | a :: l => 2 ^ 2 ^ j * pack j l + a
/-- In the place of every bit, the sum of the `2 ^ j` bits from this one on. -/
def fold : ℕ → ℕ → ℕ
  | 0, v => v
  | j + 1, v => fold j (v ^^^ v >>> 2 ^ j)

theorem fold_bit (j : ℕ) : ∀ v i, (fold j v).testBit i = odd (2 ^ j) (v >>> i) := by
  induction j with
  | zero => intro v i; simp [fold, odd]
  | succ j ih =>
    intro v i
    rw [fold, ih, Nat.shiftRight_xor_distrib, odd_xor, pow_succ, mul_two, odd_add, ← Nat.shiftRight_add, ← Nat.shiftRight_add, Nat.add_comm i]
theorem pack_part {j : ℕ} : ∀ {l : List ℕ}, (∀ a ∈ l, a < 2 ^ 2 ^ j) → ∀ {i}, i < l.length → ∀ b < 2 ^ j,
    (pack j l >>> (i * 2 ^ j)).testBit b = (l.getD i 0).testBit b
  | [], _, _, h, _, _ => absurd h (Nat.not_lt_zero _)
  | a :: l, small, 0, _, b, hb => by
    rw [pack, Nat.zero_mul, Nat.shiftRight_zero, Nat.testBit_two_pow_mul_add _ (small a (List.mem_cons_self ..)), if_pos hb]; rfl
  | a :: l, small, i + 1, h, b, hb => by
    have := pack_part (fun x m => small x (List.mem_cons_of_mem _ m)) (Nat.lt_of_succ_lt_succ h) b hb
    rw [Nat.testBit_shiftRight] at this ⊢
    rw [pack, Nat.testBit_two_pow_mul_add _ (small a (List.mem_cons_self ..)), if_neg (by rw [Nat.succ_mul]; omega), List.getD_cons_succ, ← this]
    congr 1; rw [Nat.succ_mul]; omega
theorem pack_mul (j a : ℕ) {α : Type} (l : List α) : pack j (l.map fun _ => 1) * a = pack j (l.map fun _ => a) := by
  induction l with
  | nil => simp [pack]
  | cons x l ih => simp only [List.map_cons, pack, ← ih]; ring
theorem odd_same {u v : ℕ} : ∀ {k : ℕ}, (∀ b < k, u.testBit b = v.testBit b) → odd k u = odd k v
  | 0, _ => rfl
  | k + 1, h => by rw [odd, odd, h k (Nat.lt_succ_self k), odd_same fun b l => h b (Nat.lt_succ_of_lt l)]

/-- For one word all of a list: bit `i · 2 ^ j` says whether it anticommutes with number `i`.  `ones`, `xs` and `zs` are the list. -/
def against (j ones xs zs : ℕ) (p : Word n) : ℕ := fold j ((ones * p.z.toNat &&& xs) ^^^ (ones * p.x.toNat &&& zs)) &&& ones
/-- Which words of the second list does each word of the first list anticommute with?  Bits as in `against`. -/
def pairwise (a b : List (Word n)) (which : ℕ → ℕ) : Bool :=
  let j := n.log2 + 1
  let test := against (n := n) j (pack j (b.map fun _ => 1)) (pack j (b.map (·.x.toNat))) (pack j (b.map (·.z.toNat)))
  a.zipIdx.all fun p => (test p.1).beq (which p.2)

theorem against_right (b : List (Word n)) (p : Word n) {i : ℕ} (h : i < b.length) :
    let j := n.log2 + 1
    (against j (pack j (b.map fun _ => 1)) (pack j (b.map (·.x.toNat))) (pack j (b.map (·.z.toNat))) p).testBit (i * 2 ^ j) = !p.comm b[i] := by
  intro j
  have w : n ≤ 2 ^ j := Nat.lt_log2_self.le
  have small (v : BitVec n) : v.toNat < 2 ^ 2 ^ j := v.isLt.trans_le (Nat.pow_le_pow_right two_pos w)
  have one : 1 < 2 ^ 2 ^ j := Nat.one_lt_two_pow (by positivity)
  have get (f : Word n → ℕ) (s : ∀ w, f w < 2 ^ 2 ^ j) (k : ℕ) (hk : k < 2 ^ j) :
      (pack j (b.map f) >>> (i * 2 ^ j)).testBit k = (f b[i]).testBit k := by
    rw [pack_part (by simpa using fun w _ => s w) (by simpa using h) k hk]; simp [h]
  have half (u v : BitVec n) : odd (2 ^ j) (u.toNat &&& v.toNat) = meet u v := by
    rw [meet_eq]; obtain ⟨m, e⟩ := Nat.exists_eq_add_of_le w
    rw [e, BitVec.toNat_and, odd_more (Nat.and_lt_two_pow _ v.isLt)]
  have e : ((pack j (b.map fun _ => 1)).testBit (i * 2 ^ j)) = true := by
    have := get (fun _ => 1) (fun _ => one) 0 (by positivity)
    simpa [Nat.testBit_shiftRight] using this
  rw [against, Nat.testBit_and, e, Bool.and_true, fold_bit, Nat.shiftRight_xor_distrib, odd_xor, pack_mul, pack_mul,
    odd_same (v := p.z.toNat &&& b[i].x.toNat) (fun k hk => by
      rw [Nat.testBit_shiftRight, Nat.testBit_and, ← Nat.testBit_shiftRight, ← Nat.testBit_shiftRight, get _ (fun _ => small _) k hk, get _ (fun _ => small _) k hk, Nat.testBit_and]),
    odd_same (u := (_ &&& pack j (b.map (·.z.toNat))) >>> _) (v := p.x.toNat &&& b[i].z.toNat) (fun k hk => by
      rw [Nat.testBit_shiftRight, Nat.testBit_and, ← Nat.testBit_shiftRight, ← Nat.testBit_shiftRight, get _ (fun _ => small _) k hk, get _ (fun _ => small _) k hk, Nat.testBit_and]),
    half, half, Word.comm, meet_swap b[i].z]
  cases meet p.z b[i].x <;> cases meet p.x b[i].z <;> rfl

theorem pairwise_right {a b : List (Word n)} {which : ℕ → ℕ} (h : pairwise a b which = true) {i j : ℕ} (hi : i < a.length) (hj : j < b.length) :
    a[i].comm b[j] = !(which i).testBit (j * 2 ^ (n.log2 + 1)) := by
  have := List.all_eq_true.1 h (a[i], i) (List.mk_mem_zipIdx_iff_getElem?.2 (List.getElem?_eq_getElem hi))
  rw [← Nat.eq_of_beq_eq_true this, against_right b a[i] hj, Bool.not_not]
theorem ones_bit {j k : ℕ} {α : Type} : ∀ {l : List α}, (pack j (l.map fun _ => 1)).testBit k = true → ∃ i < l.length, k = i * 2 ^ j
  | [], h => by simp [pack] at h
  | _ :: l, h => by
    rw [List.map_cons, pack, Nat.testBit_two_pow_mul_add _ (Nat.one_lt_two_pow (by positivity))] at h
    split at h
    · have : k = 0 := by by_contra x; rw [Nat.testBit_lt_two_pow (Nat.one_lt_two_pow x)] at h; cases h
      exact ⟨0, Nat.succ_pos _, by omega⟩
    · obtain ⟨i, l, e⟩ := ones_bit h
      exact ⟨i + 1, Nat.succ_lt_succ l, by rw [Nat.succ_mul]; omega⟩
theorem pairwise_iff {a b : List (Word n)} {which : ℕ → ℕ}
    (w : ∀ i < a.length, ∀ k, (which i).testBit k = true → ∃ j < b.length, k = j * 2 ^ (n.log2 + 1)) : pairwise a b which = true ↔
    ∀ i j (hi : i < a.length) (hj : j < b.length), a[i].comm b[j] = !(which i).testBit (j * 2 ^ (n.log2 + 1)) := by
  refine ⟨fun h _ _ => pairwise_right h, fun h => List.all_eq_true.2 fun p m => ?_⟩
  obtain ⟨p, i⟩ := p
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.1 (List.mk_mem_zipIdx_iff_getElem?.1 m)
  refine (fun e => by rw [e]; exact Nat.beq_refl _ : ∀ {x y : ℕ}, x = y → x.beq y = true) (Nat.eq_of_testBit_eq fun k => ?_)
  by_cases x : ∃ j < b.length, k = j * 2 ^ (n.log2 + 1)
  · obtain ⟨j, hj, rfl⟩ := x
    rw [against_right b a[i] hj, h i j hi hj, Bool.not_not]
  · rw [Bool.eq_false_iff.2 fun e => x (w i hi k e), against, Nat.testBit_and, Bool.eq_false_iff.2 fun e => x (ones_bit e), Bool.and_false]

/-- All words of the two lists commute. -/
def together (a b : List (Word n)) : Bool := pairwise a b fun _ => 0
theorem together_right {a b : List (Word n)} (h : together a b = true) {p q : Word n} (hp : p ∈ a) (hq : q ∈ b) : p.comm q = true := by
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hp; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hq
  rw [pairwise_right h hi hj, Nat.zero_testBit]; rfl
theorem together_iff {a b : List (Word n)} : together a b = true ↔ ∀ p ∈ a, ∀ q ∈ b, p.comm q = true :=
  ⟨fun h _ hp _ hq => together_right h hp hq, fun h => (pairwise_iff fun i _ k e => by simp at e).2 fun i j hi hj => by
    rw [h _ (List.getElem_mem hi) _ (List.getElem_mem hj), Nat.zero_testBit]; rfl⟩
/-- Number `i` of the first list and number `j` of the second one anticommute exactly if `i = j`. -/
def dual (a b : List (Word n)) : Bool := pairwise a b fun i => 2 ^ (i * 2 ^ (n.log2 + 1))
theorem dual_right {a b : List (Word n)} (h : dual a b = true) {i j : ℕ} (hi : i < a.length) (hj : j < b.length) :
    (a.getD i ⟨0, 0, 0⟩).comm (b.getD j ⟨0, 0, 0⟩) = true ↔ i ≠ j := by
  rw [List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hj, pairwise_right h hi hj, Nat.testBit_two_pow]
  have : i * 2 ^ (n.log2 + 1) = j * 2 ^ (n.log2 + 1) ↔ i = j := Nat.mul_left_inj (by positivity)
  simp [this]
theorem dual_iff {a b : List (Word n)} (s : a.length ≤ b.length) :
    dual a b = true ↔ ∀ i j (hi : i < a.length) (hj : j < b.length), a[i].comm b[j] = true ↔ i ≠ j := by
  refine ⟨fun h i j hi hj => ?_, fun h => (pairwise_iff fun i hi k e => ⟨i, hi.trans_le s, ?_⟩).2 fun i j hi hj => ?_⟩
  · have := dual_right h hi hj; rwa [List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hj] at this
  · rw [Nat.testBit_two_pow] at e; exact (of_decide_eq_true e).symm
  · rw [Bool.eq_iff_iff, h i j hi hj, Nat.testBit_two_pow]
    have : i * 2 ^ (n.log2 + 1) = j * 2 ^ (n.log2 + 1) ↔ i = j := Nat.mul_left_inj (by positivity)
    simp [this]

/-! ## Errors, all of them -/

/-- On how many of the first `k` qubits does something happen? -/
def busy (b : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => (if b k = 0 then 0 else 1) + busy b k

/-- `f s`, where the number `s` is computed first. -/
def force (s : ℕ) (f : ℕ → Bool) : Bool := Nat.rec (motive := fun _ => Bool) (f 0) (fun k _ => f (Nat.succ k)) s
theorem force_eq (s : ℕ) (f : ℕ → Bool) : force s f = f s := by cases s <;> rfl

/-- All errors on at most `w` more qubits.  For every qubit there is a list of what an error can do there. -/
def search (p : ℕ → Bool) (l : List (List ℕ)) : ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → Bool) (fun _ v => p v)
    (fun o _ rest w v => Nat.rec (motive := fun _ => Bool) (p v)
      (fun w' _ => and (rest (Nat.succ w') v) (List.rec (motive := fun _ => Bool) true (fun a _ r => and (force (Nat.xor v a) (rest w')) r) o)) w) l

theorem search_nil (p : ℕ → Bool) (w v : ℕ) : search p [] w v = p v := rfl
theorem search_zero (p : ℕ → Bool) (o : List ℕ) (l : List (List ℕ)) (v : ℕ) : search p (o :: l) 0 v = p v := rfl
theorem search_more {p : ℕ → Bool} {o : List ℕ} {l : List (List ℕ)} {w v : ℕ} (h : search p (o :: l) (w + 1) v = true) :
    search p l (w + 1) v = true ∧ ∀ a ∈ o, search p l w (v ^^^ a) = true := by
  have e : search p (o :: l) (w + 1) v = and (search p l (w + 1) v)
      (List.rec (motive := fun _ => Bool) true (fun a _ r => and (force (Nat.xor v a) (search p l w)) r) o) := rfl
  rw [e, Bool.and_eq_true] at h
  obtain ⟨first, h⟩ := h; refine ⟨first, ?_⟩; clear e first
  induction o with
  | nil => intro a m; cases m
  | cons b o ih =>
    have h : and (force (Nat.xor v b) (search p l w))
      (List.rec (motive := fun _ => Bool) true (fun a _ r => and (force (Nat.xor v a) (search p l w)) r) o) = true := h
    rw [Bool.and_eq_true, force_eq] at h
    intro a m
    rcases List.mem_cons.1 m with rfl | m
    · exact h.1
    · exact ih h.2 a m

def down (o : ℕ → List ℕ) : ℕ → List (List ℕ)
  | 0 => []
  | k + 1 => o k :: down o k

theorem busy_none {b : ℕ → ℕ} : ∀ {k}, busy b k = 0 → total b k = 0
  | 0, _ => rfl
  | k + 1, h => by
    rw [busy] at h; have e : b k = 0 := by by_contra c; simp [c] at h
    rw [total, e, busy_none (by omega)]; rfl

theorem search_right {p : ℕ → Bool} {o : ℕ → List ℕ} {b : ℕ → ℕ} (h : ∀ q, b q = 0 ∨ b q ∈ o q) :
    ∀ {k w v}, search p (down o k) w v = true → busy b k ≤ w → p (v ^^^ total b k) = true
  | 0, w, v, s, _ => by rw [down, search_nil] at s; simpa [total] using s
  | k + 1, 0, v, s, l => by
    rw [busy_none (Nat.le_zero.1 l), Nat.xor_zero]; rwa [down, search_zero] at s
  | k + 1, w + 1, v, s, l => by
    have s := search_more s
    rw [busy] at l
    rcases h k with e | e
    · rw [total, e, Nat.zero_xor]; exact search_right h s.1 (by simpa [e] using l)
    · by_cases z : b k = 0
      · rw [total, z, Nat.zero_xor]; exact search_right h s.1 (by simpa [z] using l)
      · rw [total, ← Nat.xor_assoc]; exact search_right h (s.2 _ e) (by simp [z] at l; omega)

/-! ### Two halves of an error -/

theorem halves (b : ℕ → ℕ) (h : ℕ) : ∀ k, busy (fun q => if busy b q < h then b q else 0) k = min (busy b k) h ∧
    busy (fun q => if busy b q < h then 0 else b q) k = busy b k - h
  | 0 => by simp [busy]
  | k + 1 => by
    have ih := halves b h k
    simp only [busy] at ih ⊢; rw [ih.1, ih.2]
    by_cases l : busy b k < h <;> by_cases z : b k = 0 <;> simp [l, z] <;> omega

/-- A search tree: for what the checks see, what the error does. -/
inductive Tree
  | leaf
  | node (l : Tree) (k v : ℕ) (r : Tree)

namespace Tree
def look (s : ℕ) : Tree → Option ℕ
  | leaf => none
  | node l k v r => if Nat.blt s k then l.look s else if Nat.beq s k then some v else r.look s
/-- `yes v` if the tree has `v` at `s`, else `no`. -/
noncomputable def find (t : Tree) (yes : ℕ → Bool) (no : Bool) (s : ℕ) : Bool :=
  Tree.rec (motive := fun _ => Bool) no (fun _ k v _ l r => cond (Nat.blt s k) l (cond (Nat.beq s k) (yes v) r)) t
theorem find_eq (t : Tree) (yes : ℕ → Bool) (no : Bool) (s : ℕ) : t.find yes no s = match t.look s with | none => no | some v => yes v := by
  induction t with
  | leaf => rfl
  | node l k v r hl hr =>
    have e : (node l k v r).find yes no s = cond (Nat.blt s k) (l.find yes no s) (cond (Nat.beq s k) (yes v) (r.find yes no s)) := rfl
    rw [e, look, hl, hr]; cases Nat.blt s k <;> cases Nat.beq s k <;> rfl

/-- Does the tree know this error?  The remainder by `m` is what the checks see.  If not: `no`. -/
noncomputable def knows (t : Tree) (m : ℕ) (no : Bool) (v : ℕ) : Bool := force v fun v => force (Nat.mod v m) (t.find (Nat.beq v) no)
theorem knows_right {t : Tree} {m v : ℕ} {no : Bool} (h : t.knows m no v = true) : t.look (v % m) = some v ∨ no = true ∧ t.look (v % m) = none := by
  rw [knows, force_eq, force_eq, find_eq] at h
  change (match t.look (v % m) with | none => no | some w => Nat.beq v w) = true at h
  cases e : t.look (v % m) with
  | none => rw [e] at h; exact .inr ⟨h, rfl⟩
  | some w => rw [e] at h; rw [Nat.eq_of_beq_eq_true h]; exact .inl rfl
end Tree

/-- If the tree knows all errors on `h₁` qubits, and is right for those on `h₂` qubits that it knows, then an error on both together, which
no check sees, does nothing. -/
theorem table_right {t : Tree} {m k h₁ h₂ : ℕ} {o : ℕ → List ℕ} {b : ℕ → ℕ} (h : ∀ q, b q = 0 ∨ b q ∈ o q)
    (i : search (t.knows m false) (down o k) h₁ 0 = true) (j : search (t.knows m true) (down o k) h₂ 0 = true) (l : busy b k ≤ h₁ + h₂)
    (z : ∀ x y, total b k = x ^^^ y → x % m = y % m) : total b k = 0 := by
  have two := halves b h₁ k
  have sum := total_xor (fun q => if busy b q < h₁ then b q else 0) (fun q => if busy b q < h₁ then 0 else b q) k
  have same : (fun q => (if busy b q < h₁ then b q else 0) ^^^ if busy b q < h₁ then 0 else b q) = b := by funext q; split <;> simp
  rw [same] at sum
  have x := search_right (b := fun q => if busy b q < h₁ then b q else 0) (fun q => by dsimp only; split; exacts [h q, .inl rfl]) i (by omega)
  have y := search_right (b := fun q => if busy b q < h₁ then 0 else b q) (fun q => by dsimp only; split; exacts [.inl rfl, h q]) j (by omega)
  rw [Nat.zero_xor] at x y
  have eq := z _ _ sum
  rcases Tree.knows_right x with x | x
  · rcases Tree.knows_right y with y | y
    · rw [eq, y] at x; rw [sum, Option.some.inj x, Nat.xor_self]
    · rw [eq, y.2] at x; cases x
  · cases x.1

/-- What the bits of `e` do to the rows of `l`. -/
def touch (l : List ℕ) (e q : ℕ) : ℕ := if e.testBit q then column l q else 0
theorem touch_bit (l : List ℕ) (e i : ℕ) : ∀ k, (total (touch l e) k).testBit i = odd k (l.getD i 0 &&& e)
  | 0 => by simp [total, odd]
  | k + 1 => by
    rw [total, Nat.testBit_xor, touch_bit l e i k, odd, Nat.testBit_and, touch]
    cases e.testBit k <;> simp [column_bit]

theorem busy_le {b : ℕ → ℕ} {s : Finset (Fin n)} (h : ∀ q : Fin n, b q ≠ 0 → q ∈ s) : busy b n ≤ s.card := by
  have g : ∀ k ≤ n, busy b k ≤ (s.filter fun q => q.val < k).card := by
    intro k
    induction k with
    | zero => intro _; simp [busy]
    | succ k ih =>
      intro l; have ih := ih (by omega); rw [busy]
      have sub : (s.filter fun q => q.val < k) ⊆ s.filter fun q => q.val < k + 1 := by
        intro q; simp only [Finset.mem_filter]; rintro ⟨a, c⟩; exact ⟨a, by omega⟩
      split
      · rw [zero_add]; exact ih.trans (Finset.card_le_card sub)
      · rename_i z
        have new : (⟨k, by omega⟩ : Fin n) ∈ s := h ⟨k, by omega⟩ z
        have : insert (⟨k, by omega⟩ : Fin n) (s.filter fun q => q.val < k) ⊆ s.filter fun q => q.val < k + 1 := by
          intro q; simp only [Finset.mem_insert, Finset.mem_filter]
          rintro (rfl | ⟨a, c⟩)
          · exact ⟨new, by simp⟩
          · exact ⟨a, by omega⟩
        have c := Finset.card_le_card this
        rw [Finset.card_insert_of_notMem (by simp)] at c; omega
  exact (g n le_rfl).trans (Finset.card_le_card (Finset.filter_subset _ _))

/-! ## The checker -/

namespace Sheet
variable (c : Sheet n k)

def logical : List (Word n) := c.X ++ c.Z
def rows : List (Word n) := c.S ++ c.logical

/-- The checks are observables and commute. -/
def commutes : Bool := c.S.all Word.good && together c.S c.S
/-- `E`: for every check an error that only this check sees.  `P`: for every further check, of which checks it is the product. -/
def counts (E : List (Word n)) (P : List ℕ) : Bool :=
  decide (k ≤ n) && c.S.length == n - k && E.length == n - k && dual c.S E && c.T == P.map (.span c.S)
/-- X̄ and Z̄ are the operators of `k` qubits. -/
def pairs : Bool :=
  c.X.length == k && c.Z.length == k && c.logical.all Word.good && together c.S c.logical && together c.X c.X && together c.Z c.Z && dual c.X c.Z

def xs : List ℕ := c.rows.map (·.x.toNat)
def zs : List ℕ := c.rows.map (·.z.toNat)
/-- What X, Z and Y do on a qubit. -/
def errors (q : ℕ) : List ℕ := [column c.zs q, column c.xs q, column c.zs q ^^^ column c.xs q]

/-- How many of the words anticommute with X, Z and Y on the qubit `q`? -/
def crowd (R : List (Word n)) (m q : ℕ) : Bool :=
  decide (R.countP (fun r => r.z.toNat.testBit q) ≤ m) && decide (R.countP (fun r => r.x.toNat.testBit q) ≤ m) &&
  decide (R.countP (fun r => r.x.toNat.testBit q != r.z.toNat.testBit q) ≤ m)
def covered (m d : ℕ) (p : Word n) (l : List ℕ) : Bool :=
  let R := l.map fun a => p.mul (.span c.S a)
  decide (m * (d - 1) < R.length) && (List.range n).all (crowd R m)

/-- **The distance is at least `d`**, in words. -/
def Far (d : ℕ) : Prop := ∀ w : Word n, w.pauli.weight < d → (∀ s ∈ c.S, s.comm w = true) → ∀ p ∈ c.logical, p.comm w = true

/-- Is the table `t` right for what errors do?  All errors on `h₁` qubits have to be in it, and those on `h₂` qubits must not be wrong. -/
noncomputable def table (t : Tree) (m h₁ h₂ : ℕ) (o : List (List ℕ)) (own : ℕ → List ℕ) : Bool :=
  o == down own n && search (t.knows m false) o h₁ 0 && search (t.knows m true) o h₂ 0

/-! ## It is right -/

theorem mem {l : List (Word n)} {i : ℕ} (h : i < l.length) : l.getD i ⟨0, 0, 0⟩ ∈ l := by
  rw [List.getD_eq_getElem _ _ h]; exact List.getElem_mem h

variable {c}

/-- If the first bits are 0, then two parts have the same first bits. -/
theorem parts {a s : ℕ} (h : ∀ i < s, a.testBit i = false) (x y : ℕ) (e : a = x ^^^ y) : x % 2 ^ s = y % 2 ^ s := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases l : i < s
  · have := h i l; rw [e, Nat.testBit_xor] at this; revert this
    cases x.testBit i <;> cases y.testBit i <;> simp
  · simp [l]

theorem row_z (i : ℕ) : c.zs.getD i 0 = (c.rows.getD i ⟨0, 0, 0⟩).z.toNat := by
  simp only [zs, List.getD_eq_getElem?_getD, List.getElem?_map]; cases c.rows[i]? <;> simp
theorem row_x (i : ℕ) : c.xs.getD i 0 = (c.rows.getD i ⟨0, 0, 0⟩).x.toNat := by
  simp only [xs, List.getD_eq_getElem?_getD, List.getElem?_map]; cases c.rows[i]? <;> simp
theorem touch_z (w : Word n) (i : ℕ) : (total (touch c.zs w.x.toNat) n).testBit i = meet (c.rows.getD i ⟨0, 0, 0⟩).z w.x := by
  rw [touch_bit, row_z, meet_eq, BitVec.toNat_and]
theorem touch_x (w : Word n) (i : ℕ) : (total (touch c.xs w.z.toNat) n).testBit i = meet (c.rows.getD i ⟨0, 0, 0⟩).x w.z := by
  rw [touch_bit, row_x, meet_eq, BitVec.toNat_and]

/-- Where does `w` do something? -/
def places (w : Word n) : Finset (Fin n) := Finset.univ.filter fun q => w.x.toNat.testBit q = true ∨ w.z.toNat.testBit q = true
theorem weight_eq (w : Word n) : w.pauli.weight = (places w).card := by
  simp only [Pauli.weight, places, Word.pauli, bits]; congr 1; ext q
  cases w.x.toNat.testBit q <;> cases w.z.toNat.testBit q <;> simp

theorem check_row {i : ℕ} (h : i < c.S.length) : c.rows.getD i ⟨0, 0, 0⟩ ∈ c.S := by
  have l : i < c.rows.length := by rw [rows, List.length_append]; omega
  rw [List.getD_eq_getElem _ _ l]; simp only [rows, List.getElem_append_left h]; exact List.getElem_mem h
theorem index_of {p : Word n} (h : p ∈ c.rows) : ∃ i, c.rows.getD i ⟨0, 0, 0⟩ = p := by
  obtain ⟨i, l, e⟩ := List.getElem_of_mem h; exact ⟨i, by rw [List.getD_eq_getElem _ _ l, e]⟩

/-- If two words anticommute, then they do so on a qubit. -/
def apart (r w : Word n) (q : ℕ) : Bool := (r.z.toNat.testBit q && w.x.toNat.testBit q) != (w.z.toNat.testBit q && r.x.toNat.testBit q)
theorem odd_same {a b : ℕ} : ∀ {k}, (∀ q < k, a.testBit q = b.testBit q) → odd k a = odd k b
  | 0, _ => rfl
  | k + 1, h => by rw [odd, odd, h k (by omega), odd_same fun q l => h q (by omega)]
theorem apart_right {r w : Word n} (h : r.comm w = false) : ∃ q ∈ places w, apart r w q.val = true := by
  by_contra c; push Not at c
  have : r.comm w = true := by
    rw [Word.comm, meet_eq, meet_eq, beq_iff_eq]
    refine odd_same fun q l => ?_
    rw [BitVec.toNat_and, BitVec.toNat_and, Nat.testBit_and, Nat.testBit_and]
    by_cases m : (⟨q, l⟩ : Fin n) ∈ places w
    · simpa [apart] using c _ m
    · simp only [places, Finset.mem_filter, Finset.mem_univ, true_and, not_or, Bool.not_eq_true] at m; rw [m.1, m.2]; simp
  rw [this] at h; cases h

theorem count_right {w : Word n} : ∀ {R : List (Word n)}, (∀ r ∈ R, r.comm w = false) →
    R.length ≤ ∑ q ∈ places w, R.countP (apart · w q.val)
  | [], _ => by simp
  | r :: R, h => by
    have ih := count_right (R := R) fun s k => h s (List.mem_cons_of_mem r k)
    obtain ⟨q, m, a⟩ := apart_right (h r List.mem_cons_self)
    have one : 1 ≤ ∑ q ∈ places w, if apart r w q.val = true then 1 else 0 :=
      le_trans (by simp [a]) (Finset.single_le_sum (f := fun q : Fin n => if apart r w q.val = true then 1 else 0) (fun _ _ => Nat.zero_le _) m)
    simp only [List.countP_cons, Finset.sum_add_distrib, List.length_cons]; omega

theorem crowd_right {R : List (Word n)} {m q : ℕ} {w : Word n} (h : crowd R m q = true) : R.countP (apart · w q) ≤ m := by
  simp only [crowd, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨a, b⟩, c⟩ := h
  unfold apart
  cases w.x.toNat.testBit q <;> cases w.z.toNat.testBit q <;> simp only [Bool.and_true, Bool.and_false, Bool.true_and, Bool.false_and]
  · simp
  · simpa using b
  · simpa using a
  · refine le_trans (le_of_eq ?_) c; congr 1; funext r
    cases r.x.toNat.testBit q <;> cases r.z.toNat.testBit q <;> rfl

theorem busy_places {w : Word n} {b : ℕ → ℕ} (h : ∀ q, b q ≠ 0 → w.x.toNat.testBit q = true ∨ w.z.toNat.testBit q = true) :
    busy b n ≤ w.pauli.weight := by
  rw [weight_eq]; exact busy_le fun q k => by simpa only [places, Finset.mem_filter, Finset.mem_univ, true_and] using h q k

/-- C-search: with one table for all errors. -/
theorem C_search {d : ℕ} (t : Tree) (h₁ h₂ : ℕ) (o : List (List ℕ)) (l : (d ≤ h₁ + h₂ + 1 : Bool) = true)
    (f : table (n := n) t (2 ^ c.S.length) h₁ h₂ o c.errors = true) : c.Far d := by
  intro w hw hs p hp
  simp only [table, Bool.and_eq_true, beq_iff_eq] at f
  obtain ⟨⟨rfl, i⟩, j⟩ := f
  have row : ∀ i, (total (fun q => touch c.zs w.x.toNat q ^^^ touch c.xs w.z.toNat q) n).testBit i = !(c.rows.getD i ⟨0, 0, 0⟩).comm w := by
    intro i; rw [total_xor, Nat.testBit_xor, touch_z, touch_x, Word.comm, meet_swap w.z]
    cases meet (c.rows.getD i ⟨0, 0, 0⟩).z w.x <;> cases meet (c.rows.getD i ⟨0, 0, 0⟩).x w.z <;> rfl
  have z := table_right (b := fun q => touch c.zs w.x.toNat q ^^^ touch c.xs w.z.toNat q) (fun q => by
      simp only [touch, errors]; cases w.x.toNat.testBit q <;> cases w.z.toNat.testBit q <;> simp) i j
    ((busy_places (w := w) fun q h => by by_contra k; simp only [not_or, Bool.not_eq_true] at k; simp [touch, k.1, k.2] at h).trans
      (by have := of_decide_eq_true l; omega))
    (parts fun i l => by rw [row, hs _ (check_row l)]; rfl)
  obtain ⟨i, e⟩ := index_of (List.mem_append_right c.S hp)
  have := row i; rw [z, e, Nat.zero_testBit] at this; simpa using this.symm

/-- C-halves: every check has only X or only Z.  So the X part and the Z part of an error are looked at one after the other. -/
theorem C_halves {d : ℕ} (tx tz : Tree) (h₁ h₂ : ℕ) (x z : List (List ℕ)) (l : (d ≤ h₁ + h₂ + 1 : Bool) = true)
    (pure : (c.S.all fun s => s.x == 0 || s.z == 0) = true)
    (fx : table (n := n) tx (2 ^ c.S.length) h₁ h₂ x (fun q => [column c.zs q]) = true)
    (fz : table (n := n) tz (2 ^ c.S.length) h₁ h₂ z (fun q => [column c.xs q]) = true) : c.Far d := by
  intro w hw hs p hp
  have l := of_decide_eq_true l
  simp only [table, Bool.and_eq_true, beq_iff_eq] at fx fz
  simp only [List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at pure
  obtain ⟨⟨rfl, ix⟩, jx⟩ := fx; obtain ⟨⟨rfl, iz⟩, jz⟩ := fz
  have half : ∀ s ∈ c.S, meet s.z w.x = false ∧ meet s.x w.z = false := by
    intro s m; have a := hs s m; rw [Word.comm, beq_iff_eq, meet_swap w.z] at a
    rcases pure s m with e | e
    · rw [e, meet_none] at a ⊢; exact ⟨a, rfl⟩
    · rw [e, meet_none] at a ⊢; exact ⟨rfl, a.symm⟩
  have zx := table_right (b := touch c.zs w.x.toNat) (fun q => by simp only [touch]; split <;> simp) ix jx
    ((busy_places (w := w) fun q h => .inl (by by_contra k; simp [touch, k] at h)).trans (by omega))
    (parts fun i l => by rw [touch_z]; exact (half _ (check_row l)).1)
  have zz := table_right (b := touch c.xs w.z.toNat) (fun q => by simp only [touch]; split <;> simp) iz jz
    ((busy_places (w := w) fun q h => .inr (by by_contra k; simp [touch, k] at h)).trans (by omega))
    (parts fun i l => by rw [touch_x]; exact (half _ (check_row l)).2)
  obtain ⟨i, e⟩ := index_of (List.mem_append_right c.S hp)
  have a := touch_z (c := c) w i; have b := touch_x (c := c) w i
  rw [zx, e, Nat.zero_testBit] at a; rw [zz, e, Nat.zero_testBit] at b
  rw [Word.comm, meet_swap w.z, ← a, ← b]; rfl

/-- C-copies: with copies of every logical operator: for each copy, which checks are in the product.  No qubit touches more than `m` of them. -/
theorem C_copies {d : ℕ} (m : ℕ) (l : List (List ℕ))
    (f : (c.logical.length == l.length && (c.logical.zip l).all fun p => c.covered m d p.1 p.2) = true) : c.Far d := by
  intro w hw hs p hp
  rw [weight_eq] at hw
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at f
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hp
  have g := f.2 (c.logical[i], l[i]'(f.1 ▸ hi)) (by
    rw [← List.getElem_zip (h := by rw [List.length_zip]; omega)]; exact List.getElem_mem _)
  simp only [covered, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at g
  by_contra k; rw [Bool.not_eq_true] at k
  have more := count_right (w := w) (R := (l[i]'(f.1 ▸ hi)).map fun a => c.logical[i].mul (.span c.S a)) (by
    intro r hr; obtain ⟨a, _, rfl⟩ := List.mem_map.1 hr
    rw [Word.mul_comm', k, Word.span_comm hs]; rfl)
  have less := Finset.sum_le_card_nsmul (places w) _ m fun q _ => crowd_right (w := w) (g.2 q q.isLt)
  rw [smul_eq_mul] at less
  have : (places w).card * m ≤ m * (d - 1) := by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ (by omega)
  omega

/-! ## The rules -/

theorem getD_all {l : List (Word n)} {p : Word n → Prop} (h : ∀ s ∈ l, p s) (o : p ⟨0, 0, 0⟩) (i : ℕ) : p (l.getD i ⟨0, 0, 0⟩) := by
  by_cases k : i < l.length
  · exact h _ (mem k)
  · rwa [List.getD_eq_default _ _ (Nat.le_of_not_lt k)]
theorem comm_none (e : Word n) : e.comm ⟨0, 0, 0⟩ = true := by rw [Word.comm_swap]; exact Word.comm_one e
theorem good_none : (⟨0, 0, 0⟩ : Word n).good = true := by
  have m : meet (0 : BitVec n) 0 = false := meet_none 0
  simp only [Word.good, Word.mul, Word.one, m]; simp

/-- C-commute: every check is an observable, and all pairs commute. -/
theorem C_commute (h : c.commutes = true) : c.code.Commute := by
  simp only [commutes, Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨fun i => ?_, fun i i' => ?_⟩ <;> simp only [code, Word.pauli_good, Word.pauli_comm]
  · exact getD_all h.1 good_none i
  · exact getD_all (fun s m => getD_all (fun _ => together_right h.2 m) (comm_none s) i') (Word.comm_one _) i

/-- C-count: `n - k` checks, and for each one an error that only this one sees. -/
theorem C_count (E : List (Word n)) (P : List ℕ) (h : c.counts E P = true) : c.code.Count := by
  simp only [counts, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨kn, ls⟩, le⟩, free⟩, more⟩ := h
  refine ⟨kn, fun i => ⟨(E.getD i ⟨0, 0, 0⟩).pauli, fun i' => ?_⟩, fun t m => ?_⟩
  · simp only [code, Word.pauli_comm]
    rw [dual_right free (by rw [ls]; exact i'.isLt) (by rw [le]; exact i.isLt), ne_eq, ne_eq, Fin.ext_iff]
  · simp only [code, more, List.map_map, List.mem_map, Function.comp] at m
    obtain ⟨a, _, rfl⟩ := m
    have g : ∀ (l : List (Word n)) (a : ℕ), ∃ r : List (Fin l.length), (Word.span l a).pauli = (r.map fun i => l[i].pauli).foldr Pauli.mul .one := by
      intro l; induction l with
      | nil => exact fun _ => ⟨[], Word.pauli_one⟩
      | cons s l ih =>
        intro a; obtain ⟨r, e⟩ := ih (a / 2)
        have e' : (Word.span l (a / 2)).pauli = ((r.map Fin.succ).map fun i : Fin (s :: l).length => (s :: l)[i].pauli).foldr Pauli.mul .one := by
          rw [e]; congr 1
          exact (List.map_map (g := fun i : Fin (s :: l).length => (s :: l)[i].pauli) (f := Fin.succ) (l := r)).symm
        rw [Word.span]; split
        · exact ⟨⟨0, Nat.succ_pos _⟩ :: r.map Fin.succ, by rw [Word.pauli_mul, e', List.map_cons, List.foldr_cons]; rfl⟩
        · exact ⟨_, e'⟩
    obtain ⟨r, e⟩ := g c.S a
    refine ⟨r.map (Fin.cast ls), ?_⟩
    rw [e, List.map_map]; congr 1; refine List.map_congr_left fun i _ => ?_
    simp only [code, Function.comp, Fin.val_cast]; rw [List.getD_eq_getElem _ _ i.isLt]; rfl

/-- C-logical: X̄ and Z̄ commute with the checks, and only X̄ and Z̄ of the same number anticommute. -/
theorem C_logical (h : c.pairs = true) : c.code.Logical := by
  simp only [pairs, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, together_iff] at h
  obtain ⟨⟨⟨⟨⟨⟨lx, lz⟩, good⟩, checks⟩, xx⟩, zz⟩, pair⟩ := h
  have x : ∀ {p}, p ∈ c.X → p ∈ c.logical := fun m => List.mem_append_left _ m
  have z : ∀ {p}, p ∈ c.Z → p ∈ c.logical := fun m => List.mem_append_right _ m
  refine ⟨fun j => ?_, fun i j => ?_, fun j j' => ?_⟩ <;> simp only [code, Word.pauli_good, Word.pauli_comm]
  · exact ⟨getD_all (fun p m => good p (x m)) good_none j, getD_all (fun p m => good p (z m)) good_none j⟩
  · exact ⟨getD_all (fun s m => getD_all (fun p q => checks s m p (x q)) (comm_none s) j) (Word.comm_one _) i,
      getD_all (fun s m => getD_all (fun p q => checks s m p (z q)) (comm_none s) j) (Word.comm_one _) i⟩
  · refine ⟨getD_all (fun p m => getD_all (xx p m) (comm_none p) j') (Word.comm_one _) j,
      getD_all (fun p m => getD_all (zz p m) (comm_none p) j') (Word.comm_one _) j, ?_⟩
    rw [dual_right pair (by rw [lx]; exact j.isLt) (by rw [lz]; exact j'.isLt), ne_eq, ne_eq, Fin.ext_iff]

theorem seen {w : Word n} (l : (c.S.length ≤ n - k : Bool) = true) (h : ∀ i, (c.code.S i).comm w.pauli) : ∀ s ∈ c.S, s.comm w = true := by
  intro p m; obtain ⟨i, q, rfl⟩ := List.getElem_of_mem m
  have := h ⟨i, by have := of_decide_eq_true l; omega⟩
  simp only [code, Word.pauli_comm] at this; rwa [List.getD_eq_getElem _ _ q] at this

/-- C-distance: the distance is at least `d`, by C-search, C-halves or C-copies. -/
theorem C_distance {d : ℕ} (l : (c.S.length ≤ n - k : Bool) = true) (f : c.Far d) : c.code.AtLeast d := by
  intro e w hs j
  obtain ⟨e, rfl⟩ := Word.all e
  have hs := seen l hs
  simp only [code, Word.pauli_comm]
  exact ⟨getD_all (fun p m => f e w hs p (List.mem_append_left _ m)) (Word.comm_one _) j,
    getD_all (fun p m => f e w hs p (List.mem_append_right _ m)) (Word.comm_one _) j⟩

/-- On how many qubits is a word? -/
def size (w : Word n) : ℕ := (List.finRange n).countP fun q : Fin n => w.x.toNat.testBit q || w.z.toNat.testBit q
theorem size_eq (w : Word n) : w.pauli.weight = size w := by
  rw [weight_eq, size, places, List.countP_eq_length_filter, ← List.toFinset_card_of_nodup ((List.nodup_finRange n).filter _)]
  congr 1; ext q; simp
/-- `size`, with one step for each of these qubits. -/
def size' (w : Word n) : ℕ := (powers (Nat.pow 2 n) n (Nat.lor w.x.toNat w.z.toNat)).length
theorem size_eq' (w : Word n) : size' w = size w := by
  have l : w.x.toNat ||| w.z.toNat < 2 ^ n := Nat.or_lt_two_pow w.x.isLt w.z.isLt
  change (powers (2 ^ n) n (w.x.toNat ||| w.z.toNat)).length = _
  rw [powers_length l, size, ← List.map_coe_finRange_eq_range, List.countP_map]
  exact List.countP_congr fun q _ => by simp [Nat.testBit_or]

/-- C-operator: the distance is at most `d`, because of the operator `e`, which anticommutes with X̄ or Z̄ number `j`. -/
theorem C_operator {d : ℕ} (e : Word n) (j : ℕ)
    (h : (decide (j < k) && decide (size' e ≤ d) && together [e] c.S && !((c.X.getD j ⟨0, 0, 0⟩).comm e && (c.Z.getD j ⟨0, 0, 0⟩).comm e)) = true) :
    c.code.AtMost d := by
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
  obtain ⟨⟨⟨hj, w⟩, s⟩, l⟩ := h
  refine ⟨e.pauli, by rw [size_eq, ← size_eq']; exact w, fun i => ?_, ⟨j, hj⟩, ?_⟩ <;> simp only [code, Word.pauli_comm]
  · exact getD_all (p := (·.comm e)) (fun q m => (Word.comm_swap q e).trans (together_right s (List.mem_singleton_self e) m)) (Word.comm_one _) i
  · rw [← Bool.and_eq_true, l]; exact Bool.false_ne_true

theorem every_all {p : Pauli n → Prop} (h : ∀ s ∈ c.S ++ c.T, p s.pauli) (o : p (⟨0, 0, 0⟩ : Word n).pauli) : ∀ s ∈ c.code.every, p s := by
  intro s m
  rcases List.mem_append.1 m with m | m
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 m
    exact getD_all (p := fun w => p w.pauli) (fun s q => h s (List.mem_append_left _ q)) o i
  · obtain ⟨w, q, rfl⟩ := List.mem_map.1 m; exact h w (List.mem_append_right _ q)

/-- C-weight: count the qubits of every check. -/
theorem C_weight {w : ℕ} (h : ((c.S ++ c.T).all fun s => decide (size' s ≤ w)) = true) : c.code.Weight w := by
  simp only [List.all_eq_true, decide_eq_true_eq] at h
  refine every_all (fun s m => by rw [size_eq, ← size_eq']; exact h s m) ?_
  rw [size_eq]; simp [size]

/-- C-CSS: every check has only X or only Z. -/
theorem C_css (h : ((c.S ++ c.T).all fun s => s.z == 0 || s.x == 0) = true) : c.code.CSS := by
  simp only [List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at h
  have z : (bits (0 : BitVec n)) = 0 := funext fun q => by simp [bits]
  refine every_all (fun s m => (h s m).imp (fun e => ?_) fun e => ?_) (.inl z) <;> simp only [Word.pauli, e] <;> exact z

/-- No qubit is in more than `w` of the words. -/
def crowds (l : List (Word n)) (w : ℕ) : Bool :=
  (List.finRange n).all fun q : Fin n => decide (l.countP (fun s => s.x.toNat.testBit q || s.z.toNat.testBit q) ≤ w)
/-- The same, for all qubits at once. -/
def crowds' (l : List (Word n)) (w : ℕ) : Bool :=
  force (l.length.log2 + 1) fun b => force (load n b (l.map fun s => Nat.lor s.x.toNat s.z.toNat)) fun c => (List.range n).all fun q => Nat.ble (digit c b q) w
theorem crowds_eq (l : List (Word n)) (w : ℕ) : crowds' l w = crowds l w := by
  have less : ∀ x ∈ l.map fun s => Nat.lor s.x.toNat s.z.toNat, x < 2 ^ n := by
    simp only [List.mem_map]; rintro _ ⟨s, -, rfl⟩; exact Nat.or_lt_two_pow s.x.isLt s.z.isLt
  have e : ∀ q < n, digit (load n (l.length.log2 + 1) (l.map fun s => Nat.lor s.x.toNat s.z.toNat)) (l.length.log2 + 1) q =
      l.countP fun s => s.x.toNat.testBit q || s.z.toNat.testBit q := fun q hq => by
    rw [load_digit less (by rw [List.length_map]; exact Nat.lt_log2_self) hq, List.countP_map]
    exact List.countP_congr fun s _ => by change ((s.x.toNat ||| s.z.toNat).testBit q = true ↔ _); rw [Nat.testBit_or]
  rw [crowds', force_eq, force_eq, crowds, Bool.eq_iff_iff]
  simp only [List.all_eq_true, List.mem_range, List.mem_finRange, forall_const, Nat.ble_eq, decide_eq_true_eq]
  exact ⟨fun h q => (e q q.isLt).symm.trans_le (h q q.isLt), fun h q hq => (e q hq).trans_le (h ⟨q, hq⟩)⟩

/-- C-degree: count the checks on every qubit. -/
theorem C_degree {w : ℕ} (l : (c.S.length = n - k : Bool) = true)
    (h : crowds' (c.S ++ c.T) w = true) : c.code.Degree w := by
  intro q
  rw [crowds_eq] at h; simp only [crowds, List.all_eq_true, decide_eq_true_eq] at h
  have l := of_decide_eq_true l
  have e : c.code.every = (c.S ++ c.T).map Word.pauli := by
    rw [Code.every, List.map_append]; congr 1
    refine List.ext_getElem (by simp [l]) fun i a b => ?_
    simp only [List.getElem_ofFn, List.getElem_map, code]; rw [List.getD_eq_getElem]
  rw [e, List.countP_map]
  refine le_trans (le_of_eq (List.countP_congr fun s _ => ?_)) (h q (List.mem_finRange q))
  simp only [Function.comp, Word.pauli, bits]
  by_cases a : s.x.toNat.testBit q <;> by_cases b : s.z.toNat.testBit q <;> simp [a, b]

end Sheet
end LogicalQ
