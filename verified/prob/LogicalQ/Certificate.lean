import LogicalQ.Code
import LogicalQ.Derivation
import Mathlib.Data.List.GetD
/-!
# Certificates for codes

Python writes down a code and, beside it, what makes its proof short:

* for every check an error that only this check sees, so no check is a product of others;
* for the distance `d` one of two things.
  A table: what the checks see, and what then happens to the logical qubits.  An error on fewer than `d` qubits is the product of two
  errors on about half as many qubits.  If no check sees it, then the checks see the same for both halves.  So, if the table is right for
  all errors of half the size, both do the same to the logical qubits, and the product does nothing.
  Or copies: every logical operator in many ways, each one times some checks.  An error that changes the logical qubit anticommutes with
  all of these copies, so it touches each of them; and if one qubit can touch at most `m` copies, then it needs more than `d - 1` qubits.

Nobody has to read this file.  It ends with `Sheet.valid`, which speaks only of things from `Code.lean`.  The functions that Lean computes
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

/-- The product of the words whose bit is set in `m`. -/
def span : List (Word n) → ℕ → Word n
  | [], _ => one
  | s :: l, m => if m.testBit 0 then s.mul (span l (m / 2)) else span l (m / 2)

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

/-! ## Errors, all of them -/

/-- The product (XOR) of what happens on the first `k` qubits. -/
def total (b : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => b k ^^^ total b k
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

theorem total_xor (b c : ℕ → ℕ) : ∀ k, total (fun q => b q ^^^ c q) k = total b k ^^^ total c k
  | 0 => (Nat.xor_self 0).symm
  | k + 1 => by simp only [total, total_xor b c k]; ac_rfl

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

/-- Column `q` of a table whose rows are numbers in binary. -/
def column : List ℕ → ℕ → ℕ
  | [], _ => 0
  | v :: l, q => Nat.bit (v.testBit q) (column l q)
theorem column_bit (q : ℕ) : ∀ (l : List ℕ) (i : ℕ), (column l q).testBit i = (l.getD i 0).testBit q
  | [], i => by simp [column]
  | v :: l, 0 => by simp [column]
  | v :: l, i + 1 => by simp [column, Nat.testBit_bit_succ, column_bit q l i]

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
/-- Two lists: number `i` and number `j` anticommute exactly if `i = j`. -/
def dual (a b : List (Word n)) : Bool := a.zipIdx.all fun p => b.zipIdx.all fun q => p.1.comm q.1 == (p.2 != q.2)

/-- Everything but the distance.  `E`: for every check an error that only this check sees. -/
def ok (E : List (Word n)) : Bool :=
  decide (k ≤ n) && c.S.length == n - k && c.X.length == k && c.Z.length == k && E.length == n - k &&
  c.rows.all Word.good && c.S.all (fun s => c.rows.all s.comm) && c.X.all (fun p => c.X.all p.comm) && c.Z.all (fun p => c.Z.all p.comm) &&
  dual c.X c.Z && dual c.S E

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
theorem dual_right {a b : List (Word n)} (h : dual a b = true) {i j : ℕ} (hi : i < a.length) (hj : j < b.length) :
    (a.getD i ⟨0, 0, 0⟩).comm (b.getD j ⟨0, 0, 0⟩) = true ↔ i ≠ j := by
  simp only [dual, List.all_eq_true] at h
  have := h (a[i], i) (List.mk_mem_zipIdx_iff_getElem?.2 (List.getElem?_eq_getElem hi)) (b[j], j)
    (List.mk_mem_zipIdx_iff_getElem?.2 (List.getElem?_eq_getElem hj))
  rw [List.getD_eq_getElem _ _ hi, List.getD_eq_getElem _ _ hj, beq_iff_eq.1 this]; simp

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

theorem Far.any : c.Far 0 := fun _ h => absurd h (Nat.not_lt_zero _)

/-- With one table for all errors. -/
theorem Far.search {d : ℕ} (t : Tree) (h₁ h₂ : ℕ) (o : List (List ℕ)) (l : (d ≤ h₁ + h₂ + 1 : Bool) = true)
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

/-- Every check has only X or only Z.  So the X part and the Z part of an error are looked at one after the other. -/
theorem Far.halves {d : ℕ} (tx tz : Tree) (h₁ h₂ : ℕ) (x z : List (List ℕ)) (l : (d ≤ h₁ + h₂ + 1 : Bool) = true)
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

/-- With copies of every logical operator: for each copy, which checks are in the product.  No qubit touches more than `m` of them. -/
theorem Far.cover {d : ℕ} (m : ℕ) (l : List (List ℕ))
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

/-- A code that is written down has the parameters `⟦n, k, d⟧`. -/
theorem valid (c : Sheet n k) (E : List (Word n)) (d : ℕ) (h : c.ok E = true) (f : c.Far d) : c.code.Is d := by
  simp only [ok, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨kn, ls⟩, lx⟩, lz⟩, le⟩, good⟩, checks⟩, xx⟩, zz⟩, pair⟩, free⟩ := h
  have s : ∀ i : Fin (n - k), c.S.getD i ⟨0, 0, 0⟩ ∈ c.S := fun i => mem (by rw [ls]; exact i.isLt)
  have x : ∀ j : Fin k, c.X.getD j ⟨0, 0, 0⟩ ∈ c.X := fun j => mem (by rw [lx]; exact j.isLt)
  have z : ∀ j : Fin k, c.Z.getD j ⟨0, 0, 0⟩ ∈ c.Z := fun j => mem (by rw [lz]; exact j.isLt)
  have rs : ∀ {p}, p ∈ c.S → p ∈ c.rows := fun m => List.mem_append_left _ m
  have rx : ∀ {p}, p ∈ c.X → p ∈ c.rows := fun m => List.mem_append_right _ (List.mem_append_left _ m)
  have rz : ∀ {p}, p ∈ c.Z → p ∈ c.rows := fun m => List.mem_append_right _ (List.mem_append_right _ m)
  constructor
  · exact kn
  · simp only [code, Word.pauli_good]; exact ⟨fun i => good _ (rs (s i)), fun j => good _ (rx (x j)), fun j => good _ (rz (z j))⟩
  · intro i i'; simp only [code, Word.pauli_comm]; exact checks _ (s i) _ (rs (s i'))
  · intro i j; simp only [code, Word.pauli_comm]; exact ⟨checks _ (s i) _ (rx (x j)), checks _ (s i) _ (rz (z j))⟩
  · intro j j'; simp only [code, Word.pauli_comm]
    refine ⟨xx _ (x j) _ (x j'), zz _ (z j) _ (z j'), ?_⟩
    rw [dual_right pair (by rw [lx]; exact j.isLt) (by rw [lz]; exact j'.isLt), ne_eq, ne_eq, Fin.ext_iff]
  · intro i; refine ⟨(E.getD i ⟨0, 0, 0⟩).pauli, fun i' => ?_⟩; simp only [code, Word.pauli_comm]
    rw [dual_right free (by rw [ls]; exact i'.isLt) (by rw [le]; exact i.isLt), ne_eq, ne_eq, Fin.ext_iff]
  · intro e w hs j
    obtain ⟨e, rfl⟩ := Word.all e
    simp only [code, Word.pauli_comm] at hs ⊢
    have hs' : ∀ p ∈ c.S, p.comm e = true := by
      intro p m; obtain ⟨i, l, rfl⟩ := List.getElem_of_mem m
      have := hs ⟨i, by omega⟩; rwa [List.getD_eq_getElem _ _ l] at this
    exact ⟨f e w hs' _ (List.mem_append_left _ (x j)), f e w hs' _ (List.mem_append_right _ (z j))⟩

end Sheet
end LogicalQ
