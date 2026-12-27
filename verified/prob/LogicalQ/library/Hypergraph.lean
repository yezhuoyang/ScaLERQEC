import LogicalQ.Tables
import LogicalQ.library.Product
/-!
# The rule C-product: the distance of a hypergraph product of two matrices that are written down

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean` and `Tables.lean`.

`Product.lean` has the theorem for all matrices.  Here are the matrices of a text, and a certificate for the four classical codes: a list of
words from which all words of the code come, and a proof of that; then all words are counted.
-/
namespace LogicalQ
open Finset Matrix
variable {n k d : ℕ}

namespace Table
variable {r c : ℕ}

/-- `[A ⊗ 1 | 1 ⊗ Bᵀ]` and `[1 ⊗ B | Aᵀ ⊗ 1]` -/
def productX (A B : Table) : Table := (A.kron (one B.cols)).beside ((one A.height).kron B.turned)
def productZ (A B : Table) : Table := ((one A.cols).kron B).beside (A.turned.kron (one B.height))

/-! ## Classical codes -/

/-- The sum of the rows that `m` names. -/
def combine : List ℕ → ℕ → ℕ
  | [], _ => 0
  | a :: l, m => (if m % 2 = 1 then a else 0) ^^^ combine l (m / 2)
/-- `G` has words of the code, each with its own bit `p`.  In every word of the code, bit `q` is the sum of these bits. -/
def pick (q : ℕ) : List (ℕ × ℕ) → ℕ
  | [] => 0
  | (g, p) :: l => (if g.testBit q then 2 ^ p else 0) ^^^ pick q l
/-- Are all sums of these words 0, or on at least `d` bits? -/
def heavy (c d : ℕ) : List (ℕ × ℕ) → ℕ → Bool
  | [], w => w == 0 || decide (d ≤ (List.range c).countP w.testBit)
  | (g, _) :: l, w => heavy c d l w && heavy c d l (w ^^^ g)
/-- Do the checks notice every error on fewer than `d` of the `c` bits? -/
def sees (rows : List ℕ) (c d : ℕ) (G : List (ℕ × ℕ)) (H : List ℕ) : Bool :=
  G.all (fun g => decide (g.2 < c)) && (List.range c).all (fun q => combine rows (H.getD q 0) == 2 ^ q ^^^ pick q G) && heavy c d G 0

/-- How many of the bits in `a` have an error?  Only even or odd counts. -/
def dot (a : ℕ) (v : Fin c → ZMod 2) : ZMod 2 := ∑ q : Fin c, if a.testBit q then v q else 0
variable {v : Fin c → ZMod 2}
theorem dot_zero : dot 0 v = 0 := by simp [dot]
theorem dot_xor (a b : ℕ) : dot (a ^^^ b) v = dot a v + dot b v := by
  rw [dot, dot, dot, ← sum_add_distrib]; refine sum_congr rfl fun q _ => ?_
  rw [Nat.testBit_xor]; cases a.testBit q <;> cases b.testBit q <;> simp [CharTwo.add_self_eq_zero]
theorem dot_one (p : Fin c) : dot (2 ^ p.val) v = v p := by
  rw [dot, sum_eq_single p]
  · simp [Nat.testBit_two_pow_self]
  · intro q _ n; rw [Nat.testBit_two_pow_of_ne fun e => n (Fin.ext e.symm)]; simp
  · simp
theorem dot_combine : ∀ {rows : List ℕ}, (∀ a ∈ rows, dot a v = 0) → ∀ m, dot (combine rows m) v = 0
  | [], _, _ => dot_zero
  | a :: l, h, m => by
    rw [combine, dot_xor, dot_combine (fun b k => h b (List.mem_cons_of_mem a k)), add_zero]
    split
    · exact h a List.mem_cons_self
    · exact dot_zero

/-- The bits of `v` say which words of `G` it is the sum of. -/
def word (v : Fin c → ZMod 2) : List (ℕ × ℕ) → ℕ
  | [] => 0
  | (g, p) :: l => (if dot (2 ^ p) v = 1 then g else 0) ^^^ word v l
theorem dot_pick (q : ℕ) : ∀ G : List (ℕ × ℕ), dot (pick q G) v = if (word v G).testBit q then 1 else 0
  | [] => by simp [pick, word, dot_zero]
  | (g, p) :: l => by
    have two : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
    have e : (1 : ZMod 2) + 1 = 0 := by decide
    rw [pick, word, dot_xor, dot_pick q l, Nat.testBit_xor]
    rcases two (dot (2 ^ p) v) with h | h <;> cases hg : g.testBit q <;> cases hw : (word v l).testBit q <;> simp [h, hg, e, dot_zero]
theorem heavy_word : ∀ (G : List (ℕ × ℕ)) (w : ℕ), heavy c d G w = true →
    w ^^^ word v G = 0 ∨ d ≤ (List.range c).countP (w ^^^ word v G).testBit
  | [], w, h => by simpa [heavy, word] using h
  | (g, p) :: l, w, h => by
    simp only [heavy, Bool.and_eq_true] at h
    rw [word]; split
    · rw [← Nat.xor_assoc]; exact heavy_word l _ h.2
    · rw [Nat.zero_xor]; exact heavy_word l _ h.1

theorem count_eq (p : ℕ → Bool) : (List.range c).countP p = (univ.filter fun q : Fin c => p q = true).card := by
  rw [List.countP_eq_length_filter, ← List.toFinset_card_of_nodup (List.nodup_range.filter _)]
  exact card_bij (fun a h => ⟨a, List.mem_range.1 (List.mem_filter.1 (List.mem_toFinset.1 h)).1⟩)
    (fun a h => by simpa using (List.mem_filter.1 (List.mem_toFinset.1 h)).2) (fun _ _ _ _ e => by simpa using e)
    fun q h => ⟨q, by simpa using h, rfl⟩

/-- **The certificate for a classical code.** -/
theorem detects {h : Matrix (Fin r) (Fin c) (ZMod 2)} {rows : List ℕ} (l : rows.length = r)
    (e : ∀ i j, h i j = if (rows.getD i 0).testBit j then 1 else 0) (G : List (ℕ × ℕ)) (H : List ℕ) (s : sees rows c d G H = true) : Detects h d := by
  intro v z w
  simp only [sees, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, decide_eq_true_eq] at s
  have none : ∀ a ∈ rows, dot a v = 0 := fun a m => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem m
    have := congrFun z ⟨i, l ▸ hi⟩
    simp only [mulVec, dotProduct, e, Pi.zero_apply, ite_mul, one_mul, zero_mul] at this
    rw [List.getD_eq_getElem _ _ hi] at this; exact this
  have bit : ∀ q : Fin c, v q = if (word v G).testBit q then 1 else 0 := fun q => by
    have := dot_combine none (H.getD q 0)
    rw [s.1.2 q q.isLt, dot_xor, dot_one, dot_pick] at this
    exact CharTwo.add_eq_zero.1 this
  rcases heavy_word (v := v) G 0 s.2 with k | k
  · rw [Nat.zero_xor] at k; exact funext fun q => by rw [bit q, k]; simp
  · rw [Nat.zero_xor, count_eq] at k
    have : size v = (univ.filter fun q : Fin c => (word v G).testBit q = true).card := by
      rw [size]; refine congrArg _ (filter_congr fun q _ => ?_)
      rw [bit q]; cases (word v G).testBit q <;> simp
    omega

/-- The entries in the field with two elements. -/
def matrix (A : Table) : Matrix (Fin A.height) (Fin A.cols) (ZMod 2) := fun i j => if A.entry i j then 1 else 0
theorem C_word {A : Table} (G : List (ℕ × ℕ)) (H : List ℕ) (s : sees A.rows A.cols d G H = true) : Detects A.matrix d :=
  detects rfl (fun _ _ => rfl) G H s
theorem C_turned {A : Table} (G : List (ℕ × ℕ)) (H : List ℕ) (s : sees A.turned.rows A.height d G H = true) : Detects A.matrixᵀ d :=
  detects of_height (fun i j => by rw [transpose_apply, matrix, ← of_entry (f := fun i j => A.entry j i) i.isLt j.isLt]; rfl) G H s
end Table

/-! ## The rows of the product are its checks -/

namespace Table
theorem one_entry {i j : ℕ} (hi : i < n) (hj : j < n) : (one n).entry i j = decide (i = j) := of_entry hi hj
@[simp] theorem one_height : (one n).height = n := of_height
@[simp] theorem turned_height {A : Table} : A.turned.height = A.cols := of_height
@[simp] theorem kron_height {A B : Table} : (A.kron B).height = A.height * B.height := of_height
theorem kron_entry {A B : Table} {i j : ℕ} (hi : i < A.height * B.height) (hj : j < A.cols * B.cols) :
    (A.kron B).entry i j = (A.entry (i / B.height) (j / B.cols) && B.entry (i % B.height) (j % B.cols)) := of_entry hi hj
theorem beside_entry {A B : Table} {i j : ℕ} (hi : i < A.height) (hj : j < A.cols + B.cols) :
    (A.beside B).entry i j = if j < A.cols then A.entry i j else B.entry i (j - A.cols) := of_entry hi hj

theorem place {a b : ℕ} (i : Fin a) (j : Fin b) : b * i.val + j.val < a * b ∧ (b * i.val + j.val) / b = i ∧ (b * i.val + j.val) % b = j := by
  have l := j.isLt
  have : b * i.val + b ≤ a * b := by rw [← Nat.mul_succ, mul_comm]; exact Nat.mul_le_mul_right _ i.isLt
  exact ⟨by omega, by rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt l, add_zero], by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt l]⟩

variable {A B : Table}
theorem productX_entry (i : Fin A.height) (j : Fin B.cols) (q : Fin (A.cols * B.cols + A.height * B.height)) :
    (if (A.productX B).entry (B.cols * i + j) q then 1 else 0) = checkX A.matrix B.matrix i j (inRow _ _ _ _ q) := by
  obtain ⟨lt, d, m⟩ := place i j
  rw [productX, beside_entry (by simpa using lt) q.isLt]
  by_cases h : q.val < A.cols * B.cols
  · have pos : 0 < B.cols := Nat.pos_of_ne_zero fun z => by simp [z] at h
    rw [if_pos (show q.val < (A.kron (one B.cols)).cols from h), kron_entry (A := A) (B := one B.cols) (by simpa using lt) h, one_height, d, m, show (one B.cols).cols = B.cols from rfl,
      one_entry j.isLt (Nat.mod_lt _ pos)]
    simp only [inRow, Equiv.coe_fn_mk, h, dif_pos, checkX, matrix, Fin.ext_iff]
    by_cases e : q.val % B.cols = j.val
    · simp [e]
    · simp [e, Ne.symm e]
  · have l := q.isLt
    have pos : 0 < B.height := Nat.pos_of_ne_zero fun z => by simp [z] at l; omega
    have l' : q.val - A.cols * B.cols < A.height * B.height := by omega
    rw [if_neg (show ¬ q.val < (A.kron (one B.cols)).cols from h)]
    change (if ((one A.height).kron B.turned).entry _ (q.val - A.cols * B.cols) = true then (1 : ZMod 2) else 0) = _
    rw [kron_entry (A := one A.height) (B := B.turned) (by simpa using lt) l', turned_height, d, m, show B.turned.cols = B.height from rfl,
      one_entry i.isLt (Nat.div_lt_of_lt_mul (l'.trans_eq (mul_comm ..))), turned, of_entry j.isLt (Nat.mod_lt _ pos)]
    simp only [inRow, Equiv.coe_fn_mk, h, dif_neg, not_false_eq_true, checkX, matrix, Fin.ext_iff]
    by_cases e : (q.val - A.cols * B.cols) / B.height = i.val
    · simp [e]
    · simp [e, Ne.symm e]
theorem productZ_entry (i : Fin A.cols) (j : Fin B.height) (q : Fin (A.cols * B.cols + A.height * B.height)) :
    (if (A.productZ B).entry (B.height * i + j) q then 1 else 0) = checkZ A.matrix B.matrix i j (inRow _ _ _ _ q) := by
  obtain ⟨lt, d, m⟩ := place i j
  rw [productZ, beside_entry (by simpa using lt) q.isLt]
  by_cases h : q.val < A.cols * B.cols
  · rw [if_pos (show q.val < ((one A.cols).kron B).cols from h), kron_entry (A := one A.cols) (B := B) (by simpa using lt) h, d, m,
      one_entry i.isLt (Nat.div_lt_of_lt_mul (h.trans_eq (mul_comm ..)))]
    simp only [inRow, Equiv.coe_fn_mk, h, dif_pos, checkZ, matrix, Fin.ext_iff]
    by_cases e : q.val / B.cols = i.val
    · simp [e]
    · simp [e, Ne.symm e]
  · have l := q.isLt
    have pos : 0 < B.height := Nat.pos_of_ne_zero fun z => by simp [z] at l; omega
    have l' : q.val - A.cols * B.cols < A.height * B.height := by omega
    rw [if_neg (show ¬ q.val < ((one A.cols).kron B).cols from h)]
    change (if (A.turned.kron (one B.height)).entry _ (q.val - A.cols * B.cols) = true then (1 : ZMod 2) else 0) = _
    rw [kron_entry (A := A.turned) (B := one B.height) (by simpa using lt) l', one_height, d, m, show (one B.height).cols = B.height from rfl,
      one_entry j.isLt (Nat.mod_lt _ pos), turned, of_entry i.isLt (Nat.div_lt_of_lt_mul (l'.trans_eq (mul_comm ..)))]
    simp only [inRow, Equiv.coe_fn_mk, h, dif_neg, not_false_eq_true, checkZ, matrix, Fin.ext_iff]
    by_cases e : (q.val - A.cols * B.cols) % B.height = j.val
    · simp [e]
    · simp [e, Ne.symm e]
theorem row_mem {T : Table} {i : ℕ} (h : i < T.height) : T.rows.getD i 0 ∈ T.rows := by
  rw [List.getD_eq_getElem _ _ h]; exact List.getElem_mem _
end Table

variable {C : Code n k}
theorem Pauli.comm_both {p q r : Pauli n} (h : p.comm q) (h' : p.comm r) : p.comm (q.mul r) := by
  simp only [Pauli.comm, decide_eq_true_eq] at h h' ⊢; simp only [Pauli.mul, dotProduct_add, add_dotProduct, h, h']
/-- What the independent checks do not see, no check sees. -/
theorem Code.seen_every (count : C.Count) {e : Pauli n} (h : ∀ i, (C.S i).comm e) : ∀ s ∈ C.every, s.comm e := by
  have swap : ∀ p q : Pauli n, p.comm q = q.comm p := fun p q => by simp only [Pauli.comm, eq_comm]
  have all : ∀ l : List (Fin (n - k)), e.comm ((l.map C.S).foldr Pauli.mul .one) := fun l => by
    induction l with
    | nil => simp [Pauli.comm, Pauli.one]
    | cons i l ih => exact Pauli.comm_both (by rw [swap]; exact h i) ih
  intro s m
  rcases List.mem_append.1 m with m | m
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 m; exact h i
  · obtain ⟨l, rfl⟩ := count.2.2 s m; rw [swap]; exact all l

/-- **C-product**: the checks are the rows of `[A ⊗ 1 | 1 ⊗ Bᵀ]` for X and of `[1 ⊗ B | Aᵀ ⊗ 1]` for Z, and the four classical codes notice every
error on fewer than `d` bits. -/
theorem Code.C_product {A B : Table} (rows : C.Rows (A.productX B) (A.productZ B)) (count : C.Count) (logical : C.Logical)
    (a : Detects A.matrix d) (b : Detects B.matrix d) (a' : Detects A.matrixᵀ d) (b' : Detects B.matrixᵀ d) : C.AtLeast d := by
  obtain ⟨e, _, perm⟩ := rows
  have e : A.cols * B.cols + A.height * B.height = n := e
  subst e
  have x : ∀ (r : Fin A.height) (c : Fin B.cols), (⟨0, checkX A.matrix B.matrix r c ∘ inRow .., 0⟩ : Pauli _) ∈ C.every := fun r c =>
    perm.mem_iff.2 (List.mem_append_left _ (List.mem_map.2 ⟨(A.productX B).rows.getD (B.cols * r + c) 0,
      Table.row_mem (by simpa [Table.productX, Table.beside] using (Table.place r c).1),
      congrArg (fun f => (⟨0, f, 0⟩ : Pauli _)) (funext fun q => Table.productX_entry r c q)⟩))
  have z : ∀ (i : Fin A.cols) (s : Fin B.height), (⟨0, 0, checkZ A.matrix B.matrix i s ∘ inRow ..⟩ : Pauli _) ∈ C.every := fun i s =>
    perm.mem_iff.2 (List.mem_append_right _ (List.mem_map.2 ⟨(A.productZ B).rows.getD (B.height * i + s) 0,
      Table.row_mem (by simpa [Table.productZ, Table.beside] using (Table.place i s).1),
      congrArg (fun f => (⟨0, 0, f⟩ : Pauli _)) (funext fun q => Table.productZ_entry i s q)⟩))
  intro e w h j
  have go := fun {p : Pauli _} => product_distance (C := C) (p := p) (inRow ..) (fun e h r c => Code.seen_every count h _ (x r c))
    (fun e h i s => Code.seen_every count h _ (z i s)) a b a' b' w h
  exact ⟨go fun i => (logical.2.1 i j).1, go fun i => (logical.2.1 i j).2⟩
end LogicalQ
