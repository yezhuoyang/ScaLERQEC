import LogicalQ.Certificate
/-!
# Checks that are given by matrices

    code Name ⊨ ⟦n, k, d⟧ ≔ ⟨X: [h ⊗ 1[7] | 1[3] ⊗ gᵀ], Z: …⟩ where h = [1010101, 0110011, 0001111], …

This page is the part that people review: each sign of such a text has one definition here, by its entries.  The text for Lean has the
matrices as the text of the code has them, and `Listed.withRows` makes the checks of the code from them.
-/
namespace LogicalQ
variable {n k : ℕ}

/-- A matrix of bits: the number of its columns, and its rows.  The binary digit `j` of a row is the entry in column `j`. -/
structure Table where
  cols : ℕ
  rows : List ℕ
deriving DecidableEq

namespace Table

/-- The number whose binary digits are `f 0`, …, `f (c - 1)`. -/
def digits (f : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | c + 1 => digits f c ||| if f c then 2 ^ c else 0
/-- The matrix with `r` rows, `c` columns and the entries `f i j`. -/
def of (r c : ℕ) (f : ℕ → ℕ → Bool) : Table := ⟨c, (List.range r).map fun i => digits (f i) c⟩

/-- The number of rows. -/
def height (A : Table) : ℕ := A.rows.length
/-- The entry in row `i` and column `j`. -/
def entry (A : Table) (i j : ℕ) : Bool := (A.rows.getD i 0).testBit j

/-- `1[n]` -/
def one (n : ℕ) : Table := of n n fun i j => decide (i = j)
/-- `Aᵀ` -/
def turned (A : Table) : Table := of A.cols A.height fun i j => A.entry j i
/-- `A + B` -/
def plus (A B : Table) : Table := of A.height A.cols fun i j => A.entry i j ^^ B.entry i j
/-- `A ⊗ B`: the matrix `B` in the place of every 1 of `A` -/
def kron (A B : Table) : Table := of (A.height * B.height) (A.cols * B.cols) fun i j =>
  A.entry (i / B.height) (j / B.cols) && B.entry (i % B.height) (j % B.cols)
/-- `[A | B]`: side by side -/
def beside (A B : Table) : Table := of A.height (A.cols + B.cols) fun i j =>
  if j < A.cols then A.entry i j else B.entry i (j - A.cols)
/-- `[A, B]`: the rows of `A`, and below them those of `B` -/
def above (A B : Table) : Table := of (A.height + B.height) A.cols fun i j =>
  if i < A.height then A.entry i j else B.entry (i - A.height) j
/-- The rows of a list whose number is a 1 of `a` (the first row is number 0), added in binary. -/
def sum : List ℕ → ℕ → ℕ
  | [], _ => 0
  | b :: rows, a => (if a.testBit 0 then b else 0) ^^^ sum rows (a / 2)
/-- `A·B`: row `i` is the sum of the rows `j` of `B` for which `A` has a 1 in row `i` and column `j`. -/
def times (A B : Table) : Table := ⟨B.cols, A.rows.map (sum B.rows)⟩
/-- `Aᵐ` is `A·A·…·A`, and `A⁰` is `1`. -/
def power (A : Table) : ℕ → Table
  | 0 => one A.cols
  | m + 1 => (A.power m).times A

/-- The shift by one step in `ℤₙ`: row `i` has its 1 in column `i + 1`, and the last row in column 0. -/
def shift (n : ℕ) : Table := of n n fun i j => decide (j = (i + 1) % n)
/-- `x, y, … ∈ ℤₗ × ℤₘ × …`: the generator number `i` is a shift in the factor number `i`, and `1` in the others, as `1 ⊗ … ⊗ shift ⊗ … ⊗ 1`. -/
def generator : List ℕ → ℕ → Table
  | [], _ => one 1
  | n :: sizes, 0 => (shift n).kron (one sizes.prod)
  | n :: sizes, i + 1 => (one n).kron (generator sizes i)

end Table

/-- `⟨X: A, Z: B⟩`: the checks are the rows of `A` as products of X, and then the rows of `B` as products of Z.  X̄ and Z̄ are those of `c`. -/
def Listed.withRows (c : Listed) (A B : Table) (n : ℕ) : List (List (Word n)) :=
  [A.rows.map (fun a => ⟨0, .ofNat n a, 0⟩) ++ B.rows.map fun b => ⟨0, 0, .ofNat n b⟩, c.X.map (·.plain (ports n)), c.Z.map (·.plain (ports n))]

/-- The product of the X of some qubits, and the product of the Z of some qubits. -/
def Pauli.ofX (row : ℕ) : Pauli n := ⟨0, fun q => if row.testBit q then 1 else 0, 0⟩
def Pauli.ofZ (row : ℕ) : Pauli n := ⟨0, 0, fun q => if row.testBit q then 1 else 0⟩

/-- The matrices have `n` columns, and the checks of the code are their rows. -/
def Code.Rows (C : Code n k) (A B : Table) : Prop :=
  A.cols = n ∧ B.cols = n ∧ C.every.Perm (A.rows.map Pauli.ofX ++ B.rows.map Pauli.ofZ)

/-! ## What follows is for the proofs -/

theorem Listed.withRows_eq {c : Listed} {A A' B B' : Table} {l : List (List (Word n))} (a : A = A') (b : B = B') (h : c.withRows A' B' n = l) :
    c.withRows A B n = l := by rw [a, b, h]

namespace Table

theorem digits_at (f : ℕ → Bool) (j : ℕ) : ∀ c, (digits f c).testBit j = (decide (j < c) && f j)
  | 0 => by simp [digits]
  | c + 1 => by
    rw [digits, Nat.testBit_or, digits_at f j c]
    rcases lt_trichotomy j c with l | rfl | l
    · split <;> simp [l, Nat.lt_succ_of_lt l, Nat.testBit_two_pow_of_ne (Nat.ne_of_gt l)]
    · by_cases h : f j <;> simp [h, Nat.testBit_two_pow_self]
    · split <;> simp [Nat.not_lt.2 l.le, show ¬ j < c + 1 by omega, Nat.testBit_two_pow_of_ne (Nat.ne_of_lt l)]

variable {r c : ℕ} {f : ℕ → ℕ → Bool}
@[simp] theorem of_height : (of r c f).height = r := by simp [of, height]
theorem of_entry {i j : ℕ} (hi : i < r) (hj : j < c) : (of r c f).entry i j = f i j := by
  rw [entry, of]; simp only
  rw [List.getD_eq_getElem _ _ (by simpa using hi), List.getElem_map, List.getElem_range, digits_at]; simp [hj]

end Table

/-- Two lists out of one: `true` is for the first. -/
def deal {α : Type} : List Bool → List α → List α × List α
  | b :: g, a :: l => if b then (a :: (deal g l).1, (deal g l).2) else ((deal g l).1, a :: (deal g l).2)
  | _, l => (l, [])
theorem deal_perm {α : Type} : ∀ (g : List Bool) (l : List α), ((deal g l).1 ++ (deal g l).2).Perm l
  | [], l => by simp [deal]
  | _ :: _, [] => by simp [deal]
  | b :: g, a :: l => by
    have ih := deal_perm g l
    cases b
    · exact (List.perm_middle).trans (ih.cons a)
    · exact ih.cons a

variable (c : Sheet n k)
/-- All checks of a sheet. -/
theorem Sheet.every_eq (l : c.S.length = n - k) : c.code.every = (c.S ++ c.T).map Word.pauli := by
  rw [Code.every, List.map_append]; congr 1
  refine List.ext_getElem (by simp [l]) fun i a b => ?_
  simp only [List.getElem_ofFn, List.getElem_map, code]; rw [List.getD_eq_getElem]

theorem Pauli.ofX_word {a : ℕ} (h : a < 2 ^ n) : (⟨0, .ofNat n a, 0⟩ : Word n).pauli = .ofX a := by
  simp only [Word.pauli, Pauli.ofX, Pauli.mk.injEq, true_and]
  exact ⟨funext fun q => by simp [bits, Nat.mod_eq_of_lt h], funext fun q => by simp [bits]⟩
theorem Pauli.ofZ_word {a : ℕ} (h : a < 2 ^ n) : (⟨0, 0, .ofNat n a⟩ : Word n).pauli = .ofZ a := by
  simp only [Word.pauli, Pauli.ofZ, Pauli.mk.injEq, true_and]
  exact ⟨funext fun q => by simp [bits], funext fun q => by simp [bits, Nat.mod_eq_of_lt h]⟩

/-- Are the checks of the sheet the rows of the matrices?  `g` says which rows are the independent checks. -/
def Sheet.ofRows (A B : Table) (g : List Bool) : Bool :=
  decide (A.cols = n) && decide (B.cols = n) && decide (c.S.length = n - k) && (A.rows ++ B.rows).all (fun a => decide (a < 2 ^ n)) &&
  decide (deal g (A.rows.map (fun a => (⟨0, .ofNat n a, 0⟩ : Word n)) ++ B.rows.map fun b => ⟨0, 0, .ofNat n b⟩) = (c.S, c.T))

/-- C-rows: compare the checks with the rows of the matrices, one by one. -/
theorem Sheet.C_rows (A B : Table) (g : List Bool) (h : c.ofRows A B g = true) : c.code.Rows A B := by
  simp only [ofRows, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_append] at h
  obtain ⟨⟨⟨⟨a, b⟩, l⟩, small⟩, e⟩ := h
  refine ⟨a, b, ?_⟩
  have p := (deal_perm g (A.rows.map (fun a => (⟨0, .ofNat n a, 0⟩ : Word n)) ++ B.rows.map fun b => ⟨0, 0, .ofNat n b⟩)).map Word.pauli
  rw [e, List.map_append, List.map_append, List.map_map, List.map_map] at p
  rw [c.every_eq l, List.map_append]
  refine p.trans (List.Perm.of_eq (congrArg₂ _ ?_ ?_))
  · exact List.map_congr_left fun a m => Pauli.ofX_word (small a (.inl m))
  · exact List.map_congr_left fun a m => Pauli.ofZ_word (small a (.inr m))

end LogicalQ
