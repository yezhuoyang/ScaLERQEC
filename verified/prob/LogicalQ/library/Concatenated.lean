import LogicalQ.library.Parts
import LogicalQ.Term
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.List.GetD
/-!
# A code inside a code

`C ∘ D`: every qubit of `C` is the logical qubit of a block of `D`.  The checks are those of `D` in every block, and those of `C` with X̄, Z̄ of `D` in the place of X, Z.
This page defines that code, `Concatenated.code`, and proves, for all codes `C` and `D`:

* it is a code with the logical qubits of `C`;
* if the distances are at least `c` and `d`, then its distance is at least `c·d`.

The reason: an error that no check sees in a block, on fewer than `d` of its qubits, does nothing to the logical qubit of this block.  So an error on fewer than `c·d` qubits changes fewer than
`c` of the qubits of `C`.
-/
namespace LogicalQ.Concatenated
open Finset Matrix
variable {m n k : ℕ}

/-! ## The code -/

/-- Qubit `r` of block `b` has the number `n·b + r`. -/
abbrev place : Fin m × Fin n ≃ Fin (m * n) := finProdFinEquiv

/-- `p b` on the block `b`, for all blocks -/
def all (p : Fin m → Pauli n) : Pauli (m * n) :=
  ⟨∑ b, (p b).a, fun q => (p (place.symm q).1).x (place.symm q).2, fun q => (p (place.symm q).1).z (place.symm q).2⟩

/-- `p` on the block `b` -/
def at' (b : Fin m) (p : Pauli n) : Pauli (m * n) := all fun c => if c = b then p else .one

/-- X̄^x·Z̄^z -/
def letter (X Z : Pauli n) (x z : ZMod 2) : Pauli n := (if x = 0 then .one else X).mul (if z = 0 then .one else Z)

/-- `P` with X̄ and Z̄ of the blocks in the place of X and Z -/
def inner (X Z : Pauli n) (P : Pauli m) : Pauli (m * n) :=
  let p := all fun b => letter X Z (P.x b) (P.z b)
  { p with a := P.a + p.a }

/-- Two kinds of checks: number `r` of block `b`, and number `s` of the outer code -/
abbrev Kind (m n k : ℕ) := (Fin m × Fin (n - 1)) ⊕ Fin (m - k)
def kind (h : m * n - k = m * (n - 1) + (m - k)) : Fin (m * n - k) ≃ Kind m n k :=
  (finCongr h).trans (finSumFinEquiv.symm.trans (Equiv.sumCongr finProdFinEquiv.symm (Equiv.refl _)))

variable (C : Code m k) (D : Code n 1)

/-- `P` with the logical operators of `D` in the place of X and Z -/
abbrev up (P : Pauli m) : Pauli (m * n) := inner (D.X 0) (D.Z 0) P
def check : Kind m n k → Pauli (m * n)
  | .inl (b, r) => at' b (D.S r)
  | .inr s => up D (C.S s)

/-- **`C ∘ D`**: first the checks of every block, and then those of `C`. -/
def code (h : m * n - k = m * (n - 1) + (m - k)) : Code (m * n) k where
  S i := check C D (kind h i)
  X j := up D (C.X j)
  Z j := up D (C.Z j)
  T := (List.finRange m).flatMap (fun b => D.T.map (at' b)) ++ C.T.map (up D)

theorem sizes (o : k ≤ m) (i : 1 ≤ n) : m * n - k = m * (n - 1) + (m - k) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le i
  rw [Nat.add_sub_cancel_left, Nat.mul_add, Nat.mul_one]; omega

/-! ## Products -/

theorem twice_sum {ι : Type} (s : Finset ι) (f : ι → ZMod 2) : twice (∑ i ∈ s, f i) = ∑ i ∈ s, twice (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [twice]
  | insert a s h ih => rw [sum_insert h, sum_insert h, twice_add, ih]

/-- A sum over all qubits, block by block -/
theorem dot_all (u v : Fin (m * n) → ZMod 2) : u ⬝ᵥ v = ∑ b, (fun r => u (place (b, r))) ⬝ᵥ fun r => v (place (b, r)) := by
  simp only [dotProduct]
  rw [← Equiv.sum_comp place, Fintype.sum_prod_type]

theorem all_mul (p q : Fin m → Pauli n) : (all p).mul (all q) = all fun b => (p b).mul (q b) := by
  simp only [Pauli.mul, all, dot_all, Equiv.symm_apply_apply, twice_sum, sum_add_distrib]; rfl
theorem all_one : all (fun _ : Fin m => (Pauli.one : Pauli n)) = .one := by simp only [all, Pauli.one, sum_const_zero]; rfl

theorem at_mul (b : Fin m) (p q : Pauli n) : (at' b p).mul (at' b q) = at' b (p.mul q) := by
  rw [at', at', all_mul, at']; congr 1; funext c; split
  · rfl
  · exact Pauli.one_mul _
theorem at_one (b : Fin m) : at' b (Pauli.one : Pauli n) = .one := by
  rw [at', ← all_one]; congr 1; funext c; split <;> rfl

/-- What `D` has to be: X̄ and Z̄ are observables that anticommute. -/
structure Pair (X Z : Pauli n) : Prop where
  xx : X.mul X = .one
  zz : Z.mul Z = .one
  xz : Z.mul X = (X.mul Z).neg

theorem neg_mul (p q : Pauli n) : p.neg.mul q = (p.mul q).neg := by simp only [Pauli.mul, Pauli.neg, Pauli.mk.injEq, and_true]; ring
theorem mul_neg (p q : Pauli n) : p.mul q.neg = (p.mul q).neg := by simp only [Pauli.mul, Pauli.neg, Pauli.mk.injEq, and_true]; ring

/-- `i^a p` -/
def turned (a : ZMod 4) (p : Pauli n) : Pauli n := { p with a := a + p.a }
theorem turned_zero (p : Pauli n) : turned 0 p = p := by simp [turned]
theorem turned_two (p : Pauli n) : turned 2 p = p.neg := by simp [turned, Pauli.neg, add_comm]
theorem turned_mul (a b : ZMod 4) (p q : Pauli n) : (turned a p).mul (turned b q) = turned (a + b) (p.mul q) := by
  simp only [turned, Pauli.mul, Pauli.mk.injEq, and_true]; ring
theorem turned_turned (a b : ZMod 4) (p : Pauli n) : turned a (turned b p) = turned (a + b) p := by simp [turned, add_assoc]
theorem all_turned (a : Fin m → ZMod 4) (p : Fin m → Pauli n) : (all fun b => turned (a b) (p b)) = turned (∑ b, a b) (all p) := by
  simp only [turned, all, sum_add_distrib]

theorem letter_mul {X Z : Pauli n} (h : Pair X Z) (x z x' z' : ZMod 2) :
    (letter X Z x z).mul (letter X Z x' z') = turned (twice (z * x')) (letter X Z (x + x') (z + z')) := by
  have two : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
  have o : (1 : ZMod 2) ≠ 0 := by decide
  have s : (1 : ZMod 2) + 1 = 0 := by decide
  have t0 : twice 0 = 0 := by decide
  have t1 : twice 1 = 2 := by decide
  have xxz : ∀ p : Pauli n, X.mul (X.mul p) = p := fun p => by rw [← Pauli.mul_assoc, h.xx, Pauli.one_mul]
  have zxp : ∀ p : Pauli n, Z.mul (X.mul p) = (X.mul (Z.mul p)).neg := fun p => by
    rw [← Pauli.mul_assoc, h.xz, neg_mul, Pauli.mul_assoc]
  rcases two x with rfl | rfl <;> rcases two z with rfl | rfl <;> rcases two x' with rfl | rfl <;> rcases two z' with rfl | rfl <;>
    simp only [letter, if_true, if_neg o, s, add_zero, zero_add, mul_zero, mul_one, t0, t1, turned_zero, turned_two, Pauli.one_mul,
      Pauli.mul_one, Pauli.mul_assoc, h.xx, h.zz, h.xz, xxz, zxp, mul_neg]

theorem inner_eq (X Z : Pauli n) (P : Pauli m) : inner X Z P = turned P.a (all fun b => letter X Z (P.x b) (P.z b)) := rfl

/-- **Products stay products.** -/
theorem inner_mul {X Z : Pauli n} (h : Pair X Z) (P Q : Pauli m) : (inner X Z P).mul (inner X Z Q) = inner X Z (P.mul Q) := by
  simp only [inner_eq, turned_mul, all_mul, letter_mul h, all_turned, turned_turned, ← twice_sum]
  rfl
theorem inner_one (X Z : Pauli n) : inner X Z (Pauli.one : Pauli m) = .one := by
  rw [inner_eq, ← all_one]; simp [Pauli.one, letter, Pauli.mul, turned, twice]

theorem foldr_map {p : ℕ} (f : Pauli p → Pauli (m * n)) (one : f .one = .one) (mul : ∀ a b, (f a).mul (f b) = f (a.mul b)) (l : List (Pauli p)) :
    f (l.foldr Pauli.mul .one) = (l.map f).foldr Pauli.mul .one := by
  induction l with
  | nil => exact one
  | cons a l ih => rw [List.foldr_cons, List.map_cons, List.foldr_cons, ← ih, mul]

/-! ## What an error does to the blocks -/

/-- 1 if the two operators anticommute -/
def meets (p q : Pauli n) : ZMod 2 := p.z ⬝ᵥ q.x + q.z ⬝ᵥ p.x
theorem meets_zero {p q : Pauli n} : meets p q = 0 ↔ p.comm q = true := by
  rw [meets, CharTwo.add_eq_zero, Pauli.comm, decide_eq_true_eq]
theorem meets_mul (p p' q : Pauli n) : meets (p.mul p') q = meets p q + meets p' q := by
  simp only [meets, Pauli.mul, add_dotProduct, dotProduct_add]; abel
theorem meets_one (q : Pauli n) : meets .one q = 0 := by simp [meets, Pauli.one]
theorem meets_swap (p q : Pauli n) : meets p q = meets q p := add_comm _ _

/-- The part of an error in the block `b` -/
def part (e : Pauli (m * n)) (b : Fin m) : Pauli n := ⟨0, fun r => e.x (place (b, r)), fun r => e.z (place (b, r))⟩

theorem meets_all (p : Fin m → Pauli n) (e : Pauli (m * n)) : meets (all p) e = ∑ b, meets (p b) (part e b) := by
  simp only [meets, all, dot_all, Equiv.symm_apply_apply, part, sum_add_distrib]
theorem meets_at (b : Fin m) (p : Pauli n) (e : Pauli (m * n)) : meets (at' b p) e = meets p (part e b) := by
  rw [at', meets_all, sum_eq_single b (fun c _ h => by rw [if_neg h, meets_one]) (by simp), if_pos rfl]

/-- What an error does to the qubits of the outer code: X if it anticommutes with Z̄ of the block, Z if with X̄ -/
def above (X Z : Pauli n) (e : Pauli (m * n)) : Pauli m := ⟨0, fun b => meets Z (part e b), fun b => meets X (part e b)⟩

theorem meets_letter (X Z e : Pauli n) (x z : ZMod 2) : meets (letter X Z x z) e = x * meets X e + z * meets Z e := by
  have two : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
  have o : (1 : ZMod 2) ≠ 0 := by decide
  rw [letter, meets_mul]
  rcases two x with rfl | rfl <;> rcases two z with rfl | rfl <;> simp only [if_true, if_neg o, meets_one, zero_mul, one_mul]
/-- **Whether `P` with X̄ and Z̄ inside sees an error: this is seen on the outer code.** -/
theorem meets_inner (X Z : Pauli n) (P : Pauli m) (e : Pauli (m * n)) : meets (inner X Z P) e = meets P (above X Z e) := by
  have : meets (inner X Z P) e = meets (all fun b => letter X Z (P.x b) (P.z b)) e := rfl
  rw [this, meets_all, sum_congr rfl fun b _ => meets_letter X Z (part e b) (P.x b) (P.z b), sum_add_distrib, add_comm, meets]
  congr 1; exact sum_congr rfl fun b _ => mul_comm _ _

theorem part_at (b c : Fin m) (p : Pauli n) : (part (at' b p) c).x = (if c = b then p else .one).x ∧ (part (at' b p) c).z = (if c = b then p else .one).z := by
  simp only [part, at', all, Equiv.symm_apply_apply, and_self]
theorem meets_same {p q q' : Pauli n} (x : q.x = q'.x) (z : q.z = q'.z) : meets p q = meets p q' := by simp only [meets, x, z]
theorem meets_part_at (p q : Pauli n) (b c : Fin m) : meets p (part (at' b q) c) = if c = b then meets p q else 0 := by
  rw [meets_same (part_at b c q).1 (part_at b c q).2]; split
  · rfl
  · rw [meets_swap, meets_one]
theorem meets_part_inner (p X Z : Pauli n) (P : Pauli m) (c : Fin m) :
    meets p (part (inner X Z P) c) = P.x c * meets p X + P.z c * meets p Z := by
  have : meets p (part (inner X Z P) c) = meets p (letter X Z (P.x c) (P.z c)) := meets_same
    (by simp only [part, inner, all, Equiv.symm_apply_apply]) (by simp only [part, inner, all, Equiv.symm_apply_apply])
  rw [this, meets_swap, meets_letter, meets_swap X, meets_swap Z]

/-! ## `C ∘ D` is a code -/

section
variable {C : Code m k} {D : Code n 1}

/-- What `⟦n, k⟧` says, in the form that is used here -/
def Sound {n k : ℕ} (C : Code n k) : Prop := C.Commute ∧ C.Count ∧ C.Logical
theorem _root_.LogicalQ.Code.Is.sound {n k d : ℕ} {C : Code n k} (h : C.Is d) : Sound C := ⟨h.commute, h.count, h.logical⟩

theorem pair (i : Sound D) : Pair (D.X 0) (D.Z 0) where
  xx := of_decide_eq_true (i.2.2.1 0).1
  zz := of_decide_eq_true (i.2.2.1 0).2
  xz := by
    have h : ¬((D.X 0).comm (D.Z 0) = true) := fun h => (i.2.2.2.2 0 0).2.2.1 h rfl
    simp only [Pauli.comm, decide_eq_true_eq] at h
    simp only [Pauli.mul, Pauli.neg, twice_ne (Ne.symm h), Pauli.mk.injEq]
    exact ⟨by ring, add_comm _ _, add_comm _ _⟩

theorem meets_xz (i : Sound D) : meets (D.Z 0) (D.X 0) = 1 ∧ meets (D.X 0) (D.Z 0) = 1 := by
  have h : ¬meets (D.X 0) (D.Z 0) = 0 := fun h => (i.2.2.2.2 0 0).2.2.1 (meets_zero.1 h) rfl
  have one : ∀ a : ZMod 2, a ≠ 0 → a = 1 := by decide
  exact ⟨by rw [meets_swap]; exact one _ h, one _ h⟩
theorem meets_self (p : Pauli n) : meets p p = 0 := CharTwo.add_self_eq_zero _

/-- Checks of the blocks do nothing to the outer code, and an operator of the outer code is seen there as itself. -/
theorem above_at (b : Fin m) {p : Pauli n} (x : (D.X 0).comm p = true) (z : (D.Z 0).comm p = true) (P : Pauli m) :
    meets P (above (D.X 0) (D.Z 0) (at' b p)) = 0 := by
  have e : above (D.X 0) (D.Z 0) (at' b p) = .one := by
    simp only [above, meets_part_at, meets_zero.2 x, meets_zero.2 z, ite_self]; rfl
  rw [e, meets_swap, meets_one]
theorem above_up (i : Sound D) (P Q : Pauli m) : meets P (above (D.X 0) (D.Z 0) (up D Q)) = meets P Q := by
  refine meets_same ?_ ?_ <;> funext c <;> simp only [above, meets_part_inner, meets_self, (meets_xz i).1, (meets_xz i).2, mul_zero, mul_one, add_zero, zero_add]

theorem up_up (i : Sound D) (P Q : Pauli m) : (up D P).comm (up D Q) = P.comm Q := by
  rw [Bool.eq_iff_iff, ← meets_zero, ← meets_zero, meets_inner, above_up i]
theorem up_at (i : Sound D) (P : Pauli m) (b : Fin m) {p : Pauli n} (x : (D.X 0).comm p = true) (z : (D.Z 0).comm p = true) :
    (up D P).comm (at' b p) = true := by rw [← meets_zero, meets_inner, above_at b x z]
theorem at_up (b : Fin m) {p : Pauli n} (x : p.comm (D.X 0) = true) (z : p.comm (D.Z 0) = true) (P : Pauli m) :
    (at' b p).comm (up D P) = true := by
  rw [← meets_zero, meets_at, meets_part_inner, meets_zero.2 x, meets_zero.2 z, mul_zero, mul_zero, add_zero]
theorem at_at (b c : Fin m) (p q : Pauli n) (h : b = c → p.comm q = true) : (at' b p).comm (at' c q) = true := by
  rw [← meets_zero, meets_at, meets_part_at]; split
  · rename_i e; exact meets_zero.2 (h e)
  · rfl

theorem good_up (i : Sound D) {P : Pauli m} (h : P.good = true) : (up D P).good = true := by
  refine decide_eq_true ?_
  rw [inner_mul (pair i), of_decide_eq_true h, inner_one]
theorem good_at (b : Fin m) {p : Pauli n} (h : p.good = true) : (at' b p).good = true := by
  refine decide_eq_true ?_
  rw [at_mul, of_decide_eq_true h, at_one]

theorem commute (o : Sound C) (i : Sound D) (h) : (code C D h).Commute := by
  have good : ∀ a, (check C D a).good = true := by
    rintro (⟨b, r⟩ | s)
    · exact good_at b (i.1.1 r)
    · exact good_up i (o.1.1 s)
  have comm : ∀ a a', (check C D a).comm (check C D a') = true := by
    rintro (⟨b, r⟩ | s) (⟨b', r'⟩ | s')
    · exact at_at b b' _ _ fun _ => i.1.2 r r'
    · exact at_up b (i.2.2.2.1 r 0).1 (i.2.2.2.1 r 0).2 _
    · exact up_at i _ b' (by rw [Pauli.comm_swap]; exact (i.2.2.2.1 r' 0).1) (by rw [Pauli.comm_swap]; exact (i.2.2.2.1 r' 0).2)
    · rw [check, check, up_up i]; exact o.1.2 s s'
  exact ⟨fun a => good _, fun a a' => comm _ _⟩

theorem logical (o : Sound C) (i : Sound D) (h) : (code C D h).Logical := by
  refine ⟨fun j => ⟨good_up i (o.2.2.1 j).1, good_up i (o.2.2.1 j).2⟩, fun a j => ?_, fun j j' => ?_⟩
  · show (check C D (kind h a)).comm _ = true ∧ (check C D (kind h a)).comm _ = true
    rcases kind h a with ⟨b, r⟩ | s
    · exact ⟨at_up b (i.2.2.2.1 r 0).1 (i.2.2.2.1 r 0).2 _, at_up b (i.2.2.2.1 r 0).1 (i.2.2.2.1 r 0).2 _⟩
    · exact ⟨(up_up i _ _).trans (o.2.2.2.1 s j).1, (up_up i _ _).trans (o.2.2.2.1 s j).2⟩
  · show (up D _).comm (up D _) = true ∧ (up D _).comm (up D _) = true ∧ ((up D _).comm (up D _) = true ↔ _)
    rw [up_up i, up_up i, up_up i]; exact o.2.2.2.2 j j'

/-- An error that only check `r` of `D` sees, and that changes nothing else -/
theorem alone (i : Sound D) (r : Fin (n - 1)) : ∃ e : Pauli n, (∀ r', (D.S r').comm e = true ↔ r' ≠ r) ∧ (D.X 0).comm e = true ∧ (D.Z 0).comm e = true := by
  obtain ⟨e, he⟩ := i.2.1.2.1 r
  let f := e.mul (letter (D.X 0) (D.Z 0) (meets (D.Z 0) e) (meets (D.X 0) e))
  have m : ∀ p, meets p f = meets p e + (meets (D.Z 0) e * meets p (D.X 0) + meets (D.X 0) e * meets p (D.Z 0)) := fun p => by
    rw [meets_swap, meets_mul, meets_letter, meets_swap e, meets_swap (D.X 0) p, meets_swap (D.Z 0) p]
  have x := meets_xz i
  refine ⟨f, fun r' => ?_, meets_zero.1 ?_, meets_zero.1 ?_⟩
  · rw [← he r', ← meets_zero, ← meets_zero, m, meets_zero.2 (i.2.2.2.1 r' 0).1, meets_zero.2 (i.2.2.2.1 r' 0).2, mul_zero, mul_zero, add_zero, add_zero]
  · rw [m, meets_self, x.2, mul_zero, zero_add, mul_one]; exact CharTwo.add_self_eq_zero _
  · rw [m, meets_self, x.1, mul_zero, add_zero, mul_one]; exact CharTwo.add_self_eq_zero _

theorem count (o : Sound C) (i : Sound D) (h) : (code C D h).Count := by
  have size : k ≤ m * n := o.2.1.1.trans (Nat.le_mul_of_pos_right m i.2.1.1)
  have free : ∀ a, ∃ e : Pauli (m * n), ∀ a', (check C D a').comm e = true ↔ a' ≠ a := by
    rintro (⟨b, r⟩ | s)
    · obtain ⟨e, he, x, z⟩ := alone i r
      refine ⟨at' b e, ?_⟩
      rintro (⟨b', r'⟩ | s')
      · rw [check, ← meets_zero, meets_at, meets_part_at]
        by_cases c : b' = b
        · subst c; rw [if_pos rfl, meets_zero, he r']; simp
        · rw [if_neg c]; simp [c]
      · exact iff_of_true (up_at i _ b x z) (by simp)
    · obtain ⟨e, he⟩ := o.2.1.2.1 s
      refine ⟨up D e, ?_⟩
      rintro (⟨b', r'⟩ | s')
      · exact iff_of_true (at_up b' (i.2.2.2.1 r' 0).1 (i.2.2.2.1 r' 0).2 _) (by simp)
      · rw [check, up_up i, he s']; simp
  refine ⟨size, fun a => ?_, fun t mt => ?_⟩
  · obtain ⟨e, he⟩ := free (kind h a)
    exact ⟨e, fun a' => (he _).trans (not_congr (kind h).apply_eq_iff_eq)⟩
  · have back : ∀ (l : List (Kind m n k)), ((l.map (kind h).symm).map (code C D h).S) = l.map (check C D) := fun l => by
      rw [List.map_map]; exact List.map_congr_left fun a _ => by simp [code]
    rcases List.mem_append.1 mt with mt | mt
    · obtain ⟨b, -, mt⟩ := List.mem_flatMap.1 mt
      obtain ⟨t, ht, rfl⟩ := List.mem_map.1 mt
      obtain ⟨l, rfl⟩ := i.2.1.2.2 t ht
      refine ⟨(l.map fun r => (Sum.inl (b, r) : Kind m n k)).map (kind h).symm, ?_⟩
      rw [back, foldr_map (at' b) (at_one b) (at_mul b), List.map_map, List.map_map]; rfl
    · obtain ⟨t, ht, rfl⟩ := List.mem_map.1 mt
      obtain ⟨l, rfl⟩ := o.2.1.2.2 t ht
      refine ⟨(l.map fun s => (Sum.inr s : Kind m n k)).map (kind h).symm, ?_⟩
      rw [back, foldr_map (up D) (inner_one _ _) (inner_mul (pair i)), List.map_map, List.map_map]; rfl

/-- **`C ∘ D` is a code with the logical qubits of `C`.** -/
theorem sound (o : Sound C) (i : Sound D) (h) : Sound (code C D h) := ⟨commute o i h, count o i h, logical o i h⟩

/-! ## The distance -/

theorem weight_sum (e : Pauli n) : e.weight = ∑ q, if e.x q ≠ 0 ∨ e.z q ≠ 0 then 1 else 0 := by rw [Pauli.weight, card_filter]
theorem weight_parts (e : Pauli (m * n)) : e.weight = ∑ b, (part e b).weight := by
  simp only [weight_sum]; rw [← Equiv.sum_comp place, Fintype.sum_prod_type]; rfl

/-- Every block that an error changes has at least `d` of its qubits. -/
theorem above_weight {d : ℕ} (i : D.AtLeast d) {e : Pauli (m * n)} (s : ∀ b r, (D.S r).comm (part e b) = true) :
    (above (D.X 0) (D.Z 0) e).weight * d ≤ e.weight := by
  rw [weight_sum, sum_mul, weight_parts]
  refine sum_le_sum fun b _ => ?_
  split
  · rename_i h
    rw [one_mul]; by_contra c
    have := i (part e b) (not_le.1 c) (s b) 0
    exact h.elim (fun h => h (meets_zero.2 this.2)) fun h => h (meets_zero.2 this.1)
  · rw [zero_mul]; exact Nat.zero_le _

/-- **The distance is at least the product of the two distances.** -/
theorem lower {c d : ℕ} (o : C.AtLeast c) (i : D.AtLeast d) (h) : (code C D h).AtLeast (c * d) := by
  intro e w s j
  have s : ∀ a, (check C D a).comm e = true := fun a => by simpa [code] using s ((kind h).symm a)
  have inside : ∀ b r, (D.S r).comm (part e b) = true := fun b r => by
    have := s (.inl (b, r)); rwa [check, ← meets_zero, meets_at, meets_zero] at this
  have outside : ∀ r, (C.S r).comm (above (D.X 0) (D.Z 0) e) = true := fun r => by
    have := s (.inr r); rwa [check, ← meets_zero, meets_inner, meets_zero] at this
  have less : (above (D.X 0) (D.Z 0) e).weight < c := lt_of_mul_lt_mul_right ((above_weight i inside).trans_lt w) (Nat.zero_le d)
  have := o _ less outside j
  simp only [code, ← meets_zero, meets_inner]
  exact ⟨meets_zero.2 this.1, meets_zero.2 this.2⟩

/-- An error of the outer code, made of X̄ and Z̄ of the blocks: so the distance is at most its number of qubits. -/
theorem upper (i : Sound D) {d : ℕ} (e : Pauli m) (s : ∀ r, (C.S r).comm e = true) (j : Fin k) (l : ¬((C.X j).comm e = true ∧ (C.Z j).comm e = true))
    (w : (up D e).weight ≤ d) (h) : (code C D h).AtMost d := by
  refine ⟨up D e, w, fun a => ?_, j, ?_⟩
  · show (check C D (kind h a)).comm _ = true
    rcases kind h a with ⟨b, r⟩ | s'
    · exact at_up b (i.2.2.2.1 r 0).1 (i.2.2.2.1 r 0).2 _
    · exact (up_up i _ _).trans (s s')
  · simp only [code, up_up i]; exact l

/-! ## Weights -/

theorem at_weight (b : Fin m) (p : Pauli n) : (at' b p).weight = p.weight := by
  have : ∀ c, (part (at' b p) c).weight = if c = b then p.weight else 0 := fun c => by
    have e := part_at b c p
    rw [Pauli.weight]; simp only [e.1, e.2]; split
    · rfl
    · simp [Pauli.one]
  rw [weight_parts, sum_congr rfl fun c _ => this c, sum_ite_eq' univ b, if_pos (mem_univ _)]

/-- For every qubit of `P` with X the qubits of X̄, with Z those of Z̄, with Y those of X̄·Z̄ -/
theorem up_weight (P : Pauli m) : (up D P).weight = ∑ b, (letter (D.X 0) (D.Z 0) (P.x b) (P.z b)).weight := by
  rw [weight_parts]; refine sum_congr rfl fun b _ => ?_
  rw [Pauli.weight, Pauli.weight]; simp only [part, inner, all, Equiv.symm_apply_apply]

/-- If `P` has only X, it is on as many qubits as its X̄ together. -/
theorem up_weight_x {P : Pauli m} (z : P.z = 0) : (up D P).weight ≤ P.weight * (D.X 0).weight := by
  rw [up_weight, weight_sum, sum_mul]; refine sum_le_sum fun b _ => ?_
  simp only [letter, z, Pi.zero_apply, if_true, Pauli.mul_one, ne_eq, not_true, or_false]
  by_cases h : P.x b = 0 <;> simp [h, Pauli.weight, Pauli.one]
/-- The same for Z -/
theorem up_weight_z {P : Pauli m} (x : P.x = 0) : (up D P).weight ≤ P.weight * (D.Z 0).weight := by
  rw [up_weight, weight_sum, sum_mul]; refine sum_le_sum fun b _ => ?_
  simp only [letter, x, Pi.zero_apply, if_true, Pauli.one_mul, ne_eq, not_true, false_or]
  by_cases h : P.z b = 0 <;> simp [h, Pauli.weight, Pauli.one]

/-- Two short operators X̄ make a short one, so the distance is at most the product. -/
theorem short {c d : ℕ} (o : C.Short c) (s : D.Short d) (h) : (code C D h).Short (c * d) := by
  obtain ⟨j, z, w⟩ := o; obtain ⟨j', z', w'⟩ := s
  obtain rfl : j' = 0 := Subsingleton.elim _ _
  refine ⟨j, ?_, (up_weight_x z).trans (Nat.mul_le_mul w w')⟩
  funext q; simp only [code, inner, all, letter, z, Pi.zero_apply, if_true, Pauli.mul_one]; split <;> simp [z', Pauli.one]
theorem Short.upper {n k : ℕ} {C : Code n k} (o : Sound C) {d w : ℕ} (s : C.Short d) (l : d ≤ w) : C.AtMost w := by
  obtain ⟨j, -, w⟩ := s
  exact ⟨C.X j, w.trans l, fun i => (o.2.2.2.1 i j).1, j, fun q => (o.2.2.2.2 j j).2.2.1 ((Pauli.comm_swap ..).trans q.2) rfl⟩

theorem every_all {p : Pauli (m * n) → Prop} (a : ∀ b, ∀ s ∈ D.every, p (at' b s)) (u : ∀ s ∈ C.every, p (up D s)) (h) : ∀ s ∈ (code C D h).every, p s := by
  intro s ms
  rcases List.mem_append.1 ms with ms | ms
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 ms
    show p (check C D (kind h i))
    rcases kind h i with ⟨b, r⟩ | r
    · exact a b _ (List.mem_append_left _ ((List.mem_ofFn ..).2 ⟨r, rfl⟩))
    · exact u _ (List.mem_append_left _ ((List.mem_ofFn ..).2 ⟨r, rfl⟩))
  · rcases List.mem_append.1 ms with ms | ms
    · obtain ⟨b, -, ms⟩ := List.mem_flatMap.1 ms
      obtain ⟨t, mt, rfl⟩ := List.mem_map.1 ms
      exact a b t (List.mem_append_right _ mt)
    · obtain ⟨t, mt, rfl⟩ := List.mem_map.1 ms
      exact u t (List.mem_append_right _ mt)

theorem weight {w : ℕ} (i : D.Weight w) (o : ∀ s ∈ C.every, (up D s).weight ≤ w) (h) : (code C D h).Weight w :=
  every_all (fun b s ms => by rw [at_weight]; exact i s ms) o h

/-- X̄ has only X, and Z̄ only Z: then `C ∘ D` is CSS if both are. -/
theorem css (o : C.CSS) (i : D.CSS) (x : (D.X 0).z = 0) (z : (D.Z 0).x = 0) (h) : (code C D h).CSS := by
  refine every_all (fun b s ms => ?_) (fun s ms => ?_) h
  · refine (i s ms).imp (fun e => ?_) fun e => ?_ <;> funext q <;> simp only [at', all] <;> split <;> simp [e, Pauli.one]
  · refine (o s ms).imp (fun e => ?_) fun e => ?_ <;> funext q <;> simp only [inner, all, letter, e, Pi.zero_apply, if_true, Pauli.mul_one, Pauli.one_mul] <;>
      split <;> simp [x, z, Pauli.one]
end

/-! ## The same with words

`Listed.over` is what `C ∘ D` means for two codes that are written down.  `Sheet.over_code` says that this is the code from above. -/
section Words

/-- The numbers `g 0, g 1, …` side by side, with `n` bits for each one -/
def side (n : ℕ) (g : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | b + 1 => 2 ^ (n * b) * g b + side n g b
theorem side_right {g : ℕ → ℕ} (s : ∀ b, g b < 2 ^ n) : ∀ m, side n g m < 2 ^ (n * m) ∧ ∀ q < n * m, (side n g m).testBit q = (g (q / n)).testBit (q % n)
  | 0 => ⟨by simp [side], fun q h => absurd h (by simp)⟩
  | m + 1 => by
    obtain ⟨l, t⟩ := side_right s m
    have e : n * (m + 1) = n * m + n := Nat.mul_succ n m
    refine ⟨?_, fun q h => ?_⟩
    · rw [side, e, pow_add]
      calc _ < 2 ^ (n * m) * g m + 2 ^ (n * m) := Nat.add_lt_add_left l _
        _ = 2 ^ (n * m) * (g m + 1) := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ (s m)
    · rw [side, Nat.testBit_two_pow_mul_add _ l]
      split
      · rename_i c; exact t q c
      · rename_i c
        have c := not_lt.1 c
        have pos : 0 < n := Nat.pos_of_ne_zero fun z => by subst z; simp at h
        have d : q / n = m := Nat.div_eq_of_lt_le (by rw [Nat.mul_comm]; exact c) (by rw [Nat.mul_comm]; exact h)
        have r : q % n = q - n * m := by have := Nat.div_add_mod q n; rw [d] at this; omega
        rw [d, r]

/-- `p b` on the block `b`, for `m` blocks -/
def words (m : ℕ) (p : ℕ → Word n) : Word (m * n) :=
  ⟨((List.range m).map fun b => (p b).a).sum, .ofNat _ (side n (fun b => (p b).x.toNat) m), .ofNat _ (side n (fun b => (p b).z.toNat) m)⟩
theorem side_bits (g : ℕ → BitVec n) (q : Fin (m * n)) :
    bits (.ofNat (m * n) (side n (fun b => (g b).toNat) m)) q = bits (g (place.symm q).1) (place.symm q).2 := by
  obtain ⟨l, t⟩ := side_right (fun b => (g b).isLt) m
  have e : n * m = m * n := Nat.mul_comm n m
  rw [bits, bits, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by rw [← e]; exact l), t q (by rw [e]; exact q.isLt)]; rfl
theorem words_right (p : ℕ → Word n) : (words m p).pauli = all fun b : Fin m => (p b).pauli := by
  simp only [Word.pauli, words, all, Pauli.mk.injEq]
  refine ⟨?_, funext fun q => side_bits (fun b => (p b).x) q, funext fun q => side_bits (fun b => (p b).z) q⟩
  rw [← List.map_coe_finRange_eq_range, List.map_map, ← List.ofFn_eq_map, List.sum_ofFn]; rfl

/-- `p` on the block `b`: its bits are moved. -/
def wordAt (m b : ℕ) (p : Word n) : Word (m * n) := ⟨p.a, .ofNat _ (p.x.toNat <<< (n * b)), .ofNat _ (p.z.toNat <<< (n * b))⟩
theorem moved_bits (b : Fin m) (v : BitVec n) (q : Fin (m * n)) :
    bits (.ofNat (m * n) (v.toNat <<< (n * b.val))) q = if (place.symm q).1 = b then bits v (place.symm q).2 else 0 := by
  have e : (place.symm q).1.val = q.val / n := rfl
  have f : (place.symm q).2.val = q.val % n := rfl
  have d := Nat.div_add_mod q.val n
  have r : q.val % n < n := f ▸ (place.symm q).2.isLt
  rw [bits, BitVec.toNat_ofNat, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft]
  simp only [q.isLt, decide_true, Bool.true_and]
  by_cases h : (place.symm q).1 = b
  · have h' : q.val / n = b.val := by rw [← e, h]
    rw [h'] at d
    rw [if_pos h, bits, f, show q.val - n * b.val = q.val % n by omega]
    simp only [ge_iff_le, show n * b.val ≤ q.val by omega, decide_true, Bool.true_and]
  · have h' : q.val / n ≠ b.val := fun x => h (Fin.ext (e.trans x))
    rw [if_neg h, if_neg]
    simp only [Bool.and_eq_true, decide_eq_true_eq, not_and]
    intro le
    have more : b.val + 1 ≤ q.val / n := by
      have : b.val ≤ q.val / n := (Nat.le_div_iff_mul_le (by omega)).2 (by rw [Nat.mul_comm]; exact le)
      omega
    have : n * (b.val + 1) ≤ q.val := (Nat.mul_le_mul_left n more).trans (by omega)
    rw [Nat.mul_succ] at this
    rw [Nat.testBit_lt_two_pow (v.isLt.trans_le (Nat.pow_le_pow_right (by norm_num) (by omega)))]
    exact Bool.false_ne_true
theorem wordAt_right (b : Fin m) (p : Word n) : (wordAt m b p).pauli = at' b p.pauli := by
  refine Pauli.ext ?_ (funext fun q => ?_) (funext fun q => ?_)
  · show p.a = ∑ c, (if c = b then p.pauli else .one).a
    rw [Finset.sum_eq_single b (fun c _ h => by rw [if_neg h]; rfl) (fun h => absurd (mem_univ _) h), if_pos rfl]; rfl
  · refine (moved_bits b p.x q).trans ?_
    show _ = (if (place.symm q).1 = b then p.pauli else .one).x _
    split <;> rfl
  · refine (moved_bits b p.z q).trans ?_
    show _ = (if (place.symm q).1 = b then p.pauli else .one).z _
    split <;> rfl

/-- `P` with X̄ and Z̄ of the blocks in the place of X and Z -/
def wordUp (X Z : Word n) (P : Word m) : Word (m * n) :=
  let w := words m fun b => (cond (P.x.toNat.testBit b) X .one).mul (cond (P.z.toNat.testBit b) Z .one)
  ⟨P.a + w.a, w.x, w.z⟩
theorem wordUp_right (X Z : Word n) (P : Word m) : (wordUp X Z P).pauli = inner X.pauli Z.pauli P.pauli := by
  have e : (words m fun b => (cond (P.x.toNat.testBit b) X .one).mul (cond (P.z.toNat.testBit b) Z .one)).pauli =
      all fun b => letter X.pauli Z.pauli (P.pauli.x b) (P.pauli.z b) := by
    rw [words_right]; congr 1; funext b
    rw [Word.pauli_mul, letter]
    have o : (1 : ZMod 2) ≠ 0 := by decide
    congr 1 <;> simp only [Word.pauli, bits] <;> split <;> simp_all <;> exact Word.pauli_one
  rw [inner, ← e]; rfl
end Words
end LogicalQ.Concatenated

namespace LogicalQ
open Concatenated
variable {m n k : ℕ}

/-- What an operator of the outer code is in `outer ∘ inner` -/
abbrev upWord (m : ℕ) {n : ℕ} (X Z : List (Word n)) : Word m → Word (m * n) := wordUp (X.getD 0 ⟨0, 0, 0⟩) (Z.getD 0 ⟨0, 0, 0⟩)

/-- **`outer ∘ inner`, for two codes that are written down**: the checks of the inner code in every block, then the checks of the outer one with X̄ and Z̄ of the
blocks in the place of X and Z.  X̄ and Z̄ are those of the outer code, in the same way. -/
def Rows.over (outer inner : Rows) : List (List (Word (outer.k * inner.k))) :=
  let up := upWord outer.k inner.X inner.Z
  [(List.range outer.k).flatMap (fun b => inner.S.map (wordAt outer.k b)) ++ outer.S.map up, outer.X.map up, outer.Z.map up]

/-- The same for two sheets.  The independent checks come first. -/
def Sheet.over (outer : Sheet m k) (inner : Sheet n 1) : Sheet (m * n) k :=
  let up := upWord m inner.X inner.Z
  { S := (List.range (m * (n - 1))).map (fun i => wordAt m (i / (n - 1)) (inner.S.getD (i % (n - 1)) ⟨0, 0, 0⟩)) ++ outer.S.map up
    X := outer.X.map up
    Z := outer.Z.map up
    T := (List.range m).flatMap (fun b => inner.T.map (wordAt m b)) ++ outer.T.map up }

theorem Concatenated.getD_up (X Z : List (Word n)) (l : List (Word m)) (i : ℕ) :
    ((l.map (upWord m X Z)).getD i ⟨0, 0, 0⟩).pauli = Concatenated.inner (X.getD 0 ⟨0, 0, 0⟩).pauli (Z.getD 0 ⟨0, 0, 0⟩).pauli (l.getD i ⟨0, 0, 0⟩).pauli := by
  by_cases h : i < l.length
  · rw [List.getD_eq_getElem _ _ (by simpa using h), List.getD_eq_getElem _ _ h, List.getElem_map, wordUp_right]
  · have e : l.getD i ⟨0, 0, 0⟩ = ⟨0, 0, 0⟩ := List.getD_eq_default _ _ (Nat.le_of_not_lt h)
    have e' : (l.map (upWord m X Z)).getD i ⟨0, 0, 0⟩ = ⟨0, 0, 0⟩ := List.getD_eq_default _ _ (by rw [List.length_map]; exact Nat.le_of_not_lt h)
    rw [e, e']; exact Word.pauli_one.trans ((congrArg (inner _ _) Word.pauli_one).trans (inner_one _ _)).symm

/-- C-inside: the operators of this sheet are those of `C ∘ D`. -/
theorem Sheet.over_code (outer : Sheet m k) (inner : Sheet n 1) (h : m * n - k = m * (n - 1) + (m - k)) :
    (outer.over inner).code = Concatenated.code outer.code inner.code h := by
  have S : (outer.over inner).code.S = (Concatenated.code outer.code inner.code h).S := by
    funext i; obtain ⟨a, rfl⟩ := (kind h).symm.surjective i
    show (((outer.over inner).S.getD _ _ : Word (m * n))).pauli = Concatenated.check outer.code inner.code (kind h ((kind h).symm a))
    rw [Equiv.apply_symm_apply, Sheet.over]
    rcases a with ⟨b, r⟩ | s
    · have v : ((kind h).symm (.inl (b, r))).val = r.val + (n - 1) * b.val := rfl
      have pos : 0 < n - 1 := (Nat.zero_le _).trans_lt r.isLt
      have less : r.val + (n - 1) * b.val < m * (n - 1) := by
        have := Nat.mul_le_mul_right (n - 1) (Nat.succ_le_of_lt b.isLt)
        rw [Nat.succ_mul, Nat.mul_comm b.val] at this; have := r.isLt; omega
      rw [v, List.getD_append _ _ _ _ (by simpa using less), List.getD_eq_getElem _ _ (by simpa using less), List.getElem_map, List.getElem_range,
        Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt r.isLt, Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt r.isLt, wordAt_right]
      rfl
    · have v : ((kind h).symm (.inr s)).val = m * (n - 1) + s.val := rfl
      rw [v, List.getD_append_right _ _ _ _ (by simp), List.length_map, List.length_range, Nat.add_sub_cancel_left, getD_up]
      rfl
  have T : (outer.over inner).code.T = (Concatenated.code outer.code inner.code h).T := by
    simp only [Sheet.code, Sheet.over, Concatenated.code, List.map_append, List.map_flatMap, List.map_map, ← List.map_coe_finRange_eq_range, List.flatMap_map]
    congr 1
    · congr 1; funext b; exact List.map_congr_left fun p _ => wordAt_right b p
    · exact List.map_congr_left fun p _ => wordUp_right _ _ p
  have X : (outer.over inner).code.X = (Concatenated.code outer.code inner.code h).X := funext fun j => getD_up _ _ _ _
  have Z : (outer.over inner).code.Z = (Concatenated.code outer.code inner.code h).Z := funext fun j => getD_up _ _ _ _
  revert S T X Z
  generalize (outer.over inner).code = A; generalize Concatenated.code outer.code inner.code h = B
  cases A; cases B; rintro rfl rfl rfl rfl; rfl

/-! ## The rules for a code that is written down -/

/-- A sheet with the operators of `C ∘ D` -/
theorem Sheet.C_inside {c : Sheet (m * n) k} {outer : Sheet m k} {inner : Sheet n 1} (e : c.equal (outer.over inner) = true) (h : m * n - k = m * (n - 1) + (m - k)) :
    c.code = Concatenated.code outer.code inner.code h := Sheet.equal_right e ▸ outer.over_code inner h

/-- C-inside: the distance is at least the product. -/
theorem Code.AtLeast.inside {C : Code m k} {D : Code n 1} {c d w : ℕ} (o : C.AtLeast c) (i : D.AtLeast d) (l : w ≤ c * d) (h) :
    (Concatenated.code C D h).AtLeast w := fun e s => Concatenated.lower o i h e (s.trans_le l)
/-- C-inside: the distance is at most the product, if both codes have an X̄ on so many qubits. -/
theorem Code.AtMost.inside {C : Code m k} {D : Code n 1} {c d w : ℕ} (o : Sound C) (i : Sound D) (a : C.Short c) (b : D.Short d) (l : c * d ≤ w) (h) :
    (Concatenated.code C D h).AtMost w := Short.upper (sound o i h) (short a b h) l
end LogicalQ
