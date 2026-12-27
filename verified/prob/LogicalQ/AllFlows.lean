import LogicalQ.Hoare
import Mathlib.Data.Complex.BigOperators
/-!
# Every true specification has a proof

`Derivation.meets` and `H_lines`, `H_cases`, `H_never` say: what the checker accepts is true.  This file has the other direction, for
programs without recursion:

**`complete`: if a flow `A ↦ B` is true, then there is a proof with these three rules that the checker accepts.**

So whoever has a true specification of such a program and no proof has not searched enough; no rule is missing.  `Program.complete` says the
same for `Program.Meets`.  Nobody has to read this file.  What `complete` asks of a circuit is `Plain`: one command after the other, conditions
use only results that have a name, and the result of `q ← |0⟩` has none.

**The idea.**  Look at one course of events, with everything that is known about its named results.  For operators `A`, `W` let

    ⟨A, W⟩ = Σ trace((K A)† · W K),    the sum of all `K` that the program can have done in this course.

1. If `W` afterwards is `A` before, then `W K = K A`, so `⟨A, W⟩ > 0`, except if this course is not possible.
2. A step backwards over a measurement of `p` makes `W` to half of the sum of `W` and `± p W`.  If the sum has a positive real part, one of
   the two has, and the rule H-meas allows each of them.  So we find a way back with a positive number (`Facts.back`).
3. At the start this number is `trace(A† W')`.  It is positive only for `W' = A`, up to checks of the input (`same_up_to`).
4. If a course is not possible, there is a first measurement where the number for 1 becomes 0.  Then this result is certain, and the same
   steps backwards prove it (`Facts.never`).
-/
namespace LogicalQ
open Complex Circuit
variable {n : ℕ}

/-! ## Operators as long vectors -/

/-- The sum of `(K's entry)* · (L's entry)`, for all entries of two matrices -/
noncomputable def dot (K : Oper n) : Oper n →ₗ[ℂ] ℂ where
  toFun L := ∑ c, ∑ r, starRingEnd ℂ (K (Pi.single c 1) r) * L (Pi.single c 1) r
  map_add' L M := by simp only [LinearMap.add_apply, Pi.add_apply, mul_add, Finset.sum_add_distrib]
  map_smul' a L := by
    simp only [LinearMap.smul_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum, mul_left_comm, RingHom.id_apply]
theorem dot_eq (K L : Oper n) : dot K L = ∑ c, ∑ r, starRingEnd ℂ (K (Pi.single c 1) r) * L (Pi.single c 1) r := rfl

theorem dot_add_left (K L M : Oper n) : dot (K + L) M = dot K M + dot L M := by
  simp only [dot_eq, LinearMap.add_apply, Pi.add_apply, map_add, add_mul, Finset.sum_add_distrib]
theorem dot_smul_left (a : ℂ) (K L : Oper n) : dot (a • K) L = starRingEnd ℂ a * dot K L := by
  simp only [dot_eq, LinearMap.smul_apply, Pi.smul_apply, smul_eq_mul, map_mul, Finset.mul_sum, mul_assoc]

/-- An operator times itself is a real number, and it is only 0 for the operator 0. -/
theorem dot_self (K : Oper n) : ∃ r : ℝ, 0 ≤ r ∧ dot K K = r ∧ (r = 0 → K = 0) := by
  refine ⟨∑ c, ∑ r, normSq (K (Pi.single c 1) r), Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => normSq_nonneg _, ?_, fun h => ?_⟩
  · simp only [dot_eq, Complex.ofReal_sum, normSq_eq_conj_mul_self]
  · rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => normSq_nonneg _] at h
    refine LinearMap.pi_ext' fun c => LinearMap.ext_ring ?_
    have k := h c (Finset.mem_univ _)
    rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => normSq_nonneg _] at k
    exact funext fun r => normSq_eq_zero.1 (k r (Finset.mem_univ _))

theorem sign_real (b : ZMod 2) : starRingEnd ℂ (sign b) = sign b := by unfold sign; split <;> simp
theorem two_zero (v : Fin n → ZMod 2) : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
theorem twice_two (a : ZMod 2) : twice a + twice a = 0 := by revert a; decide

/-- An observable can go to the other side. -/
theorem dot_move {p : Pauli n} (g : p.good = true) (K L : Oper n) : dot (p.op * K) L = dot K (p.op * L) := by
  have s : starRingEnd ℂ (I ^ p.a.val) = I ^ p.a.val * sign (p.z ⬝ᵥ p.x) := by
    have e := congrArg Pauli.a (of_decide_eq_true g)
    simp only [Pauli.mul, Pauli.one] at e
    have four : ∀ (a : ZMod 4) (b : ZMod 2), a + a + twice b = 0 → a = 0 ∧ b = 0 ∨ a = 1 ∧ b = 1 ∨ a = 2 ∧ b = 0 ∨ a = 3 ∧ b = 1 := by decide
    rcases four _ _ e with ⟨a, b⟩ | ⟨a, b⟩ | ⟨a, b⟩ | ⟨a, b⟩ <;> rw [a, b] <;>
      simp [sign, show (1 : ZMod 4).val = 1 from rfl, show (2 : ZMod 4).val = 2 from rfl, show (3 : ZMod 4).val = 3 from rfl, pow_succ]
  simp only [dot_eq]; refine Finset.sum_congr rfl fun c _ => ?_
  rw [← Equiv.sum_comp (Equiv.addRight p.x)]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [Module.End.mul_apply, Pauli.op, LinearMap.coe_mk, AddHom.coe_mk, Equiv.coe_addRight, map_mul, sign_real, s]
  rw [add_assoc, two_zero, add_zero, dotProduct_add, sign_add]
  ring

/-- Only the operator 1 has something in common with 1. -/
theorem one_of_dot {p : Pauli n} (h : 0 < (dot 1 p.op).re) : p = .one := by
  have e : dot 1 p.op = ∑ c : Fin n → ZMod 2, I ^ p.a.val * sign (p.z ⬝ᵥ (c + p.x)) * (if p.x = 0 then 1 else 0) := by
    simp only [dot_eq, Module.End.one_apply, Pauli.op, LinearMap.coe_mk, AddHom.coe_mk]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_eq_single c (fun r _ h => by simp [Pi.single_eq_of_ne h]) (by simp)]
    simp [Pi.single_apply]
  rw [e] at h
  have x : p.x = 0 := by by_contra x; simp [x] at h
  simp only [x, add_zero, if_true, mul_one, ← Finset.mul_sum] at h
  have z : p.z = 0 := by
    by_contra z
    obtain ⟨q, hq⟩ := Function.ne_iff.1 z
    have one : p.z q = 1 := by revert hq; simp only [Pi.zero_apply]; generalize p.z q = b; revert b; decide
    have k := Equiv.sum_comp (Equiv.addRight (Pi.single q 1 : Fin n → ZMod 2)) fun c => sign (p.z ⬝ᵥ c)
    simp only [Equiv.coe_addRight, dotProduct_add, sign_add, dotProduct_single, one, mul_one, ← Finset.sum_mul] at k
    rw [show sign 1 = -1 by simp [sign]] at k
    rw [show ∑ c : Fin n → ZMod 2, sign (p.z ⬝ᵥ c) = 0 by linear_combination (-1 / 2 : ℂ) * k] at h
    simp at h
  have a : p.a = 0 := by
    simp only [z, zero_dotProduct, sign, if_true, Finset.sum_const, nsmul_eq_mul, mul_one] at h
    rw [mul_comm, ← nsmul_eq_mul, Complex.re_nsmul] at h
    generalize p.a = a at h
    have four : ∀ a : ZMod 4, a = 0 ∨ a = 1 ∨ a = 2 ∨ a = 3 := by decide
    rcases four a with rfl | rfl | rfl | rfl
    · rfl
    all_goals
      exfalso; revert h
      simp [show (1 : ZMod 4).val = 1 from rfl, show (2 : ZMod 4).val = 2 from rfl, show (3 : ZMod 4).val = 3 from rfl, pow_succ]
  exact Pauli.ext a x z

theorem near {a b : Pauli n} (g : a.good = true) (h : 0 < (dot a.op b.op).re) : b = a := by
  have e := one_of_dot (p := a.mul b) (by rw [op_mul, ← dot_move g, mul_one]; exact h)
  have g := of_decide_eq_true g
  simp only [Pauli.mul, Pauli.one, Pauli.mk.injEq] at e g
  have x : b.x = a.x := add_left_cancel (e.2.1.trans g.2.1.symm)
  have z : b.z = a.z := add_left_cancel (e.2.2.trans g.2.2.symm)
  refine Pauli.ext ?_ x z
  have := e.1.trans g.1.symm; rw [x] at this
  exact add_left_cancel (add_right_cancel this)

/-! ## Measurements -/

/-- What a measurement of `p` with the result `v` does -/
noncomputable def half (p : Pauli n) (v : Bool) : Oper n := (2 : ℂ)⁻¹ • (1 + (if v then -1 else 1 : ℂ) • p.op)

theorem mul_good {p : Pauli n} (g : p.good = true) (b : Pauli n) : p.mul (p.mul b) = b := by
  have g := of_decide_eq_true g
  simp only [Pauli.mul, Pauli.one, Pauli.mk.injEq] at g
  refine Pauli.ext ?_ ?_ ?_ <;> simp only [Pauli.mul]
  · rw [dotProduct_add, twice_add]; linear_combination g.1 + twice_two (p.z ⬝ᵥ b.x)
  · rw [← add_assoc, two_zero, zero_add]
  · rw [← add_assoc, two_zero, zero_add]

section Half
variable {p : Pauli n} (g : p.good = true) (v : Bool)
include g
theorem half_half : half p v * half p v = half p v := by
  have := op_good g
  simp only [half, smul_mul_smul_comm, mul_add, add_mul, mul_one, one_mul, this]
  cases v <;> simp only [if_true, Bool.false_eq_true, if_false] <;> module
theorem half_other : half p v * half p (!v) = 0 := by
  have := op_good g
  simp only [half, smul_mul_smul_comm, mul_add, add_mul, mul_one, one_mul, this]
  cases v <;> simp only [Bool.not_true, Bool.not_false, if_true, Bool.false_eq_true, if_false] <;> module
theorem dot_half (K L : Oper n) : dot (half p v * K) L = dot K (half p v * L) := by
  simp only [half, smul_mul_assoc, add_mul, one_mul, map_smul, map_add, dot_smul_left, dot_add_left, dot_move g, smul_eq_mul]
  cases v <;> simp [map_ofNat]
omit g in
theorem half_comm {q : Pauli n} (h : p.comm q = true) : q.op * half p v = half p v * q.op := by
  have := op_comm (p := p) (q := q); rw [if_pos h] at this
  simp only [half, smul_mul_assoc, mul_smul_comm, add_mul, mul_add, one_mul, mul_one, this]
omit g in
theorem half_anti {q : Pauli n} (h : ¬p.comm q = true) : q.op * half p v = half p (!v) * q.op := by
  have := op_comm (p := p) (q := q); rw [if_neg h] at this
  simp only [half, smul_mul_assoc, mul_smul_comm, add_mul, mul_add, one_mul, mul_one, this]
  cases v <;> simp only [Bool.not_true, Bool.not_false, if_true, Bool.false_eq_true, if_false] <;> module

/-- `q` between two equal measurements -/
theorem half_mid (q : Pauli n) : half p v * q.op * half p v =
    if p.comm q then (2 : ℂ)⁻¹ • (q.op + ((p.mul q).sg v).op) else 0 := by
  split <;> rename_i h
  · rw [mul_assoc, half_comm v h, ← mul_assoc, half_half g, Pauli.op_sg, op_mul]
    simp only [half, smul_mul_assoc, add_mul, one_mul]
  · rw [mul_assoc, half_anti v h, ← mul_assoc, half_other g, zero_mul]
end Half

/-- The number that `Φ` gives to `K` has a positive real part. -/
def Pos (Φ : Oper n →ₗ[ℂ] ℂ) (K : Oper n) : Prop := 0 < (Φ K).re
theorem pos_half {Φ : Oper n →ₗ[ℂ] ℂ} {K : Oper n} : Pos Φ ((2 : ℂ)⁻¹ • K) ↔ Pos Φ K := by
  have : ((2 : ℂ)⁻¹ * Φ K).re = (Φ K).re / 2 := by
    rw [show (2 : ℂ)⁻¹ = ((2⁻¹ : ℝ) : ℂ) by push_cast; rfl, Complex.re_ofReal_mul]; ring
  simp only [Pos, map_smul, smul_eq_mul, this]; constructor <;> intro h <;> linarith
theorem pos_add {Φ : Oper n →ₗ[ℂ] ℂ} {K L : Oper n} (h : Pos Φ (K + L)) : Pos Φ K ∨ Pos Φ L := by
  simp only [Pos, map_add, Complex.add_re] at *
  by_contra k; rw [not_or] at k; linarith [k.1, k.2]
theorem not_pos_zero {Φ : Oper n →ₗ[ℂ] ℂ} : ¬Pos Φ 0 := by simp [Pos]

open Assertion in
theorem pos_seen {p W : Word n} (g : p.good = true) {v : Bool} {Φ : Oper n →ₗ[ℂ] ℂ}
    (h : Pos Φ (half p.pauli v * W.pauli.op * half p.pauli v)) : ∃ W', seen p v W' W = true ∧ Pos Φ W'.pauli.op := by
  have g' : p.pauli.good = true := (Word.pauli_good p).trans g
  rw [half_mid g'] at h; split at h <;> rename_i c
  · rw [Word.pauli_comm] at c
    rcases pos_add (pos_half.1 h) with h | h
    · exact ⟨W, by simp [seen, c], h⟩
    · refine ⟨(p.mul W).sg v, ?_, by rwa [Word.pauli_sg, Word.pauli_mul]⟩
      have one : p.comm ((p.mul W).sg v) = true := by
        rw [← Word.pauli_comm, Word.pauli_sg, Pauli.comm_sg, Word.pauli_mul]; exact comm_mul ((Word.pauli_comm p W).trans c)
      have two : W = (p.mul ((p.mul W).sg v)).sg v := Word.inj (by
        rw [Word.pauli_sg, Word.pauli_mul, Word.pauli_sg, Pauli.mul_sg, Word.pauli_mul, mul_good g', Pauli.sg_sg]; simp [Pauli.sg])
      simp only [seen, one, Bool.true_and, Bool.or_eq_true, decide_eq_true_eq]; exact .inr two
  · exact absurd h not_pos_zero

/-! ## The checker finds every pair of assertions that is right

`both` looks at two assertions without trying all records.  Whenever they fit for every record, it says so. -/

/-- The record of `L` results `g 0`, …, `g (L - 1)` -/
def made (g : ℕ → Bool) : ℕ → Record
  | 0 => []
  | L + 1 => g L :: made g L
theorem made_length (g : ℕ → Bool) : ∀ L, (made g L).length = L
  | 0 => rfl
  | L + 1 => by rw [made, List.length_cons, made_length g L]
/-- Another result number `i` changes the sums in which it is. -/
theorem made_flip (g : ℕ → Bool) (i m : ℕ) : ∀ L, value m (made (fun j => if j = i then !g j else g j) L) =
    (value m (made g L) ^^ (decide (i < L) && m.testBit i))
  | 0 => by simp [made, value]
  | L + 1 => by
    simp only [made, value, made_length, made_flip g i m L]
    rcases lt_trichotomy i L with h | rfl | h
    · simp [h, h.trans (Nat.lt_succ_self L), Nat.ne_of_gt h]
    · simp; cases m.testBit i <;> cases g i <;> cases value m (made g i) <;> rfl
    · simp [Nat.not_lt.2 h.le, Nat.not_lt.2 (Nat.succ_le_of_lt h), Nat.ne_of_lt h]

/-- What `both` knows on its way: no sum has the leading result of an older one. -/
def Fresh : List (ℕ × Bool) → Prop
  | [] => True
  | (k, _) :: l => k ≠ 0 ∧ (∀ e ∈ l, k.testBit e.1.log2 = false) ∧ Fresh l

theorem reduce_free {l : List (ℕ × Bool)} (h : Fresh l) (m : ℕ) : ∀ e ∈ l, (Assertion.reduce l m).2.testBit e.1.log2 = false := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨k, v⟩ := a; obtain ⟨ne, free, h⟩ := h
    have ih := ih h; simp only [Assertion.reduce]
    intro e i; split_ifs with b
    · rw [Nat.testBit_xor]; rcases List.mem_cons.1 i with rfl | i
      · simp only [b, Nat.testBit_log2 ne]; rfl
      · rw [ih e i, free e i]; rfl
    · rcases List.mem_cons.1 i with rfl | i
      · simpa using b
      · exact ih e i

/-- Such sums can have the values that `both` gives them, and all other results are free. -/
theorem solve {L : ℕ} {l : List (ℕ × Bool)} (h : Fresh l) (big : ∀ e ∈ l, e.1.log2 < L) (g : ℕ → Bool) :
    ∃ g', (∀ e ∈ l, value e.1 (made g' L) = e.2) ∧
      ∀ m, (∀ e ∈ l, m.testBit e.1.log2 = false) → value m (made g' L) = value m (made g L) := by
  induction l generalizing g with
  | nil => exact ⟨g, by simp, fun _ _ => rfl⟩
  | cons a l ih =>
    obtain ⟨k, v⟩ := a; obtain ⟨ne, free, h⟩ := h
    have own := big (k, v) List.mem_cons_self
    have ih := ih h fun e i => big e (List.mem_cons_of_mem _ i)
    obtain ⟨g₁, e₁, k₁⟩ : ∃ g₁, value k (made g₁ L) = v ∧ ∀ m, m.testBit k.log2 = false → value m (made g₁ L) = value m (made g L) := by
      by_cases e : value k (made g L) = v
      · exact ⟨g, e, fun _ _ => rfl⟩
      · refine ⟨fun j => if j = k.log2 then !g j else g j, ?_, fun m z => ?_⟩
        · rw [made_flip]; simp only [own, decide_true, Nat.testBit_log2 ne, Bool.true_and]
          revert e; cases value k (made g L) <;> cases v <;> simp
        · rw [made_flip, z]; simp
    obtain ⟨g', a, b⟩ := ih g₁
    refine ⟨g', ?_, fun m z => ?_⟩
    · intro e i; rcases List.mem_cons.1 i with rfl | i
      · exact (b k free).trans e₁
      · exact a e i
    · rw [b m fun e i => z e (List.mem_cons_of_mem _ i), k₁ m (z _ List.mem_cons_self)]

theorem bounded (l : List (ℕ × Bool)) (N m : ℕ) : ∃ L, N ≤ L ∧ m < L ∧ ∀ e ∈ l, e.1.log2 < L := by
  induction l with
  | nil => exact ⟨N + m + 1, by omega, by omega, by simp⟩
  | cons a l ih =>
    obtain ⟨L, h, k, i⟩ := ih
    refine ⟨L + a.1.log2 + 1, by omega, by omega, fun e j => ?_⟩
    rcases List.mem_cons.1 j with rfl | j
    · omega
    · have := i e j; omega

/-- The records on which `l` holds, if they are long enough -/
def OnAll (N : ℕ) (l : List (ℕ × Bool)) (P : Record → Prop) : Prop := ∀ s : Record, N ≤ s.length → (∀ e ∈ l, value e.1 s = e.2) → P s

theorem exists_record {N : ℕ} {l : List (ℕ × Bool)} (h : Fresh l) : ∃ s : Record, N ≤ s.length ∧ ∀ e ∈ l, value e.1 s = e.2 := by
  obtain ⟨L, a, -, b⟩ := bounded l N 0
  obtain ⟨g, c, -⟩ := solve h b fun _ => false
  exact ⟨made g L, by rw [made_length]; exact a, c⟩

/-- A sum that is the same for all these records is a constant for `reduce`. -/
theorem reduce_const {N : ℕ} {l : List (ℕ × Bool)} (h : Fresh l) {m : ℕ} {b : Bool} (c : OnAll N l fun s => value m s = b) :
    Assertion.reduce l m = (b, 0) := by
  have free := reduce_free h m
  have right := fun {s : Record} (i : ∀ e ∈ l, value e.1 s = e.2) => Assertion.reduce_right i m
  generalize Assertion.reduce l m = r at free right; obtain ⟨f, j⟩ := r; simp only at free right
  have zero : j = 0 := by
    by_contra ne
    obtain ⟨L, a, small, big⟩ := bounded l N j.log2
    obtain ⟨g, i, k⟩ := solve h big fun _ => false
    obtain ⟨g', i', k'⟩ := solve h big fun i => if i = j.log2 then !false else false
    have x := c (made g L) (by rw [made_length]; exact a) i
    have y := c (made g' L) (by rw [made_length]; exact a) i'
    simp only at x y; rw [right i] at x; rw [right i'] at y
    rw [k j free] at x; rw [k' j free, made_flip (fun _ => false)] at y
    simp only [small, decide_true, Nat.testBit_log2 ne, Bool.true_and, Bool.xor_true] at y
    revert x y; cases f <;> cases b <;> cases value j (made (fun _ => false) L) <;> simp
  subst zero
  obtain ⟨s, len, i⟩ := exists_record (N := N) h
  have x := c s len i; simp only at x; rw [right i, value_zero, Bool.xor_false] at x
  rw [x]

/-- Where this branch is taken, one more sum is known. -/
theorem fresh_cons {l : List (ℕ × Bool)} (h : Fresh l) {m : ℕ} {f : Bool} {k : ℕ} (e : Assertion.reduce l m = (f, k)) (ne : k ≠ 0) (v : Bool) :
    Fresh ((k, v) :: l) := ⟨ne, by have := reduce_free h m; rwa [e] at this, h⟩
theorem known_back {l : List (ℕ × Bool)} {m : ℕ} {f : Bool} {k : ℕ} (e : Assertion.reduce l m = (f, k)) {b : Bool} {s : Record}
    (i : ∀ e ∈ (k, b ^^ f) :: l, value e.1 s = e.2) : value m s = b := by
  rw [Assertion.reduce_right (fun e j => i e (List.mem_cons_of_mem _ j)) m, e]
  have := i _ List.mem_cons_self; simp only at this ⊢; rw [this]; cases b <;> cases f <;> rfl

theorem sign_word {p W : Word n} {b : Bool} (h : p.pauli.sg b = W.pauli) : p.sg b = W := Word.inj (by rw [Word.pauli_sg, h])
theorem sign_const {N : ℕ} {l : List (ℕ × Bool)} (h : Fresh l) {p W : Word n} {i : ℕ}
    (c : OnAll N l fun s => p.pauli.sg (value i s) = W.pauli) : ∃ b, Assertion.reduce l i = (b, 0) ∧ p.sg b = W := by
  obtain ⟨s, len, k⟩ := exists_record (N := N) h
  refine ⟨value i s, reduce_const (N := N) h fun t len' k' => ?_, sign_word (c s len k)⟩
  have e := (c s len k).trans (c t len' k').symm
  have ne : p.pauli.neg ≠ p.pauli := fun x => by
    have := congrArg Pauli.a x; simp only [Pauli.neg] at this
    exact absurd (add_eq_left.1 this) (by decide)
  show value i t = value i s
  revert e; cases value i s <;> cases value i t <;> simp [Pauli.sg, ne, ne.symm]

/-- What `both` is asked. -/
def Fits (W W' : Word n) (v w : Want n) : Prop := w = .any ∨ v = .is W.pauli ∧ w = .is W'.pauli

section Both
variable {R : Word n → Word n → Bool} {W W' : Word n} {N : ℕ}

theorem leaf_all (r : R W W' = true) {a : Assertion n} (flat : ∀ m x y, a ≠ .cases m x y) (w : Assertion n) : ∀ {l : List (ℕ × Bool)}, Fresh l →
    (OnAll N l fun s => Fits W W' (a.at s) (w.at s)) → Assertion.both.leaf R a w l = true := by
  induction w with
  | any => intros; rfl
  | fail =>
    intro l h c; obtain ⟨s, len, i⟩ := exists_record (N := N) h
    rcases c s len i with x | ⟨-, x⟩ <;> cases x
  | is q j =>
    intro l h c
    have both' : OnAll N l fun s => a.at s = .is W.pauli ∧ q.pauli.sg (value j s) = W'.pauli := fun s len i => by
      rcases c s len i with x | ⟨x, y⟩
      · cases x
      · exact ⟨x, by simpa [Assertion.at] using y⟩
    obtain ⟨g, eg, y⟩ := sign_const h fun s len i => (both' s len i).2
    cases a with
    | is p i =>
      obtain ⟨f, ef, x⟩ := sign_const h fun s len i => by simpa [Assertion.at] using (both' s len i).1
      simp [Assertion.both.leaf, ef, eg, x, y, r]
    | cases m x y => exact absurd rfl (flat m x y)
    | any | fail => obtain ⟨s, len, i⟩ := exists_record (N := N) h; cases (both' s len i).1
  | cases m u v hu hv =>
    intro l h c; simp only [Assertion.both.leaf]
    split
    · rename_i e; refine hu h fun s len i => ?_
      have := c s len i; have x := Assertion.reduce_right i m; rw [e, value_zero] at x
      simpa [Assertion.at, x] using this
    · rename_i e; refine hv h fun s len i => ?_
      have := c s len i; have x := Assertion.reduce_right i m; rw [e, value_zero] at x
      simpa [Assertion.at, x] using this
    · rename_i f k no yes e
      have ne : k ≠ 0 := by rintro rfl; cases f <;> [exact yes rfl rfl; exact no rfl rfl]
      rw [Bool.and_eq_true]; constructor
      · refine hu (fresh_cons h e ne _) fun s len i => ?_
        have x : value m s = true := known_back e (by simpa using i)
        simpa [Assertion.at, x] using c s len fun e j => i e (List.mem_cons_of_mem _ j)
      · refine hv (fresh_cons h e ne _) fun s len i => ?_
        have x : value m s = false := known_back e (by simpa using i)
        simpa [Assertion.at, x] using c s len fun e j => i e (List.mem_cons_of_mem _ j)

theorem from_all (r : R W W' = true) {w : Assertion n} (a : Assertion n) : ∀ {l : List (ℕ × Bool)}, Fresh l →
    (OnAll N l fun s => Fits W W' (a.at s) (w.at s)) → Assertion.both.from_ R a l w = true := by
  induction a with
  | cases m u v hu hv =>
    intro l h c; simp only [Assertion.both.from_]
    split
    · rename_i e; refine hu h fun s len i => ?_
      have := c s len i; have x := Assertion.reduce_right i m; rw [e, value_zero] at x
      simpa [Assertion.at, x] using this
    · rename_i e; refine hv h fun s len i => ?_
      have := c s len i; have x := Assertion.reduce_right i m; rw [e, value_zero] at x
      simpa [Assertion.at, x] using this
    · rename_i f k no yes e
      have ne : k ≠ 0 := by rintro rfl; cases f <;> [exact yes rfl rfl; exact no rfl rfl]
      rw [Bool.and_eq_true]; constructor
      · refine hu (fresh_cons h e ne _) fun s len i => ?_
        have x : value m s = true := known_back e (by simpa using i)
        simpa [Assertion.at, x] using c s len fun e j => i e (List.mem_cons_of_mem _ j)
      · refine hv (fresh_cons h e ne _) fun s len i => ?_
        have x : value m s = false := known_back e (by simpa using i)
        simpa [Assertion.at, x] using c s len fun e j => i e (List.mem_cons_of_mem _ j)
  | _ => intro l h c; simp only [Assertion.both.from_]; exact leaf_all r (by simp) w h c

/-- **`both` is complete.** -/
theorem both_all (r : R W W' = true) {a w : Assertion n} (h : ∀ s : Record, N ≤ s.length → Fits W W' (a.at s) (w.at s)) : a.both R w = true :=
  from_all (N := N) r a (l := []) trivial fun s len _ => h s len
end Both

/-! ## Assertions about one course of events

`l` says what is known about the results that have a name. -/

/-- All sums in `l` are about the first `N` results. -/
def Low (l : List (ℕ × Bool)) (N : ℕ) : Prop := ∀ f ∈ l, f.1 < 2 ^ N
theorem Low.more {l : List (ℕ × Bool)} {N M : ℕ} (h : Low l N) (k : N ≤ M) : Low l M :=
  fun f i => (h f i).trans_le (Nat.pow_le_pow_right two_pos k)
theorem Low.cons {l : List (ℕ × Bool)} {N : ℕ} (h : Low l N) (v : Bool) : Low ((2 ^ N, v) :: l) (N + 1) := by
  rintro f (_ | ⟨_, i⟩)
  exacts [Nat.pow_lt_pow_right (by norm_num) (Nat.lt_succ_self N), (h f i).trans (Nat.pow_lt_pow_right (by norm_num) (Nat.lt_succ_self N))]
theorem Low.holds {l : List (ℕ × Bool)} {s : Record} (h : Low l s.length) (u : Record) : holds l (u ++ s) ↔ holds l s := by
  refine forall₂_congr fun f i => ?_; rw [value_early (h f i)]
theorem holds_cons {l : List (ℕ × Bool)} {m : ℕ} {v : Bool} {s : Record} : holds ((m, v) :: l) s ↔ value m s = v ∧ holds l s := by
  simp [holds]
theorem value_top (s : Record) (v : Bool) : value (2 ^ s.length) (v :: s) = v := by
  have := value_low (N := s.length) (2 ^ s.length) (s := s) le_rfl
  rw [Nat.mod_self, value_zero] at this
  simp [value, ← this]

/-- After `N` results, `w` says `X` where `l` holds, and nothing for other results. -/
def At (N : ℕ) (l : List (ℕ × Bool)) (X : Want n) (w : Assertion n) : Prop :=
  ∀ s : Record, N ≤ s.length → (holds l s → w.at s = X) ∧ (¬holds l s → w.at s = .any)
/-- After `N` results, `w` says nothing. -/
def Nil (N : ℕ) (w : Assertion n) : Prop := ∀ s : Record, N ≤ s.length → w.at s = .any
theorem at_any {N : ℕ} {l : List (ℕ × Bool)} {w : Assertion n} : At N l .any w ↔ Nil N w := by
  refine ⟨fun h s k => ?_, fun h s k => ⟨fun _ => h s k, fun _ => h s k⟩⟩
  by_cases x : holds l s
  exacts [(h s k).1 x, (h s k).2 x]

theorem within_else {B : Assertion n} {t : Record} : ∀ {l : List (ℕ × Bool)}, ¬holds l t → (B.within l).at t = .any
  | [], h => absurd (by simp [holds]) h
  | (m, v) :: l, h => by
    have ih := within_else (B := B) (t := t) (l := l)
    rw [holds_cons] at h
    cases v <;> cases e : value m t <;> simp_all [Assertion.within, Assertion.at]
theorem at_within {N : ℕ} {l : List (ℕ × Bool)} {B : Assertion n} {X : Want n} (h : ∀ s : Record, N ≤ s.length → holds l s → B.at s = X) :
    At N l X (B.within l) := fun s k => ⟨fun x => (Assertion.at_within x).trans (h s k x), within_else⟩
/-- `{ W }` where `l` holds -/
def point (l : List (ℕ × Bool)) (W : Word n) : Assertion n := (Assertion.is W 0).within l
theorem at_point (N : ℕ) (l : List (ℕ × Bool)) (W : Word n) : At N l (.is W.pauli) (point l W) :=
  at_within fun s _ _ => by simp [Assertion.at, value_zero, Pauli.sg]

section Fit
variable {R : Word n → Word n → Bool} {W W' : Word n} {N : ℕ} {l : List (ℕ × Bool)} {a w : Assertion n}
theorem fit (r : R W W' = true) (h : At N l (.is W.pauli) a) (k : At N l (.is W'.pauli) w) : a.both R w = true :=
  both_all (N := N) r fun s len => by
    by_cases x : holds l s
    exacts [.inr ⟨(h s len).1 x, (k s len).1 x⟩, .inl ((k s len).2 x)]
theorem fit_nil (r : R W W' = true) (k : Nil N w) : a.both R w = true := both_all (N := N) r fun s len => .inl (k s len)
end Fit

/-! ### The last result -/

theorem at_last_long {N : ℕ} {s : Record} (h : s.length = N) (v : Bool) (w : Assertion n) (u : Record) : (w.last N v).at (u ++ s) = w.at (v :: s) := by
  refine Assertion.at_subst (fun m => ?_) w
  rw [value_early (h ▸ Nat.mod_lt _ (by positivity)), value_low m h.le, value, h]
/-- The first `N` results of a record -/
theorem cut (N : ℕ) {s : Record} (h : N ≤ s.length) : ∃ u s', s = u ++ s' ∧ s'.length = N :=
  ⟨s.take (s.length - N), s.drop (s.length - N), (List.take_append_drop _ _).symm, by rw [List.length_drop]; omega⟩

theorem Nil.last {N : ℕ} {w : Assertion n} (h : Nil (N + 1) w) (v : Bool) : Nil N (w.last N v) := by
  intro s len; obtain ⟨u, s, rfl, e⟩ := cut N len
  rw [at_last_long e, h _ (by simp [e])]
/-- The new result has a name. -/
theorem At.last {N : ℕ} {l : List (ℕ × Bool)} {X : Want n} {w : Assertion n} {g : Bool} (h : At (N + 1) ((2 ^ N, g) :: l) X w) (low : Low l N) :
    At N l X (w.last N g) ∧ Nil N (w.last N !g) := by
  have key : ∀ (s : Record) (v : Bool), s.length = N → (holds ((2 ^ N, g) :: l) (v :: s) ↔ v = g ∧ holds l s) := by
    intro s v e; subst e; rw [holds_cons, value_top]; exact and_congr_right fun _ => low.holds [v]
  constructor <;> intro s len <;> obtain ⟨u, s, rfl, e⟩ := cut N len <;> rw [at_last_long e]
  · have := h (g :: s) (by simp [e]); rw [key s g e] at this
    subst e; rw [low.holds]; simpa using this
  · refine (h ((!g) :: s) (by simp [e])).2 ?_; rw [key s _ e]; simp
/-- The new result has no name. -/
theorem At.last_hidden {N : ℕ} {l : List (ℕ × Bool)} {X : Want n} {w : Assertion n} (h : At (N + 1) l X w) (low : Low l N) (v : Bool) :
    At N l X (w.last N v) := by
  intro s len; obtain ⟨u, s, rfl, e⟩ := cut N len; rw [at_last_long e]
  have := h (v :: s) (by simp [e]); subst e
  rwa [show holds l (v :: s) ↔ holds l s from low.holds [v], ← low.holds u] at this

/-! ### Results that were not measured are 0 -/

/-- `l'` says something about `k` more results, and `z` if all of them are 0. -/
inductive Pads : ℕ → ℕ → List (ℕ × Bool) → List (ℕ × Bool) → Bool → Prop
  | zero {N l} : Pads N 0 l l true
  | succ {N k l l' z} (v : Bool) : Pads (N + 1) k ((2 ^ N, v) :: l) l' z → Pads N (k + 1) l l' (!v && z)

namespace Pads
variable {N k : ℕ} {l l' : List (ℕ × Bool)} {z : Bool}
theorem sub (p : Pads N k l l' z) : ∀ f ∈ l, f ∈ l' := by
  induction p with
  | zero => exact fun _ i => i
  | succ v _ ih => exact fun f i => ih f (List.mem_cons_of_mem _ i)
theorem low (p : Pads N k l l' z) : Low l N → Low l' (N + k) := by
  induction p with
  | zero => exact id
  | @succ N k _ _ _ v _ ih => intro h; have := ih (h.cons v); rwa [Nat.add_right_comm, Nat.add_assoc] at this
theorem known (p : Pads N k l l' z) : ∀ i, N ≤ i → i < N + k → ∃ v, (2 ^ i, v) ∈ l' := by
  induction p with
  | zero => intro i a b; omega
  | @succ N k _ _ _ v p ih =>
    intro i a b
    rcases Nat.eq_or_lt_of_le a with rfl | a
    exacts [⟨v, p.sub _ List.mem_cons_self⟩, ih i a (by omega)]
theorem one (p : Pads N k l l' z) : z = false → ∃ i, (2 ^ i, true) ∈ l' := by
  induction p with
  | zero => intro h; cases h
  | @succ N k _ _ _ v p ih =>
    cases v
    exacts [by simpa using ih, fun _ => ⟨N, p.sub _ List.mem_cons_self⟩]
theorem unpad (p : Pads N k l l' z) : Low l N → ∀ {X : Want n} {w : Assertion n}, At (N + k) l' X w →
    At N l (if z then X else .any) (Circuit.unpad N k w) := by
  induction p with
  | zero => exact fun _ _ _ h => h
  | @succ N k l l' z v p ih =>
    intro low X w h
    have := ih (low.cons v) (X := X) (w := w) (by rwa [Nat.add_right_comm, Nat.add_assoc])
    rw [Circuit.unpad]
    cases v
    · simpa using (this.last low).1
    · simpa using at_any.2 (this.last low).2
/-- It is enough to look at all possible results. -/
theorem split {T : List (ℕ × Bool) → Prop} (cases : ∀ m l, T ((m, true) :: l) → T ((m, false) :: l) → T l) (k : ℕ) :
    ∀ {N l}, (∀ l' z, Pads N k l l' z → T l') → T l := by
  induction k with
  | zero => exact fun h => h _ _ .zero
  | succ k ih => exact fun h => cases _ _ (ih fun l' z p => h l' _ (.succ true p)) (ih fun l' z p => h l' _ (.succ false p))
end Pads
theorem Nil.unpad {k : ℕ} : ∀ {N : ℕ} {w : Assertion n}, Nil (N + k) w → Nil N (Circuit.unpad N k w) := by
  induction k with
  | zero => exact id
  | succ k ih => intro N w h; exact (ih (N := N + 1) (by rwa [Nat.add_right_comm, Nat.add_assoc])).last false

/-! ### Conditions about results that have a name -/

/-- The condition names only results in `V`, and only some of the first `N` ones. -/
def Cond.uses (V : Set ℕ) (N : ℕ) : Cond → Prop
  | sum m => ∀ i, m.testBit i = true → i < N ∧ i ∈ V
  | back k => k < N → N - 1 - k ∈ V
  | not e => e.uses V N
  | and e f | or e f | xor e f => e.uses V N ∧ f.uses V N
/-- `l` has the value of each result in `V`. -/
def Knows (l : List (ℕ × Bool)) (V : Set ℕ) : Prop := ∀ i ∈ V, ∃ v, (2 ^ i, v) ∈ l

theorem Knows.sum {l : List (ℕ × Bool)} (m : ℕ) (h : ∀ i, m.testBit i = true → ∃ v, (2 ^ i, v) ∈ l) : ∃ b, ∀ s, holds l s → value m s = b := by
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    rcases Nat.eq_zero_or_pos m with rfl | pos
    · exact ⟨false, fun s _ => value_zero s⟩
    have top := Nat.testBit_log2 pos.ne'
    have less : m ^^^ 2 ^ m.log2 < m := by
      refine (Nat.lt_pow_two_of_testBit _ fun i a => ?_).trans_le (Nat.log2_self_le pos.ne')
      rw [Nat.testBit_xor]
      rcases Nat.eq_or_lt_of_le a with e | a
      · subst e; simp [top]
      · rw [Nat.testBit_lt_two_pow (Nat.lt_log2_self.trans_le (Nat.pow_le_pow_right two_pos a)), Nat.testBit_two_pow_of_ne a.ne]; rfl
    obtain ⟨b, hb⟩ := ih _ less fun i a => by
      rw [Nat.testBit_xor] at a
      by_cases e : m.log2 = i
      · subst e; simp [top] at a
      · rw [Nat.testBit_two_pow_of_ne e, Bool.xor_false] at a; exact h i a
    obtain ⟨v, hv⟩ := h _ top
    refine ⟨b ^^ v, fun s k => ?_⟩
    have kv : value (2 ^ m.log2) s = v := k _ hv
    rw [← hb s k, ← kv, ← value_xor, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem Cond.det {e : Cond} {V : Set ℕ} {N : ℕ} {l : List (ℕ × Bool)} (h : e.uses V N) (k : Knows l V) : ∃ b, ∀ s, holds l s → (e.early N).at s = b := by
  induction e with
  | sum m =>
    refine Knows.sum _ fun i a => k i (h i ?_).2
    rw [Nat.testBit_mod_two_pow, Bool.and_eq_true] at a; exact a.2
  | back j =>
    refine Knows.sum _ fun i a => ?_
    split at a <;> rename_i c
    · rw [Nat.testBit_two_pow, decide_eq_true_eq] at a; subst a; exact k _ (h c)
    · simp at a
  | not e ih => obtain ⟨b, hb⟩ := ih h; exact ⟨!b, fun s x => by simp only [early, Cond.at, hb s x]⟩
  | and e f he hf => obtain ⟨b, hb⟩ := he h.1; obtain ⟨c, hc⟩ := hf h.2; exact ⟨b && c, fun s x => by simp only [early, Cond.at, hb s x, hc s x]⟩
  | or e f he hf => obtain ⟨b, hb⟩ := he h.1; obtain ⟨c, hc⟩ := hf h.2; exact ⟨b || c, fun s x => by simp only [early, Cond.at, hb s x, hc s x]⟩
  | xor e f he hf => obtain ⟨b, hb⟩ := he h.1; obtain ⟨c, hc⟩ := hf h.2; exact ⟨b ^^ c, fun s x => by simp only [early, Cond.at, hb s x, hc s x]⟩

theorem Cond.now {e : Cond} {N : ℕ} {s : Record} (h : s.length = N) : (e.early N).at s = e.at s := by
  subst h; exact Cond.early_right [] e

theorem at_branch_long {e : Cond} {V : Set ℕ} {N : ℕ} (h : e.uses V N) (s : Record) : ∀ x y : Assertion n,
    (Assertion.branch N e x y).at s = if (e.early N).at s then x.at s else y.at s := by
  induction e with
  | sum m =>
    intro x y
    have : m < 2 ^ N := Nat.lt_pow_two_of_testBit _ fun i a => by
      by_contra c; exact absurd (h i (by simpa using c)).1 (Nat.not_lt.2 a)
    rw [Assertion.branch, Assertion.at_split, Cond.early, Nat.mod_eq_of_lt this]; rfl
  | back k =>
    intro x y; simp only [Assertion.branch, Cond.early, Cond.at]; split
    · rw [Assertion.at_split]
    · rw [value_zero]; rfl
  | not e ih => intro x y; simp only [Assertion.branch, ih h, Cond.early, Cond.at]; by_cases a : (e.early N).at s <;> simp [a]
  | and e f he hf | or e f he hf | xor e f he hf =>
    intro x y; simp only [Assertion.branch, he h.1, hf h.2, Cond.early, Cond.at]; by_cases a : (e.early N).at s <;> by_cases b : (f.early N).at s <;> simp [a, b]

theorem at_only_long (e : Cond) (N : ℕ) (w : Assertion n) (s : Record) : (Assertion.only N e w).at s = if (e.early N).at s then w.at s else .any := by
  have sums : ∀ (e : Cond) (a b : Assertion n), (Assertion.branch 0 (e.early N) a b).at s = if (e.early N).at s then a.at s else b.at s := by
    intro e
    induction e with
    | sum m | back k => exact fun a b => Assertion.at_split _ a b s
    | not e h => intro a b; simp only [Cond.early, Assertion.branch, h, Cond.at]; by_cases x : (e.early N).at s <;> simp [x]
    | and e f h k | or e f h k | xor e f h k =>
      intro a b; simp only [Cond.early, Assertion.branch, h, k, Cond.at]; by_cases x : (e.early N).at s <;> by_cases y : (f.early N).at s <;> simp [x, y]
  rw [Assertion.only, sums]; rfl

/-- On the way that is taken, everything stays. -/
theorem At.only {e : Cond} {N M : ℕ} {l : List (ℕ × Bool)} {X : Want n} {w : Assertion n} (h : At M l X w) (d : ∀ s, holds l s → (e.early N).at s = true) :
    At M l X (.only N e w) := by
  intro s len; rw [at_only_long]
  refine ⟨fun x => by rw [if_pos (d s x)]; exact (h s len).1 x, fun x => ?_⟩
  rw [(h s len).2 x, ite_self]
/-- Nothing is asked on the other way. -/
theorem At.only_nil {e : Cond} {N M : ℕ} {l : List (ℕ × Bool)} {X : Want n} {w : Assertion n} (h : At M l X w) (d : ∀ s, holds l s → (e.early N).at s = false) :
    Nil M (.only N e w) := by
  intro s len; rw [at_only_long]
  by_cases x : holds l s
  · rw [d s x]; rfl
  · rw [(h s len).2 x, ite_self]

/-! ## Commands without a result -/

/-- Gates, corrections and decisions to discard a shot.  Conditions use only results in `V`. -/
inductive Quiet (V : Set ℕ) (N : ℕ) : Circuit n → Prop
  | skip : Quiet V N .skip
  | abort : Quiet V N .abort
  | rot {p : Word n} : p.good = true → Quiet V N (.rot p)
  | seq {c d : Circuit n} : Quiet V N c → Quiet V N d → Quiet V N (.seq c d)
  | ite {e : Cond} {c d : Circuit n} : e.uses V N → Quiet V N c → Quiet V N d → Quiet V N (.ite e c d)
theorem Quiet.size {V : Set ℕ} {N : ℕ} {c : Circuit n} (q : Quiet V N c) : c.size = 0 := by
  induction q <;> simp_all [Circuit.size]

/-- What a command without a result does, if `l` holds: the operator `U`.  `W ↦ W'` goes backwards. -/
structure Turns (c : Circuit n) (N : ℕ) (l : List (ℕ × Bool)) (U U' : Oper n) : Prop where
  one : U' * U = 1
  move : ∀ X Y, dot (U * X) Y = dot X (U' * Y)
  run : ∀ s : Record, s.length = N → holds l s → Run c.prog s s U
  back : ∀ W : Word n, ∃ W' : Word n, W.pauli.op * U = U * W'.pauli.op ∧
    ∀ (w : Assertion n) (s : Record), N ≤ s.length → holds l s → w.at s = .is W.pauli → (c.pull N w).at s = .is W'.pauli
/-- The shot is always discarded here, if `l` holds. -/
def Stops (c : Circuit n) (N : ℕ) (l : List (ℕ × Bool)) : Prop :=
  ∀ (w : Assertion n) (s : Record), N ≤ s.length → holds l s → (c.pull N w).at s = .any

section Algebra
variable {R : Type*} [Ring R] [Algebra ℂ R] {p : R}
theorem turn_back (sq : p * p = 1) {r : ℂ} (two : r * r = 2⁻¹) : r • (1 + I • p) * (r • (1 - I • p)) = 1 := by
  have : (1 + I • p) * (1 - I • p) = (2 : ℂ) • (1 : R) := by
    simp only [mul_sub, add_mul, one_mul, mul_one, smul_mul_smul_comm, I_mul_I, sq]; module
  rw [smul_mul_smul_comm, two, this, smul_smul]; norm_num
end Algebra

/-- If nothing is asked afterwards, nothing is asked before. -/
theorem Quiet.nothing {V : Set ℕ} {N : ℕ} {c : Circuit n} (q : Quiet V N c) :
    ∀ (w : Assertion n) (s : Record), N ≤ s.length → w.at s = .any → (c.pull N w).at s = .any := by
  induction q with
  | skip => exact fun _ _ _ h => h
  | abort => exact fun _ _ _ _ => rfl
  | rot => intro w s _ h; rw [Circuit.pull, Assertion.at_rotated, back, h]
  | seq qc qd hc hd => intro w s a h; rw [Circuit.pull, qc.size, Nat.add_zero]; exact hc _ s a (hd _ s a h)
  | @ite e c d u qc qd hc hd =>
    intro w s a h
    have : (Circuit.ite e c d).pull N w = .branch N e (c.pull N (.only N e w)) (d.pull N (.only N (.not e) w)) := by
      rw [Circuit.pull, qc.size, qd.size]; rfl
    rw [this, at_branch_long u]; split
    · exact hc _ s a (by rw [at_only_long, h, ite_self])
    · exact hd _ s a (by rw [at_only_long, h, ite_self])

theorem Quiet.right {V : Set ℕ} {N : ℕ} {l : List (ℕ × Bool)} {c : Circuit n} (q : Quiet V N c) (k : Knows l V) :
    (∃ U U', Turns c N l U U') ∨ Stops c N l := by
  induction q with
  | skip => exact .inl ⟨1, 1, one_mul 1, fun _ _ => by simp only [one_mul], fun _ _ _ => .skip, fun W => ⟨W, by rw [mul_one, one_mul], fun _ _ _ _ h => h⟩⟩
  | abort => exact .inr fun _ _ _ _ => rfl
  | @rot p g =>
    have g' : p.pauli.good = true := (Word.pauli_good p).trans g
    have two : ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ * ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ = 2⁻¹ := by
      rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
    refine .inl ⟨((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 - I • p.pauli.op), ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 + I • p.pauli.op), turn_back (op_good g') two, fun X Y => ?_,
      fun _ _ _ => .rot, fun W => ?_⟩
    · rw [show (1 : Oper n) - I • p.pauli.op = 1 + (-I) • p.pauli.op by module]
      simp only [smul_mul_assoc, add_mul, one_mul, dot_smul_left, dot_add_left, dot_move g', map_smul, map_add, smul_eq_mul]
      simp
    · refine ⟨if p.comm W then W else (p.mul W).turn, ?_, fun w s _ _ h => ?_⟩
      · have := back_sound (.rot p.pauli) (B := fun _ => .is W.pauli) (Run.rot (s := []))
        simp only [back, g', if_true, Word.pauli_comm] at this
        split at this <;> rename_i c <;> simp only [c, if_true, Bool.false_eq_true, if_false] <;>
          rcases this with x | ⟨_, x, e⟩ <;> cases x <;> simpa [Word.pauli_turn, Word.pauli_mul] using e
      · rw [Circuit.pull, Assertion.at_rotated, back, h]; simp only [g', if_true, Word.pauli_comm]
        split <;> simp [Word.pauli_turn, Word.pauli_mul]
  | @seq c d qc qd hc hd =>
    have pull : ∀ w, (Circuit.seq c d).pull N w = c.pull N (d.pull N w) := fun w => by rw [Circuit.pull, qc.size, Nat.add_zero]
    rcases hd with ⟨V₁, V₁', d1, d2, d3, d4⟩ | hd
    · rcases hc with ⟨U, U', c1, c2, c3, c4⟩ | hc
      · refine .inl ⟨V₁ * U, U' * V₁', ?_, fun X Y => ?_, fun s a b => .seq (c3 s a b) (d3 s a b), fun W => ?_⟩
        · rw [mul_assoc, ← mul_assoc V₁', d1, one_mul, c1]
        · rw [mul_assoc, d2, c2, mul_assoc]
        · obtain ⟨W₁, e₁, h₁⟩ := d4 W; obtain ⟨W₂, e₂, h₂⟩ := c4 W₁
          refine ⟨W₂, by rw [← mul_assoc, e₁, mul_assoc, e₂, mul_assoc], fun w s a b h => ?_⟩
          rw [pull]; exact h₂ _ s a b (h₁ w s a b h)
      · exact .inr fun w s a b => by rw [pull]; exact hc _ s a b
    · rcases hc with ⟨U, U', c1, c2, c3, c4⟩ | hc
      · right; intro w s a b; rw [pull]; exact qc.nothing _ s a (hd w s a b)
      · exact .inr fun w s a b => by rw [pull]; exact hc _ s a b
  | @ite e c d u qc qd hc hd =>
    have pull : ∀ w, (Circuit.ite e c d).pull N w = .branch N e (c.pull N (.only N e w)) (d.pull N (.only N (.not e) w)) := fun w => by
      rw [Circuit.pull, qc.size, qd.size]; rfl
    have pad : ∀ {s : Record} {c : Circuit n} {U : Oper n}, Run c.prog s s U → Run (.seq c.prog (Circuit.pad (0 - 0))) s s U := fun r => by
      have := Run.seq r (Run.skip (n := n)); rwa [one_mul] at this
    obtain ⟨b, hb⟩ := Cond.det u k
    cases b
    · rcases hd with ⟨U, U', d1, d2, d3, d4⟩ | hd
      · refine .inl ⟨U, U', d1, d2, fun s a b => .no (by rw [← Cond.now a]; exact hb s b) (by rw [qc.size, qd.size]; exact pad (d3 s a b)), fun W => ?_⟩
        obtain ⟨W', e', h'⟩ := d4 W
        refine ⟨W', e', fun w s a b h => ?_⟩
        rw [pull, at_branch_long u, hb s b]
        refine h' _ s a b ?_; rw [at_only_long]; simp [Cond.early, Cond.at, hb s b, h]
      · right; intro w s a b; rw [pull, at_branch_long u, hb s b]; exact hd _ s a b
    · rcases hc with ⟨U, U', c1, c2, c3, c4⟩ | hc
      · refine .inl ⟨U, U', c1, c2, fun s a b => .yes (by rw [← Cond.now a]; exact hb s b) (by rw [qc.size, qd.size]; exact pad (c3 s a b)), fun W => ?_⟩
        obtain ⟨W', e', h'⟩ := c4 W
        refine ⟨W', e', fun w s a b h => ?_⟩
        rw [pull, at_branch_long u, hb s b]
        refine h' _ s a b ?_; rw [at_only_long, hb s b, h]; rfl
      · right; intro w s a b; rw [pull, at_branch_long u, hb s b]; exact hc _ s a b

/-! ## Preparations -/

theorem good_X (q : ℕ) (h : q < n) : (Word.X q h).good = true := by
  rw [← Word.pauli_good, Pauli.good, decide_eq_true_iff]
  simp [Word.X, Word.pauli, Pauli.mul, Pauli.one, bits_zero, twice]; exact two_zero _
theorem good_Z (q : ℕ) (h : q < n) : (Word.Z q h).good = true := by
  rw [← Word.pauli_good, Pauli.good, decide_eq_true_iff]
  simp [Word.Z, Word.pauli, Pauli.mul, Pauli.one, bits_zero, twice]; exact two_zero _

/-- `X W X` -/
def swapped (p W : Word n) : Word n := if p.comm W then W else W.neg

theorem fix_pull {p W : Word n} (g : p.good = true) {N : ℕ} {w : Assertion n} {s : Record} {r : Bool} (l : s.length = N)
    (h : w.at (r :: s) = .is W.pauli) : ((fix (.back 0) p).pull (N + 1) w).at (r :: s) = .is (if r then swapped p W else W).pauli := by
  have g' : p.pauli.good = true := (Word.pauli_good p).trans g
  have now : ((Cond.back 0).early (N + 1)).at (r :: s) = r := by
    rw [Cond.now (by simp [l])]; rfl
  have u : (Cond.back 0).uses Set.univ (N + 1) := fun _ => trivial
  have e : (fix (.back 0) p).pull (N + 1) w = .branch (N + 1) (.back 0) (((Assertion.only (N + 1) (.back 0) w).map (Assertion.rotated p)).map (Assertion.rotated p))
      (.only (N + 1) (.not (.back 0)) w) := rfl
  rw [e, at_branch_long u, now]
  cases r
  · simp only [Bool.false_eq_true, if_false]; rw [at_only_long, Cond.early, Cond.at, now]; exact h
  · simp only [if_true]
    rw [Assertion.at_rotated, back, Assertion.at_rotated, back, at_only_long, now, if_pos rfl, h]
    simp only [g', if_true, swapped]
    by_cases c : p.comm W = true
    · simp [Word.pauli_comm, c]
    · have two : ¬p.pauli.comm (p.pauli.mul W.pauli).turn = true := by
        rw [← Word.pauli_comm] at c; rw [Pauli.comm, decide_eq_true_iff] at c ⊢
        simpa [Pauli.mul, Pauli.turn, dotProduct_add, add_dotProduct] using c
      have three : (p.pauli.mul (p.pauli.mul W.pauli).turn).turn = W.pauli.neg := by
        have := mul_good g' W.pauli
        simp only [Pauli.mul, Pauli.turn, Pauli.neg, Pauli.ext_iff] at this ⊢
        refine ⟨?_, this.2⟩; linear_combination this.1
      simp only [Word.pauli_comm, c, Bool.false_eq_true, if_false]; simp only [two, Bool.false_eq_true, if_false, three, Word.pauli_neg]

namespace Assertion
theorem seen_sg (p : Word n) (v b : Bool) (a c : Word n) : seen p v (a.sg b) (c.sg b) = seen p v a c := by
  have one : p.comm (a.sg b) = p.comm a := by cases b <;> rfl
  have inj : ∀ x y : Word n, x.sg b = y.sg b ↔ x = y := fun x y =>
    ⟨fun h => Word.inj (by
      have := congrArg (fun q : Word n => q.pauli.sg b) h
      simp only [Word.pauli_sg, Pauli.sg_sg, Bool.xor_self] at this; exact this), fun h => h ▸ rfl⟩
  have two : (p.mul (a.sg b)).sg v = ((p.mul a).sg v).sg b := Word.inj (by
    simp only [Word.pauli_sg, Word.pauli_mul, Pauli.mul_sg, Pauli.sg_sg, Bool.xor_comm])
  simp only [seen, one, two, inj]
theorem pick_sg (p b c : Word n) (l : ℕ) (s : Record) : (join.pick p b c l).at s = (join.pick p (b.sg (value l s)) (c.sg (value l s)) 0).at s := by
  have two : ∀ v, p.mul (b.sg v) = (p.mul b).sg v := fun v => Word.inj (by simp only [Word.pauli_sg, Word.pauli_mul, Pauli.mul_sg])
  simp only [join.pick, two, seen_sg]
  split_ifs <;> simp [Assertion.at, value_zero, Word.pauli_sg, Pauli.sg]

theorem neg_sg (b : Word n) (v : Bool) : b.neg.sg v = b.sg !v := by
  cases v
  exacts [rfl, Word.inj (by simp [Word.sg, Word.pauli_neg, Pauli.neg_neg])]

theorem join_is {p b c : Word n} {s : Record} (u : Assertion n) : ∀ {w : Assertion n}, u.at s = .is b.pauli → w.at s = .is c.pauli →
    (join p u w).at s = (join.pick p b c 0).at s := by
  have leaf : ∀ (w : Assertion n) {b' : Word n} {i : ℕ}, (Assertion.is b' i).at s = .is b.pauli → w.at s = .is c.pauli →
      (join.leaf p (.is b' i) w).at s = (join.pick p b c 0).at s := by
    intro w; induction w with
    | any | fail => intro _ _ _ h; cases h
    | is c' j =>
      intro b' i h k
      simp only [Assertion.at, Want.is.injEq, ← Word.pauli_sg] at h k
      have hb := Word.inj h; have hc := Word.inj k
      have e : join.leaf p (.is b' i) (.is c' j) = split (i ^^^ j) (join.pick p b'.neg c' j) (join.pick p b' c' j) := rfl
      rw [e, at_split, value_xor, pick_sg p b'.neg, pick_sg p b', hc, neg_sg]
      cases x : value i s <;> cases y : value j s <;> rw [x] at hb <;> simp [hb]
    | cases m x y hx hy =>
      intro b' i h k
      have e : join.leaf p (.is b' i) (.cases m x y) =
        split m (join.leaf p ((Assertion.is b' i).known m true) x) (join.leaf p ((Assertion.is b' i).known m false) y) := rfl
      rw [e, at_split]; simp only [Assertion.at] at k
      split at k <;> rename_i v
      · rw [if_pos v]; rw [← at_known v] at h; exact hx h k
      · rw [if_neg v]; rw [← at_known (Eq.mp (Bool.not_eq_true _) v)] at h; exact hy h k
  induction u with
  | any | fail => intro _ h; cases h
  | is b' i => exact fun h k => leaf _ h k
  | cases m x y hx hy =>
    intro w h k
    have e : join p (.cases m x y) w = split m (join p x (w.known m true)) (join p y (w.known m false)) := rfl
    rw [e, at_split]; simp only [Assertion.at] at h
    split at h <;> rename_i v
    · rw [if_pos v]; rw [← at_known v] at k; exact hx h k
    · rw [if_neg v]; rw [← at_known (Eq.mp (Bool.not_eq_true _) v)] at k; exact hy h k

theorem join_any {p : Word n} {s : Record} (u : Assertion n) : ∀ {w : Assertion n}, u.at s = .any → w.at s = .any → (join p u w).at s = .any := by
  have leaf : ∀ w : Assertion n, w.at s = .any → (join.leaf p .any w).at s = .any := by
    intro w; induction w with
    | any => exact fun _ => rfl
    | fail | is => intro h; cases h
    | cases m x y hx hy =>
      intro k
      have e : join.leaf p .any (.cases m x y) = split m (join.leaf p .any x) (join.leaf p .any y) := rfl
      rw [e, at_split]; simp only [Assertion.at] at k
      split at k <;> rename_i v
      exacts [by rw [if_pos v]; exact hx k, by rw [if_neg v]; exact hy k]
  induction u with
  | any => exact fun _ k => leaf _ k
  | fail | is => intro _ h; cases h
  | cases m x y hx hy =>
    intro w h k
    have e : join p (.cases m x y) w = split m (join p x (w.known m true)) (join p y (w.known m false)) := rfl
    rw [e, at_split]; simp only [Assertion.at] at h
    split at h <;> rename_i v
    · rw [if_pos v]; rw [← at_known v] at k; exact hx h k
    · rw [if_neg v]; rw [← at_known (Eq.mp (Bool.not_eq_true _) v)] at k; exact hy h k
end Assertion

/-- What has to hold before `q ← |0⟩`, if `W` has to hold afterwards -/
def prepared_is (q : ℕ) (h : q < n) (W : Word n) : Word n := if (Word.X q h).comm W then W else (Word.Z q h).mul W

theorem neg_ne (W : Word n) : W.neg ≠ W := fun e => by
  have := congrArg Word.a e; simp only [Word.neg] at this
  exact absurd (add_eq_left.1 this) (by decide)

open Assertion in
theorem pick_prepared {q : ℕ} {h : q < n} {W : Word n} (z : (Word.Z q h).comm W = true) (s : Record) :
    (join.pick (.Z q h) W (swapped (.X q h) W) 0).at s = .is (prepared_is q h W).pauli := by
  have plain : ∀ V : Word n, (Assertion.is V 0).at s = .is V.pauli := fun V => by simp [Assertion.at, value_zero, Pauli.sg]
  by_cases x : (Word.X q h).comm W = true
  · simp only [join.pick, swapped, prepared_is, x, if_true]
    rw [if_pos (by simp [seen, z]), plain]
  · have g := (Word.pauli_good (Word.Z q h)).trans (good_Z q h)
    have back : (Word.Z q h).mul ((Word.Z q h).mul W) = W := Word.inj (by rw [Word.pauli_mul, Word.pauli_mul, mul_good g])
    have com : (Word.Z q h).comm ((Word.Z q h).mul W) = true := by
      rw [← Word.pauli_comm, Word.pauli_mul]; exact comm_mul ((Word.pauli_comm _ _).trans z)
    have ne : (Word.Z q h).mul W ≠ W := fun e => by
      have := congrFun (congrArg (fun V : Word n => V.pauli.z) e) ⟨q, h⟩
      simp only [Word.pauli_mul, Pauli.mul, Pi.add_apply, add_eq_right] at this
      simp [Word.Z, Word.pauli, bits_twoPow q h] at this
    have no : W.neg ≠ ((Word.Z q h).mul W).neg := fun e => ne (Word.inj (by
      have := congrArg (fun V : Word n => V.pauli.neg) e; simpa [Word.pauli_neg, Pauli.neg_neg] using this.symm))
    simp only [join.pick, swapped, prepared_is, x, Bool.false_eq_true, if_false]
    rw [if_neg (by simp [seen, z, neg_ne, Word.sg, no]), if_pos (by simp [seen, com, back, Word.sg]), plain]

open Assertion in
theorem fix_quiet {q : ℕ} (h : q < n) (N : ℕ) : Quiet Set.univ (N + 1) (fix (.back 0) (.X q h)) :=
  .ite (e := .back 0) (fun _ => trivial) (.seq (.rot (good_X q h)) (.rot (good_X q h))) .skip
open Assertion in
theorem prepare_pull {q : ℕ} {h : q < n} {N : ℕ} {l : List (ℕ × Bool)} (low : Low l N) {W : Word n} (z : (Word.Z q h).comm W = true) {w : Assertion n}
    (k : At (N + 1) l (.is W.pauli) w) : At N l (.is (prepared_is q h W).pauli) ((prepare q h).pull N w) := by
  have e : (prepare q h).pull N w = Assertion.join (.Z q h) (((fix (.back 0) (.X q h)).pull (N + 1) w).last N false)
      (((fix (.back 0) (.X q h)).pull (N + 1) w).last N true) := by
    rw [prepare, Circuit.pull, Circuit.pull, if_pos (good_Z q h)]; rfl
  intro s len; obtain ⟨u, s, rfl, e'⟩ := cut N len; rw [e, low_iff low e' u]
  constructor <;> intro x
  · have one := fun r => fix_pull (r := r) (good_X q h) e' ((k (r :: s) (by simp [e'])).1 ((low_iff low e' [r]).2 x))
    rw [join_is (b := W) (c := swapped (.X q h) W) _ (by rw [at_last_long e']; simpa using one false) (by rw [at_last_long e']; simpa using one true)]
    exact pick_prepared z _
  · have one := fun r : Bool => (k (r :: s) (by simp [e'])).2 (fun c => x ((low_iff low e' [r]).1 c))
    refine join_any _ ?_ ?_ <;> rw [at_last_long e'] <;> exact Quiet.nothing (fix_quiet h N) _ _ (by simp [e']) (one _)
where
  low_iff {l : List (ℕ × Bool)} {N : ℕ} {s : Record} (low : Low l N) (e : s.length = N) (u : Record) : holds l (u ++ s) ↔ holds l s := by
    subst e; exact low.holds u
theorem prepare_nil {q : ℕ} {h : q < n} {N : ℕ} {w : Assertion n} (k : Nil (N + 1) w) : Nil N ((prepare q h).pull N w) := by
  have e : (prepare q h).pull N w = Assertion.join (.Z q h) (((fix (.back 0) (.X q h)).pull (N + 1) w).last N false)
      (((fix (.back 0) (.X q h)).pull (N + 1) w).last N true) := by
    rw [prepare, Circuit.pull, Circuit.pull, if_pos (good_Z q h)]; rfl
  have one : Nil (N + 1) ((fix (.back 0) (.X q h)).pull (N + 1) w) := fun s len =>
    Quiet.nothing (fix_quiet h N) _ s len (k s len)
  intro s len; rw [e]; exact Assertion.join_any _ (one.last false s len) (one.last true s len)

/-! ## What is right for one course of events -/

/-- The assertion `{ W }`, or none -/
def want : Option (Word n) → Want n
  | none => .any
  | some W => .is W.pauli
/-- `M ↦ A M B` -/
def mid (A B : Oper n) : Oper n →ₗ[ℂ] Oper n where
  toFun M := A * M * B
  map_add' _ _ := by simp only [mul_add, add_mul]
  map_smul' _ _ := by simp only [mul_smul_comm, smul_mul_assoc, RingHom.id_apply]
theorem mid_eq (A B M : Oper n) : mid A B M = A * M * B := rfl

/-- `c` has a derivation from `{ X }`, where `l` holds, to `{ w }`. -/
def Reach (c : Circuit n) (N : ℕ) (l : List (ℕ × Bool)) (w : Assertion n) (X : Option (Word n)) : Prop :=
  ∃ d : Derivation n, d.circuit = c ∧ d.ok N w = true ∧ At N l (want X) (d.first w)
/-- With the command `c` in front, a derivation that starts with `{ after }` becomes one that starts with `{ X }`. -/
def Front (c : Circuit n) (N : ℕ) (l : List (ℕ × Bool)) (after : Assertion n) (X : Option (Word n)) : Prop :=
  ∀ d w, Derivation.first w d = after → d.ok (N + c.size) w = true → Reach (.seq c d.circuit) N l w X

/-- All that is needed about `c`, if `l` holds before and `l₁` afterwards.  `E M` is the sum of all `K† M K`, where `K` is what `c` does.  `T` says
which assertions can be before. -/
structure Facts (c : Circuit n) (N : ℕ) (l : List (ℕ × Bool)) (N₁ : ℕ) (l₁ : List (ℕ × Bool)) (E : Oper n →ₗ[ℂ] Oper n)
    (T : Assertion n → Option (Word n) → Prop) : Prop where
  size : N₁ = N + c.size
  sub : ∀ f ∈ l, f ∈ l₁
  low : Low l₁ N₁
  run : ∃ Ls : List (Oper n), (∀ L ∈ Ls, ∀ s : Record, s.length = N → holds l s → ∃ t, holds l₁ t ∧ Run c.prog s t L) ∧
    ∀ X F M, dot X (E M * F) = (Ls.map fun L => dot (L * X) (M * (L * F))).sum
  /-- a step backwards -/
  back : ∀ {W : Word n} {after}, At N₁ l₁ (want (some W)) after → ∀ Φ, Pos Φ (E W.pauli.op) → ∃ W', T after (some W') ∧ Pos Φ W'.pauli.op
  same : ∀ {v after}, At N₁ l₁ (want (some (Word.one.sg v))) after → T after (some (Word.one.sg v))
  nil : ∀ {after}, Nil N₁ after → T after none
  /-- If this course of events is not possible, then a sum of results never has the value that it has here. -/
  never : ∀ Φ, Pos Φ 1 → ¬Pos Φ (E 1) → ∃ m v, (m, v) ∈ l₁ ∧ ∀ after, At N₁ l₁ (want (some (Word.one.sg v))) after →
    T after none ∨ ∃ W', T after (some W') ∧ Pos ((if v then 1 else -1 : ℂ) • Φ) W'.pauli.op

theorem comm_one (p : Word n) (v : Bool) : p.comm (Word.one.sg v) = true := by
  rw [← Word.pauli_comm, Word.pauli_sg, Pauli.comm_sg, Word.pauli_one]; simp [Pauli.comm, Pauli.one]
theorem good_one (v : Bool) : (Word.one.sg v : Word n).good = true := by
  rw [← Word.pauli_good, Pauli.good, decide_eq_true_iff, Word.pauli_sg, Word.pauli_one]
  cases v <;> simp [Pauli.sg, Pauli.mul, Pauli.one, Pauli.neg, twice]; decide
theorem one_ne : (1 : Oper n) ≠ 0 := fun h => by
  have := congrFun (congrArg (fun K : Oper n => K fun _ => 1) h) 0; simp at this
theorem op_inj {a b : Pauli n} (g : a.good = true) (e : b.op = a.op) : b = a := by
  refine near g ?_
  obtain ⟨r, pos, h, z⟩ := dot_self a.op
  rw [e, h, Complex.ofReal_re]
  refine lt_of_le_of_ne pos fun c => one_ne (n := n) ?_
  rw [← op_good g, z c.symm, mul_zero]

theorem front_line {c : Circuit n} {N : ℕ} {l : List (ℕ × Bool)} {a after : Assertion n} {X : Option (Word n)} (s : step N a c after = true)
    (h : At N l (want X) a) : Front c N l after X := by
  rintro d w rfl k; exact ⟨.line a c d, rfl, by simp [Derivation.ok, s, k], h⟩

/-- A line without a new name: it is enough that `pull` finds something. -/
theorem front_pull {c : Circuit n} {N : ℕ} {l : List (ℕ × Bool)} {after : Assertion n} {X : Option (Word n)}
    (st : ∀ a, step N a c after = a.both (fun a b => a = b) (c.pull N after)) (h : At N l (want X) (c.pull N after)) :
    ∀ Y, X = Y ∨ X = none → Front c N l after Y := by
  intro Y k
  obtain ⟨A, a, b⟩ := choose h Y k
  exact front_line (by rw [st]; exact b) a
where
  /-- Something that is right before an assertion -/
  choose {N : ℕ} {l : List (ℕ × Bool)} {w : Assertion n} {X : Option (Word n)} (h : At N l (want X) w) (Y : Option (Word n)) (k : X = Y ∨ X = none) :
      ∃ A : Assertion n, At N l (want Y) A ∧ A.both (fun a b => a = b) w = true := by
    have A : ∃ A : Assertion n, At N l (want Y) A := by
      cases Y with
      | none => exact ⟨.any, at_any.2 fun _ _ => rfl⟩
      | some W => exact ⟨_, at_point N l W⟩
    obtain ⟨A, a⟩ := A
    refine ⟨A, a, ?_⟩
    cases X with
    | none => exact fit_nil (W := .one) (W' := .one) (by simp) (at_any.1 h)
    | some W => rcases k with rfl | k <;> [exact fit (W := W) (W' := W) (by simp) a h; cases k]

/-! ### One command -/

theorem Quiet.facts {V : Set ℕ} {N : ℕ} {l : List (ℕ × Bool)} {c : Circuit n} (q : Quiet V N c) (k : Knows l V) (z : (0, false) ∈ l) (low : Low l N) :
    ∃ E, Facts c N l N l E (Front c N l) := by
  have st : ∀ a after, step N a c after = a.both (fun a b => a = b) (c.pull N after) := by cases q <;> (intros; rfl)
  have none : ∀ {after}, Nil N after → Front c N l after none := fun h =>
    front_pull (fun a => st a _) (at_any.2 fun s len => q.nothing _ s len (h s len)) _ (.inl rfl)
  rcases q.right k with ⟨U, U', t⟩ | stop
  · have gives : ∀ W W' : Word n, W.pauli.op * U = U * W'.pauli.op → U' * W.pauli.op * U = W'.pauli.op := fun W W' e => by
      rw [mul_assoc, e, ← mul_assoc, t.one, one_mul]
    refine ⟨mid U' U, by rw [q.size, Nat.add_zero], fun _ i => i, low, ⟨[U], ?_, fun X F M => ?_⟩, ?_, ?_, none, ?_⟩
    · rintro L (_ | ⟨_, ⟨⟩⟩) s a b; exact ⟨s, b, t.run s a b⟩
    · simp only [mid_eq, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, t.move, mul_assoc]
    · intro W after h Φ pos
      obtain ⟨W', e, h'⟩ := t.back W
      refine ⟨W', front_pull (fun a => st a _) (fun s len => ⟨fun x => h' _ s len x ((h s len).1 x), fun x => q.nothing _ s len ((h s len).2 x)⟩) _ (.inl rfl), ?_⟩
      rwa [mid_eq, gives _ _ e] at pos
    · intro v after h
      obtain ⟨W', e, h'⟩ := t.back (Word.one.sg v)
      have : W' = Word.one.sg v := by
        refine Word.inj (op_inj ((Word.pauli_good _).trans (good_one v)) ?_)
        rw [← gives _ _ e, Word.pauli_sg, Pauli.op_sg, Word.pauli_one, op_one, mul_smul_comm, smul_mul_assoc, mul_one, t.one]
      subst this
      exact front_pull (fun a => st a _) (fun s len => ⟨fun x => h' _ s len x ((h s len).1 x), fun x => q.nothing _ s len ((h s len).2 x)⟩) _ (.inl rfl)
    · intro Φ a b; rw [mid_eq, mul_one, t.one] at b; exact absurd a b
  · have all : ∀ {X} {after : Assertion n}, At N l X after → ∀ Y, Front c N l after Y := fun h Y =>
      front_pull (X := Option.none) (fun a => st a _) (fun s len => ⟨fun x => stop _ s len x, fun x => q.nothing _ s len ((h s len).2 x)⟩) _ (.inr rfl)
    exact ⟨0, by rw [q.size, Nat.add_zero], fun _ i => i, low, ⟨[], by simp, fun X F M => by simp⟩, fun _ Φ pos => absurd pos not_pos_zero, fun h => all h _,
      none, fun Φ _ _ => ⟨0, false, z, fun after h => .inl (all h _)⟩⟩

open Assertion in
theorem meas_facts {p : Word n} (g : p.good = true) {N : ℕ} {l : List (ℕ × Bool)} (low : Low l N) (b : Bool) :
    ∃ E, Facts (.meas p) N l (N + 1) ((2 ^ N, b) :: l) E (Front (.meas p) N l) := by
  have g' : p.pauli.good = true := (Word.pauli_good p).trans g
  have nil : ∀ {a w : Assertion n} v, Nil N w → a.both (seen p v) w = true := fun v h =>
    fit_nil (W := .one) (W' := .one) (by simpa [Word.sg, seen] using comm_one p false) h
  have line : ∀ {W W' : Word n} {after}, seen p b W' W = true → At (N + 1) ((2 ^ N, b) :: l) (want (some W)) after → Front (.meas p) N l after (some W') := by
    intro W W' after r h
    obtain ⟨a₁, a₂⟩ := h.last low
    refine front_line (a := point l W') ?_ (at_point N l W')
    have : ∀ v, (point l W').both (seen p v) (after.last N v) = true := fun v => by
      by_cases e : v = b
      · subst e; exact fit r (at_point N l W') a₁
      · obtain rfl : v = !b := by revert e; cases v <;> cases b <;> simp
        exact nil _ a₂
    simp [step, Assertion.measured, g, this]
  refine ⟨mid (half p.pauli b) (half p.pauli b), rfl, fun _ i => List.mem_cons_of_mem _ i, low.cons b, ⟨[half p.pauli b], ?_, fun X F M => ?_⟩, ?_, ?_, ?_, ?_⟩
  · rintro L (_ | ⟨_, ⟨⟩⟩) s a x
    refine ⟨b :: s, holds_cons.2 ⟨by subst a; exact value_top s b, ?_⟩, .meas b⟩
    subst a; exact (low.holds [b]).2 x
  · simp only [mid_eq, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, dot_half g', mul_assoc]
  · intro W after h Φ pos
    obtain ⟨W', r, pos⟩ := pos_seen g pos
    exact ⟨W', line r h, pos⟩
  · exact fun h => line (by simp [seen, comm_one]) h
  · intro after h
    exact front_line (a := .any) (by simp [step, Assertion.measured, g, nil, h.last]) (at_any.2 fun _ _ => rfl)
  · intro Φ one no
    refine ⟨2 ^ N, b, List.mem_cons_self, fun after h => .inr ⟨p, line ?_ h, ?_⟩⟩
    · have : p.mul p = .one := of_decide_eq_true g
      simp [seen, this, Word.comm]
    · rw [mid_eq, mul_one, half_half g', half, pos_half] at no
      simp only [Pos, map_add, map_smul, smul_eq_mul, Complex.add_re, LinearMap.smul_apply] at one no ⊢
      cases b <;> simp at no ⊢ <;> linarith

theorem prepare_facts (q : ℕ) (h : q < n) {N : ℕ} {l : List (ℕ × Bool)} (low : Low l N) :
    ∃ E, Facts (prepare q h) N l (N + 1) l E (Front (prepare q h) N l) := by
  have gx : (Word.X q h).pauli.good = true := (Word.pauli_good _).trans (good_X q h)
  have gz : (Word.Z q h).pauli.good = true := (Word.pauli_good _).trans (good_Z q h)
  have st : ∀ a after, step N a (prepare q h) after = a.both (fun a b => a = b) ((prepare q h).pull N after) := fun _ _ => rfl
  let x := (Word.X q h).pauli.op
  let z := half (Word.Z q h).pauli
  let E := mid (z false) (z false) + mid (z true * x) (x * z true)
  have gives : ∀ W : Word n, E W.pauli.op = if (Word.Z q h).comm W then (prepared_is q h W).pauli.op else 0 := by
    intro W
    have one : x * W.pauli.op * x = (swapped (.X q h) W).pauli.op := by
      have c := op_comm (p := (Word.X q h).pauli) (q := W.pauli); rw [Word.pauli_comm] at c
      have s : x * x = 1 := op_good gx
      unfold swapped; split at c <;> rename_i y
      · rw [if_pos y, show x * W.pauli.op = W.pauli.op * x from c, mul_assoc, s, mul_one]
      · have c : x * W.pauli.op = (-1 : ℂ) • (W.pauli.op * x) := by rw [show x * W.pauli.op = -(W.pauli.op * x) from c]; module
        rw [if_neg y, c, smul_mul_assoc, mul_assoc, s, mul_one, Word.pauli_neg, op_neg]; module
    have two : E W.pauli.op = z false * W.pauli.op * z false + z true * (swapped (.X q h) W).pauli.op * z true := by
      rw [← one]; simp only [E, LinearMap.add_apply, mid_eq, mul_assoc]
    have com : (Word.Z q h).pauli.comm (swapped (.X q h) W).pauli = (Word.Z q h).comm W := by
      unfold swapped; split
      exacts [Word.pauli_comm _ _, (Pauli.comm_sg true _ _).trans (Word.pauli_comm _ _)]
    rw [two]; simp only [z, half_mid gz, com, Word.pauli_comm]
    split
    · unfold swapped prepared_is; split
      · simp only [Pauli.op_sg, if_true, Bool.false_eq_true, if_false]; module
      · rw [show W.neg.pauli = W.pauli.sg true from rfl]
        simp only [Pauli.mul_sg, Pauli.op_sg, if_true, Bool.false_eq_true, if_false, Word.pauli_mul]; module
    · rw [add_zero]
  have line : ∀ {W : Word n} {after}, (Word.Z q h).comm W = true → At (N + 1) l (want (some W)) after →
      Front (prepare q h) N l after (some (prepared_is q h W)) := fun c h' => front_pull (fun a => st a _) (prepare_pull low c h') _ (.inl rfl)
  refine ⟨E, rfl, fun _ i => i, low.more (Nat.le_succ N), ⟨[z false, -I • x * z true], ?_, fun X F M => ?_⟩, ?_, ?_, ?_, ?_⟩
  · intro L i s a y
    have one : ∀ r : Bool, ∃ t, holds l t ∧ Run (prepare q h).prog s t ((if r then -I • x else 1) * z r) := fun r =>
      ⟨r :: s, by subst a; exact (low.holds [r]).2 y, .seq (.meas r) ((fix_is (.back 0) (good_X q h) (r :: s) _ _).2 ⟨rfl, rfl⟩)⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at i
    rcases i with rfl | rfl
    · simpa using one false
    · simpa using one true
  · have s : ∀ Y G : Oper n, dot (-I • Y) (M * (-I • G)) = dot Y (M * G) := fun Y G => by
      rw [dot_smul_left, mul_smul_comm, map_smul, smul_eq_mul, ← mul_assoc]; simp
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, smul_mul_assoc, s, mul_assoc]
    simp only [E, x, z, LinearMap.add_apply, mid_eq, add_mul, map_add, dot_half gz, dot_move gx, mul_assoc]
  · intro W after h' Φ pos; rw [gives] at pos; split at pos <;> rename_i c
    exacts [⟨_, line c h', pos⟩, absurd pos not_pos_zero]
  · intro v after h'; have := line (comm_one _ v) h'
    rwa [prepared_is, if_pos (comm_one _ v)] at this
  · exact fun h' => front_pull (fun a => st a _) (at_any.2 (prepare_nil h')) _ (.inl rfl)
  · intro Φ a b; have := gives .one
    have c : ∀ p : Word n, p.comm .one = true := fun p => comm_one p false
    rw [Word.pauli_one, op_one, if_pos (c _), prepared_is, if_pos (c _), Word.pauli_one, op_one] at this
    rw [this] at b; exact absurd a b

/-! ### Several commands -/

theorem sum_flatMap {α β : Type*} (f : α → List β) (g : β → ℂ) : ∀ l : List α, ((l.flatMap f).map g).sum = (l.map fun a => ((f a).map g).sum).sum
  | [] => rfl
  | a :: l => by rw [List.flatMap_cons, List.map_append, List.sum_append, sum_flatMap f g l]; rfl

theorem Facts.skip {N : ℕ} {l : List (ℕ × Bool)} (low : Low l N) : Facts (n := n) .skip N l N l .id (Reach .skip N l) := by
  have start : ∀ {X} {w : Assertion n}, At N l (want X) w → Reach .skip N l w X := fun h => ⟨.done, rfl, rfl, h⟩
  refine ⟨rfl, fun _ i => i, low, ⟨[1], ?_, fun X F M => by simp⟩, fun h Φ pos => ⟨_, start h, pos⟩, start, fun h => start (at_any.2 h), fun Φ a b => absurd a b⟩
  rintro L (_ | ⟨_, ⟨⟩⟩) s a b; exact ⟨s, b, .skip⟩

theorem Facts.seq {c d : Circuit n} {N N₁ N₂ : ℕ} {l l₁ l₂ : List (ℕ × Bool)} {E₁ E₂ : Oper n →ₗ[ℂ] Oper n} (f : Facts c N l N₁ l₁ E₁ (Front c N l))
    (g : Facts d N₁ l₁ N₂ l₂ E₂ (Reach d N₁ l₁)) : Facts (.seq c d) N l N₂ l₂ (E₁ ∘ₗ E₂) (Reach (.seq c d) N l) := by
  have lift : ∀ {X Y : Option (Word n)} {w}, Reach d N₁ l₁ w X → (∀ {after}, At N₁ l₁ (want X) after → Front c N l after Y) → Reach (.seq c d) N l w Y := by
    rintro X Y w ⟨d', rfl, ok, a⟩ k; exact k a d' w rfl (by rw [← f.size]; exact ok)
  obtain ⟨Ls, r₁, e₁⟩ := f.run; obtain ⟨Ms, r₂, e₂⟩ := g.run
  refine ⟨by rw [g.size, f.size, Circuit.size, Nat.add_assoc], fun _ i => g.sub _ (f.sub _ i), g.low, ⟨Ls.flatMap fun L => Ms.map (· * L), ?_, fun X F M => ?_⟩, ?_, ?_, ?_, ?_⟩
  · intro K i s a b
    obtain ⟨L, i₁, j⟩ := List.mem_flatMap.1 i; obtain ⟨M, i₂, rfl⟩ := List.mem_map.1 j
    obtain ⟨t, x, r⟩ := r₁ L i₁ s a b
    obtain ⟨u, y, q⟩ := r₂ M i₂ t (by rw [size_right c r, a, f.size]) x
    exact ⟨u, y, .seq r q⟩
  · rw [LinearMap.comp_apply, e₁, sum_flatMap]; refine congrArg List.sum (List.map_congr_left fun L _ => ?_)
    rw [e₂, List.map_map]; refine congrArg List.sum (List.map_congr_left fun M' _ => ?_)
    simp only [Function.comp_apply, mul_assoc]
  · intro W w h Φ pos
    obtain ⟨W₁, r, pos⟩ := g.back h (Φ ∘ₗ E₁) pos
    obtain ⟨d', rfl, ok, a⟩ := r
    obtain ⟨W', q, pos⟩ := f.back a Φ pos
    exact ⟨W', q d' w rfl (by rw [← f.size]; exact ok), pos⟩
  · exact fun h => lift (g.same h) f.same
  · exact fun h => lift (g.nil h) fun a => f.nil (at_any.1 a)
  · intro Φ one no
    by_cases p : Pos Φ (E₁ 1)
    · obtain ⟨m, v, i, k⟩ := g.never (Φ ∘ₗ E₁) p no
      refine ⟨m, v, i, fun w h => ?_⟩
      rcases k w h with r | ⟨W₁, r, pos⟩
      · exact .inl (lift r fun a => f.nil (at_any.1 a))
      · obtain ⟨d', rfl, ok, a⟩ := r
        obtain ⟨W', q, pos⟩ := f.back a ((if v then 1 else -1 : ℂ) • Φ) pos
        exact .inr ⟨W', q d' w rfl (by rw [← f.size]; exact ok), pos⟩
    · obtain ⟨m, v, i, k⟩ := f.never Φ one p
      refine ⟨m, v, g.sub _ i, fun w h => ?_⟩
      obtain ⟨d', rfl, ok, a⟩ := g.same h
      rcases k _ a with q | ⟨W', q, pos⟩
      · exact .inl (q d' w rfl (by rw [← f.size]; exact ok))
      · exact .inr ⟨W', q d' w rfl (by rw [← f.size]; exact ok), pos⟩

/-! ### Two branches -/

/-- `if e { c } else { d }`, where the branch `t` is taken if `b` is the value of `e` -/
def ite_of (b : Bool) (e : Cond) (t o : Circuit n) : Circuit n := if b then .ite e t o else .ite e o t
def ite_of.cond (b : Bool) (e : Cond) : Cond := if b then e else .not e
/-- What has to hold after the branch `t`, so that `after` holds after both -/
def ite_of.under (N : ℕ) (b : Bool) (e : Cond) (t o : Circuit n) (after : Assertion n) : Assertion n :=
  Circuit.unpad (N + t.size) (o.size - t.size) (.only N (ite_of.cond b e) after)

theorem ite_of.size (b : Bool) (e : Cond) (t o : Circuit n) : (ite_of b e t o).size = max t.size o.size := by
  cases b
  exacts [Nat.max_comm _ _, rfl]
theorem ite_of.pads (N : ℕ) (t o : Circuit n) : N + t.size + (o.size - t.size) = N + max t.size o.size := by omega
theorem ite_of.det {b : Bool} {e : Cond} {N : ℕ} {s : Record} (h : (e.early N).at s = b) : ((ite_of.cond b e).early N).at s = true := by
  cases b <;> simp [ite_of.cond, Cond.early, Cond.at, h]

theorem front_side {V : Set ℕ} {N : ℕ} {l l₂ : List (ℕ × Bool)} (b : Bool) {e : Cond} (u : e.uses V N) (hb : ∀ s, holds l s → (e.early N).at s = b)
    (sub : ∀ f ∈ l, f ∈ l₂) {t o : Circuit n} (none : ∀ w, Nil (N + o.size) w → ∃ d : Derivation n, d.circuit = o ∧ d.ok N w = true ∧ Nil N (d.first w))
    {X : Option (Word n)} {Y : Want n} {after : Assertion n} (ha : At (N + max t.size o.size) l₂ Y after)
    (r : Reach t N l (ite_of.under N b e t o after) X) (Z : Option (Word n)) (k : X = Z ∨ X = Option.none) : Front (ite_of b e t o) N l after Z := by
  obtain ⟨dt, rfl, okt, att⟩ := r
  have hb₂ : ∀ s, holds l₂ s → (e.early N).at s = b := fun s h => hb s fun f i => h f (sub f i)
  have other : Nil (N + o.size) (ite_of.under N (!b) e o dt.circuit after) := by
    refine Nil.unpad ?_
    rw [ite_of.pads, Nat.max_comm]
    refine ha.only_nil fun s x => ?_
    cases b <;> simp [ite_of.cond, Cond.early, Cond.at, hb₂ s x]
  obtain ⟨dn, rfl, okn, nil⟩ := none _ other
  rintro d w rfl ok
  rw [ite_of.size] at ok
  cases b
  · have br : At N l (want X) (.branch N e (dn.first (ite_of.under N true e dn.circuit dt.circuit (d.first w))) (dt.first (ite_of.under N false e dt.circuit dn.circuit (d.first w)))) := by
      intro s len; rw [at_branch_long u]
      refine ⟨fun x => ?_, fun x => ?_⟩
      · rw [hb s x]; exact (att s len).1 x
      · split
        exacts [nil s len, (att s len).2 x]
    obtain ⟨A, a, h⟩ := front_pull.choose br Z k
    refine ⟨.cases A e dn dt d, rfl, ?_, a⟩
    simp only [Derivation.ok, Bool.and_eq_true]
    exact ⟨⟨⟨h, okn⟩, okt⟩, by rwa [Nat.max_comm]⟩
  · have br : At N l (want X) (.branch N e (dt.first (ite_of.under N true e dt.circuit dn.circuit (d.first w))) (dn.first (ite_of.under N false e dn.circuit dt.circuit (d.first w)))) := by
      intro s len; rw [at_branch_long u]
      refine ⟨fun x => ?_, fun x => ?_⟩
      · rw [hb s x]; exact (att s len).1 x
      · split
        exacts [(att s len).2 x, nil s len]
    obtain ⟨A, a, h⟩ := front_pull.choose br Z k
    refine ⟨.cases A e dt dn d, rfl, ?_, a⟩
    simp only [Derivation.ok, Bool.and_eq_true]
    exact ⟨⟨⟨h, okt⟩, okn⟩, ok⟩

theorem Pads.run {N k : ℕ} {l l' : List (ℕ × Bool)} {z : Bool} (p : Pads N k l l' z) : z = true → Low l N → ∀ s : Record, s.length = N → holds l s →
    ∃ t, holds l' t ∧ Run (Circuit.pad k : Prog n) s t 1 := by
  induction p with
  | zero => exact fun _ _ s _ h => ⟨s, h, .skip⟩
  | @succ N k l l' z v p ih =>
    intro h low s len x
    cases v <;> simp only [Bool.not_true, Bool.not_false, Bool.true_and, Bool.false_and, Bool.false_eq_true] at h
    obtain ⟨t, a, r⟩ := ih h (low.cons false) (false :: s) (by simp [len]) (holds_cons.2 ⟨by subst len; exact value_top s false, by subst len; exact (low.holds [false]).2 x⟩)
    refine ⟨t, a, ?_⟩
    have := Run.seq (Run.meas (p := (.one : Pauli n)) (s := s) false) r
    have e : (1 : Oper n) * ((2 : ℂ)⁻¹ • (1 + (if false = true then -1 else 1 : ℂ) • (Pauli.one : Pauli n).op)) = 1 := by
      rw [op_one, one_mul]; simp only [Bool.false_eq_true, if_false]; module
    rwa [e] at this

theorem Facts.side {V : Set ℕ} {N Nt : ℕ} {l lt l₂ : List (ℕ × Bool)} (b : Bool) {e : Cond} (u : e.uses V N) (hb : ∀ s, holds l s → (e.early N).at s = b)
    {t o : Circuit n} (none : ∀ w, Nil (N + o.size) w → ∃ d : Derivation n, d.circuit = o ∧ d.ok N w = true ∧ Nil N (d.first w))
    {E : Oper n →ₗ[ℂ] Oper n} (f : Facts t N l Nt lt E (Reach t N l)) {z : Bool} (p : Pads Nt (o.size - t.size) lt l₂ z) :
    ∃ E', Facts (LogicalQ.ite_of b e t o) N l (N + max t.size o.size) l₂ E' (Front (LogicalQ.ite_of b e t o) N l) := by
  have hN := f.size; subst hN
  have sub : ∀ f' ∈ l, f' ∈ l₂ := fun _ i => p.sub _ (f.sub _ i)
  have hb₂ : ∀ s, holds l₂ s → (e.early N).at s = b := fun s h => hb s fun f i => h f (sub f i)
  have low : Low l₂ (N + max t.size o.size) := by rw [← ite_of.pads]; exact p.low f.low
  have under : ∀ {X} {after : Assertion n}, At (N + max t.size o.size) l₂ X after → At (N + t.size) lt (if z then X else .any) (ite_of.under N b e t o after) := by
    intro X after h
    refine p.unpad f.low ?_
    rw [ite_of.pads]; exact h.only fun s x => ite_of.det (hb₂ s x)
  have nil : ∀ {after : Assertion n}, Nil (N + max t.size o.size) after → Front (LogicalQ.ite_of b e t o) N l after Option.none := fun h => by
    have := under (at_any.2 h); rw [ite_self] at this
    exact front_side b u hb sub none (at_any.2 h) (f.nil (at_any.1 this)) _ (.inl rfl)
  have go := fun {X Y} {after : Assertion n} (ha : At (N + max t.size o.size) l₂ Y after) (r : Reach t N l (ite_of.under N b e t o after) X) =>
    front_side b u hb sub none ha r
  cases z
  · have dead : ∀ {X} {after : Assertion n}, At (N + max t.size o.size) l₂ X after → ∀ Z, Front (LogicalQ.ite_of b e t o) N l after Z := fun h Z =>
      go h (f.nil (at_any.1 (under h))) Z (.inr rfl)
    obtain ⟨i, hi⟩ := p.one rfl
    exact ⟨0, by rw [ite_of.size], sub, low, ⟨[], by simp, fun X F M => by simp⟩, fun _ Φ pos => absurd pos not_pos_zero, fun h => dead h _, nil,
      fun Φ _ _ => ⟨_, true, hi, fun after h => .inl (dead h _)⟩⟩
  · simp only [if_true] at under
    obtain ⟨Ls, r, e'⟩ := f.run
    refine ⟨E, by rw [ite_of.size], sub, low, ⟨Ls, ?_, e'⟩, ?_, fun h => go h (f.same (under h)) _ (.inl rfl), nil, ?_⟩
    · intro L i s a x
      obtain ⟨t', y, q⟩ := r L i s a x
      obtain ⟨t₂, y₂, q₂⟩ := p.run (n := n) rfl f.low t' (by rw [size_right t q, a]) y
      refine ⟨t₂, y₂, ?_⟩
      have := q.seq q₂; rw [one_mul] at this
      have now := hb s x; rw [Cond.now a] at now
      cases b
      exacts [.no now this, .yes now this]
    · intro W after h Φ pos
      obtain ⟨W', r, pos⟩ := f.back (under h) Φ pos
      exact ⟨W', go h r _ (.inl rfl), pos⟩
    · intro Φ one no
      obtain ⟨m, v, i, k⟩ := f.never Φ one no
      refine ⟨m, v, p.sub _ i, fun after h => ?_⟩
      rcases k _ (under h) with r | ⟨W', r, pos⟩
      exacts [.inl (go h r _ (.inl rfl)), .inr ⟨W', go h r _ (.inl rfl), pos⟩]

/-! ## Programs without recursion -/

/-- A circuit as it is written for a program, one command after the other.  After `N` results, those in `V` have a name, and `V'` is this set at
the end.  The result of `q ← |0⟩` has no name.  A condition uses only results that have a name. -/
inductive Plain : Set ℕ → ℕ → Circuit n → Set ℕ → Prop
  | done {V N} : Plain V N .skip V
  | quiet {V V' N c d} : Quiet V N c → Plain V N d V' → Plain V N (.seq c d) V'
  | meas {V V' N p d} : p.good = true → Plain (insert N V) (N + 1) d V' → Plain V N (.seq (.meas p) d) V'
  | prepare {V V' N d} (q : ℕ) (h : q < n) : Plain V (N + 1) d V' → Plain V N (.seq (.prepare q h) d) V'
  /-- After two branches, a result has a name if it has one in both, or if it was not measured in one of them. -/
  | ite {V V' V₁ V₂ V₃ N e c c' d} : e.uses V N → Plain V N c V₁ → Plain V N c' V₂ →
      (∀ i ∈ V₃, i < N + max c.size c'.size ∧ (i ∈ V₁ ∨ N + c.size ≤ i) ∧ (i ∈ V₂ ∨ N + c'.size ≤ i)) →
      Plain V₃ (N + max c.size c'.size) d V' → Plain V N (.seq (.ite e c c') d) V'

/-- If nothing is asked afterwards, nothing has to hold before. -/
theorem Plain.nothing {V V' : Set ℕ} {N : ℕ} {c : Circuit n} (p : Plain V N c V') : ∀ w, Nil (N + c.size) w →
    ∃ d : Derivation n, d.circuit = c ∧ d.ok N w = true ∧ Nil N (d.first w) := by
  have line : ∀ {N : ℕ} {c : Circuit n} {after : Assertion n} (d : Derivation n) (w), d.first w = after → d.ok (N + c.size) w = true →
      (∀ a, step N a c after = a.both (fun a b => a = b) (c.pull N after)) → Nil N (c.pull N after) →
      ∃ d' : Derivation n, d'.circuit = .seq c d.circuit ∧ d'.ok N w = true ∧ Nil N (d'.first w) := by
    rintro N c _ d w rfl ok st h
    refine ⟨.line .any c d, rfl, ?_, fun _ _ => rfl⟩
    simp only [Derivation.ok, Bool.and_eq_true]
    exact ⟨by rw [st]; exact fit_nil (W := .one) (W' := .one) (by simp) h, ok⟩
  induction p with
  | done => exact fun w h => ⟨.done, rfl, rfl, h⟩
  | @quiet V V' N c d q _ ih =>
    intro w h
    obtain ⟨d', rfl, ok, k⟩ := ih w (by rwa [Circuit.size, q.size, Nat.zero_add] at h)
    exact line d' w rfl (by rwa [q.size]) (by cases q <;> (intros; rfl)) fun s len => q.nothing _ s len (k s len)
  | @meas V V' N p d g _ ih =>
    intro w h
    obtain ⟨d', rfl, ok, k⟩ := ih w (by rwa [Circuit.size, Circuit.size, ← Nat.add_assoc] at h)
    refine ⟨.line .any (.meas p) d', rfl, ?_, fun _ _ => rfl⟩
    have : ∀ v, (Assertion.any : Assertion n).both (Assertion.seen p v) ((d'.first w).last N v) = true := fun v =>
      fit_nil (W := .one) (W' := .one) (by simpa [Word.sg, Assertion.seen] using comm_one p false) (k.last v)
    simp [Derivation.ok, step, Assertion.measured, g, this, Circuit.size, ok]
  | @prepare V V' N d q hq _ ih =>
    intro w h
    obtain ⟨d', rfl, ok, k⟩ := ih w (by rwa [Circuit.size, ← Nat.add_assoc] at h)
    exact line d' w rfl ok (fun _ => rfl) (prepare_nil k)
  | @ite V V' V₁ V₂ V₃ N e c c' d u _ _ _ _ hc hd ih =>
    intro w h
    obtain ⟨d', rfl, ok, k⟩ := ih w (by rwa [Circuit.size, Circuit.size, ← Nat.add_assoc] at h)
    have only : ∀ e : Cond, Nil (N + max c.size c'.size) (.only N e (d'.first w)) := fun e s len => by rw [at_only_long, k s len, ite_self]
    obtain ⟨y, rfl, oky, ky⟩ := hc _ (Nil.unpad (k := c'.size - c.size) (w := .only N e (d'.first w)) (by rw [ite_of.pads]; exact only _))
    obtain ⟨z, rfl, okz, kz⟩ := hd _ (Nil.unpad (k := y.circuit.size - c'.size) (w := .only N (.not e) (d'.first w)) (by rw [ite_of.pads, Nat.max_comm]; exact only _))
    refine ⟨.cases .any e y z d', rfl, ?_, fun _ _ => rfl⟩
    simp only [Derivation.ok, Bool.and_eq_true]
    refine ⟨⟨⟨fit_nil (N := N) (W := .one) (W' := .one) (by simp) fun s len => ?_, oky⟩, okz⟩, ok⟩
    rw [at_branch_long u]; split
    exacts [ky s len, kz s len]

/-- **Every course of events is one of finitely many cases**, and in each of them all of `Facts` is right. -/
theorem Plain.split {V V' : Set ℕ} {N : ℕ} {c : Circuit n} (p : Plain V N c V') {T : List (ℕ × Bool) → Prop}
    (cases : ∀ m l, T ((m, true) :: l) → T ((m, false) :: l) → T l) : ∀ {l}, Knows l V → (0, false) ∈ l → Low l N →
    (∀ N' l' E, Facts c N l N' l' E (Reach c N l) → Knows l' V' → T l') → T l := by
  induction p with
  | done => exact fun k _ low h => h _ _ _ (.skip low) k
  | quiet q _ ih =>
    intro l k z low h
    obtain ⟨E, f⟩ := q.facts k z low
    exact ih k z low fun _ _ _ g => h _ _ _ (f.seq g)
  | @meas V V' N p d g _ ih =>
    intro l k z low h
    have one : ∀ b, T ((2 ^ N, b) :: l) := fun b => by
      obtain ⟨E, f⟩ := meas_facts g low b
      refine ih (l := (2 ^ N, b) :: l) ?_ (List.mem_cons_of_mem _ z) (low.cons b) fun _ _ _ g => h _ _ _ (f.seq g)
      rintro i (rfl | i)
      · exact ⟨b, List.mem_cons_self⟩
      · obtain ⟨v, i⟩ := k _ i; exact ⟨v, List.mem_cons_of_mem _ i⟩
    exact cases _ _ (one true) (one false)
  | prepare q hq _ ih =>
    intro l k z low h
    obtain ⟨E, f⟩ := prepare_facts q hq low
    exact ih k z (low.more (Nat.le_succ _)) fun _ _ _ g => h _ _ _ (f.seq g)
  | @ite V V' V₁ V₂ V₃ N e c c' d u pc pd names _ hc hd ih =>
    intro l k z low h
    obtain ⟨b, hb⟩ := Cond.det u k
    cases b
    · refine hd k z low fun Nt lt E f kt => ?_
      refine Pads.split cases (c.size - c'.size) (N := Nt) fun l₂ z' p => ?_
      obtain ⟨E', f'⟩ := f.side false u hb pc.nothing p
      have hN := f.size; subst hN
      rw [Nat.max_comm] at f'
      refine ih (l := l₂) (fun i j => ?_) (p.sub _ (f.sub _ z)) f'.low fun _ _ _ g => h _ _ _ (f'.seq g)
      obtain ⟨a, -, a' | a'⟩ := names i j
      · obtain ⟨v, x⟩ := kt i a'; exact ⟨v, p.sub _ x⟩
      · exact p.known i a' (by omega)
    · refine hc k z low fun Nt lt E f kt => ?_
      refine Pads.split cases (c'.size - c.size) (N := Nt) fun l₂ z' p => ?_
      obtain ⟨E', f'⟩ := f.side true u hb pd.nothing p
      have hN := f.size; subst hN
      refine ih (l := l₂) (fun i j => ?_) (p.sub _ (f.sub _ z)) f'.low fun _ _ _ g => h _ _ _ (f'.seq g)
      obtain ⟨a, a' | a', -⟩ := names i j
      · obtain ⟨v, x⟩ := kt i a'; exact ⟨v, p.sub _ x⟩
      · exact p.known i a' (by omega)

/-! ## The checks of the input -/

theorem comm_mul_right {p a b : Pauli n} (h : p.comm a = true) (k : p.comm b = true) : p.comm (a.mul b) = true := by
  simp only [Pauli.comm, decide_eq_true_eq] at *; simp only [Pauli.mul, dotProduct_add, add_dotProduct, h, k]
theorem comm_symm {p q : Pauli n} (h : p.comm q = true) : q.comm p = true := by simpa [Pauli.comm, eq_comm] using h
theorem mul_comm_of {p q : Pauli n} (h : p.comm q = true) : p.mul q = q.mul p := by
  simp only [Pauli.comm, decide_eq_true_eq] at h; simp only [Pauli.mul, h, add_comm]

section Checks
variable {S : List (Word n)}
theorem span_comm {a : Word n} : ∀ {S : List (Word n)}, (∀ s ∈ S, a.comm s = true) → ∀ m, a.pauli.comm (Word.span S m).pauli = true
  | [], _, m => by rw [Word.span, Word.pauli_one]; simp [Pauli.comm, Pauli.one]
  | s :: S, h, m => by
    have ih := span_comm (S := S) (fun t k => h t (List.mem_cons_of_mem s k)) (m / 2)
    rw [Word.span]; split
    · rw [Word.pauli_mul]; exact comm_mul_right ((Word.pauli_comm _ _).trans (h s List.mem_cons_self)) ih
    · exact ih
theorem span_good : ∀ {S : List (Word n)}, (∀ s ∈ S, s.good = true) → (∀ s ∈ S, ∀ t ∈ S, s.comm t = true) → ∀ m, (Word.span S m).pauli.good = true
  | [], _, _, m => by rw [Word.span]; exact (Word.pauli_good _).trans (good_one false)
  | s :: S, g, c, m => by
    have ih := span_good (S := S) (fun t k => g t (List.mem_cons_of_mem s k))
      (fun t k u j => c t (List.mem_cons_of_mem s k) u (List.mem_cons_of_mem s j)) (m / 2)
    rw [Word.span]; split
    · have x := span_comm (a := s) (S := S) (fun t k => c s List.mem_cons_self t (List.mem_cons_of_mem s k)) (m / 2)
      have g' := (Word.pauli_good s).trans (g s List.mem_cons_self)
      rw [Word.pauli_mul, Pauli.good, decide_eq_true_iff]
      refine op_inj (a := .one) (by simp [Pauli.good, Pauli.mul, Pauli.one, twice]) ?_
      have com := op_comm (p := s.pauli) (q := (Word.span S (m / 2)).pauli); rw [if_pos x] at com
      rw [op_mul, op_mul, op_one, mul_assoc, ← mul_assoc (Word.span S (m / 2)).pauli.op, ← com, mul_assoc, ← mul_assoc, op_good ih, mul_one, op_good g']
    · exact ih

/-- The states on which all checks have the value 1 -/
noncomputable def proj : List (Word n) → Oper n
  | [] => 1
  | s :: S => proj S * half s.pauli false
noncomputable def projT : List (Word n) → Oper n
  | [] => 1
  | s :: S => half s.pauli false * projT S
theorem proj_move : ∀ {S : List (Word n)}, (∀ s ∈ S, s.good = true) → ∀ K L, dot (proj S * K) L = dot K (projT S * L)
  | [], _, K, L => by simp [proj, projT]
  | s :: S, g, K, L => by
    rw [proj, projT, mul_assoc, proj_move fun t k => g t (List.mem_cons_of_mem s k), dot_half ((Word.pauli_good s).trans (g s List.mem_cons_self)), mul_assoc]
theorem proj_comm {a : Word n} : ∀ {S : List (Word n)}, (∀ s ∈ S, s.comm a = true) → a.pauli.op * proj S = proj S * a.pauli.op
  | [], _ => by simp [proj]
  | s :: S, h => by
    rw [proj, ← mul_assoc, proj_comm fun t k => h t (List.mem_cons_of_mem s k), mul_assoc, half_comm false ((Word.pauli_comm s a).trans (h s List.mem_cons_self)), mul_assoc]
theorem proj_fix : ∀ {S : List (Word n)}, (∀ s ∈ S, s.good = true) → (∀ s ∈ S, ∀ t ∈ S, s.comm t = true) → ∀ s ∈ S, s.pauli.op * proj S = proj S
  | t :: S, g, c, s, i => by
    have sub := fun {u : Word n} (k : u ∈ S) => List.mem_cons_of_mem t k
    rcases List.mem_cons.1 i with rfl | i
    · have gs := op_good ((Word.pauli_good s).trans (g s List.mem_cons_self))
      rw [proj, ← mul_assoc, proj_comm fun u k => c u (sub k) s List.mem_cons_self, mul_assoc]; congr 1
      simp only [half, mul_smul_comm, mul_add, mul_one, gs, Bool.false_eq_true, if_false, one_smul, add_comm]
    · rw [proj, ← mul_assoc, proj_fix (fun u k => g u (sub k)) (fun u k v j => c u (sub k) v (sub j)) s i]
theorem proj_state {ψ : State n} : ∀ {S : List (Word n)}, (∀ s ∈ S, s.pauli.op ψ = ψ) → proj S ψ = ψ
  | [], _ => rfl
  | s :: S, h => by
    have : half s.pauli false ψ = ψ := by
      simp only [half, Bool.false_eq_true, if_false, one_smul, LinearMap.smul_apply, LinearMap.add_apply, Module.End.one_apply, h s List.mem_cons_self]
      module
    rw [proj, Module.End.mul_apply, this, proj_state fun t k => h t (List.mem_cons_of_mem s k)]

theorem pos_proj : ∀ {S : List (Word n)}, (∀ s ∈ S, s.good = true) → ∀ (b : Pauli n) (Φ : Oper n →ₗ[ℂ] ℂ), Pos Φ (projT S * b.op * proj S) →
    ∃ m, Pos Φ ((Word.span S m).pauli.mul b).op
  | [], _, b, Φ, h => ⟨0, by simpa [projT, proj, Word.span, Word.pauli_one, op_mul, op_one] using h⟩
  | s :: S, g, b, Φ, h => by
    have g' := (Word.pauli_good s).trans (g s List.mem_cons_self)
    obtain ⟨m, k⟩ := pos_proj (S := S) (fun t k => g t (List.mem_cons_of_mem s k)) b (Φ ∘ₗ mid (half s.pauli false) (half s.pauli false))
      (by simpa [Pos, mid_eq, projT, proj, mul_assoc] using h)
    have k : Pos Φ (half s.pauli false * ((Word.span S m).pauli.mul b).op * half s.pauli false) := k
    rw [half_mid g'] at k; split at k
    · rcases pos_add (pos_half.1 k) with k | k
      · exact ⟨2 * m, by rw [Word.span, if_neg (by simp), Nat.mul_div_cancel_left m (by norm_num)]; exact k⟩
      · refine ⟨2 * m + 1, ?_⟩
        rw [Word.span, if_pos (by simp), show (2 * m + 1) / 2 = m by omega, Word.pauli_mul, op_mul, op_mul, mul_assoc]
        simpa [Pauli.sg, op_mul] using k
    · exact absurd k not_pos_zero

/-- An operator that does the same as `a` on these states is `a` times some checks. -/
theorem same_up_to {S : List (Word n)} (g : ∀ s ∈ S, s.good = true) (c : ∀ s ∈ S, ∀ t ∈ S, s.comm t = true) {a b : Word n} (ga : a.good = true)
    (ca : ∀ s ∈ S, s.comm a = true) (h : 0 < (dot (a.pauli.op * proj S) (b.pauli.op * proj S)).re) : ∃ m, b = a.mul (.span S m) := by
  rw [proj_comm ca, proj_move g, ← mul_assoc] at h
  obtain ⟨m, k⟩ := pos_proj g b.pauli (dot a.pauli.op) h
  refine ⟨m, Word.inj ?_⟩
  have e := near ((Word.pauli_good a).trans ga) k
  have ca' : ∀ s ∈ S, a.comm s = true := fun s i => by
    rw [← Word.pauli_comm]; exact comm_symm ((Word.pauli_comm s a).trans (ca s i))
  rw [Word.pauli_mul, mul_comm_of (span_comm ca' m), ← e, mul_good (span_good g c m)]
end Checks

/-! ## The theorem -/

/-- **A proof with cases.**  `lines`, `cases` and `never` are the rules `H_lines`, `H_cases` and `H_never` of `Block.lean`; everything that they
ask can be computed. -/
inductive Derived (S : List (Word n)) (c : Circuit n) : List (ℕ × Bool) → Word n → Assertion n → Prop
  | lines {l A B} (A' : Word n) (d : Derivation n) (m : ℕ) : d.circuit = c → A' = A.mul (.span S m) →
      (Assertion.both (fun a b => a = b) (.is A' 0) (d.first (B.within l)) && B.definite && d.ok 0 (B.within l)) = true → Derived S c l A B
  | cases {l A B} (m : ℕ) : Derived S c ((m, true) :: l) A B → Derived S c ((m, false) :: l) A B → Derived S c l A B
  | never {l A B} (l' : List (ℕ × Bool)) (m : ℕ) (v : Bool) : Derived S c l' (Word.one.sg v) (.is .one m) →
      (((m, !v) :: l').all fun f => l.contains f) = true → (S.all fun s => s.comm A) = true → B.definite = true → Derived S c l A B

theorem Derived.right {S : List (Word n)} {c : Circuit n} {l A B} (t : Derived S c l A B) : OnIf S c l A B := by
  induction t with
  | lines A' d m same e h => subst same; exact H_lines d m e h
  | cases m _ _ yes no => exact H_cases m yes no
  | never l' m v _ sub a d h => exact H_never h sub a d

/-- All sums of an assertion are about results that have a name. -/
def Assertion.uses (V : Set ℕ) : Assertion n → Prop
  | is _ m => ∀ i, m.testBit i = true → i ∈ V
  | cases m a b => (∀ i, m.testBit i = true → i ∈ V) ∧ a.uses V ∧ b.uses V
  | _ => True
theorem Assertion.det {B : Assertion n} {V : Set ℕ} {l : List (ℕ × Bool)} (d : B.definite = true) (u : B.uses V) (k : Knows l V) :
    ∃ W : Word n, ∀ s, holds l s → B.at s = .is W.pauli := by
  induction B with
  | any | fail => cases d
  | is p m =>
    obtain ⟨b, h⟩ := Knows.sum m fun i a => k i (u i a)
    exact ⟨p.sg b, fun s x => by rw [Assertion.at, h s x, Word.pauli_sg]⟩
  | cases m a b ha hb =>
    simp only [definite, Bool.and_eq_true] at d
    obtain ⟨v, h⟩ := Knows.sum m fun i a => k i (u.1 i a)
    cases v
    · obtain ⟨W, h'⟩ := hb d.2 u.2.2; exact ⟨W, fun s x => by rw [Assertion.at, h s x]; exact h' s x⟩
    · obtain ⟨W, h'⟩ := ha d.1 u.2.1; exact ⟨W, fun s x => by rw [Assertion.at, h s x]; exact h' s x⟩

/-- A derivation whose first line says `W` proves `A`, if `W` is `A` times some checks. -/
theorem Derived.of_reach {S : List (Word n)} {c : Circuit n} {l A B} {X : Option (Word n)} (d : B.definite = true)
    (r : Reach c 0 [(0, false)] (B.within l) X) (h : ∀ W, X = some W → ∃ m, W = A.mul (.span S m)) : Derived S c l A B := by
  obtain ⟨d', same, ok, a⟩ := r
  have now : ∀ s : Record, (d'.first (B.within l)).at s = want X := fun s => (a s (Nat.zero_le _)).1 (by simp [holds, value_zero])
  cases X with
  | none =>
    refine .lines _ d' 0 same rfl ?_
    rw [fit_nil (N := 0) (W := .one) (W' := .one) (by simp) fun s _ => now s, d, ok]; rfl
  | some W =>
    obtain ⟨m, e⟩ := h W rfl
    refine .lines W d' m same e ?_
    rw [both_all (N := 0) (W := W) (W' := W) (by simp) fun s _ => .inr ⟨by simp [Assertion.at, value_zero, Pauli.sg], now s⟩, d, ok]; rfl

/-- **Every true flow of a program without recursion has a proof with these rules.**  `S` are the checks of the input: they are observables, they
commute with each other and with `A`, and there is a state on which all of them have the value 1.  `B` names only results that have a name. -/
theorem complete {S : List (Word n)} {c : Circuit n} {V : Set ℕ} (p : Plain ∅ 0 c V) {A : Word n} {B : Assertion n} (gS : ∀ s ∈ S, s.good = true)
    (cS : ∀ s ∈ S, ∀ t ∈ S, s.comm t = true) (state : ∃ ψ : State n, ψ ≠ 0 ∧ ∀ s ∈ S, s.pauli.op ψ = ψ) (gA : A.good = true)
    (cA : ∀ s ∈ S, s.comm A = true) (dB : B.definite = true) (uB : B.uses V) (h : On S c A B) : Derived S c [] A B := by
  replace h := h [] rfl
  refine .cases 0 ?_ ?_
  · -- the sum 0 of no results is never 1
    obtain ⟨d, same, ok, nil⟩ := p.nothing (B.within [(0, true)]) fun s _ => within_else (by simp [holds, value_zero])
    refine .lines _ d 0 same rfl ?_
    rw [fit_nil (N := 0) (W := .one) (W' := .one) (by simp) nil, dB, ok]; rfl
  refine p.split (T := fun l => Derived S c l A B) (fun m l => .cases m) (l := [(0, false)]) (by rintro i ⟨⟩) List.mem_cons_self
    (by rintro f (_ | ⟨_, ⟨⟩⟩); norm_num) fun N l E f k => ?_
  obtain ⟨W, hW⟩ := B.det dB uB k
  obtain ⟨Ls, run, e⟩ := f.run
  -- in each course of events, `W` after it is `A` before it
  have flow : ∀ L ∈ Ls, W.pauli.op * (L * proj S) = L * (A.pauli.op * proj S) := by
    intro L i
    obtain ⟨t, x, r⟩ := run L i [] rfl (by simp [holds, value_zero])
    refine LinearMap.ext fun φ => ?_
    obtain ⟨b, a, q⟩ := h (proj S φ) (fun s j => by rw [← Module.End.mul_apply, proj_fix gS cS s j]) t L r
    rw [hW t x] at a; cases a; exact q
  have sum : ∀ (K : Oper n) (Ms : List (Oper n)), ∃ r : ℝ, 0 ≤ r ∧ (Ms.map fun L => dot (L * K) (L * K)).sum = r ∧ (r = 0 → ∀ L ∈ Ms, L * K = 0) := by
    intro K Ms; induction Ms with
    | nil => exact ⟨0, le_rfl, by simp, by simp⟩
    | cons L Ms ih =>
      obtain ⟨r, a, b, c⟩ := ih; obtain ⟨q, a', b', c'⟩ := dot_self (L * K)
      refine ⟨q + r, add_nonneg a' a, by simp [b, b'], fun z => ?_⟩
      rw [List.forall_mem_cons]; exact ⟨c' (by linarith), c (by linarith)⟩
  -- the numbers that decide: is this course of events possible?
  let Φ := fun a : Oper n => dot (a * proj S) ∘ₗ mid 1 (proj S)
  have hΦ : ∀ a M, Φ a M = dot (a * proj S) (M * proj S) := fun a M => by simp only [Φ, LinearMap.comp_apply, mid_eq, one_mul]
  obtain ⟨r, r0, hr, zero⟩ := sum (A.pauli.op * proj S) Ls
  have value : Φ A.pauli.op (E W.pauli.op) = r := by
    rw [hΦ, e, ← hr]; congr 1; exact List.map_congr_left fun L i => by rw [flow L i]
  rcases r0.lt_or_eq with pos | z
  · obtain ⟨W', q, pos'⟩ := f.back (at_within fun s _ x => hW s x) (Φ A.pauli.op) (show 0 < _ by rw [value]; exact pos)
    refine .of_reach dB q fun _ x => ?_; cases x
    exact same_up_to gS cS gA cA (by simpa [Pos, hΦ] using pos')
  · -- it is not
    have dead : ∀ L ∈ Ls, L * proj S = 0 := fun L i => by
      have := zero z.symm L i
      have g := op_good ((Word.pauli_good A).trans gA)
      rw [proj_comm cA, ← mul_assoc] at this
      rw [← mul_one (L * proj S), ← g, ← mul_assoc, this, zero_mul]
    have ne : proj S ≠ 0 := fun x => by
      obtain ⟨ψ, a, b⟩ := state; exact a (by rw [← proj_state b, x]; rfl)
    have one : Pos (Φ 1) 1 := by
      obtain ⟨q, a, b, c⟩ := dot_self (proj S)
      rw [Pos, hΦ, one_mul, b, Complex.ofReal_re]; exact lt_of_le_of_ne a fun x => ne (c x.symm)
    have no : ¬Pos (Φ 1) (E 1) := by
      have : Φ 1 (E 1) = 0 := by
        rw [hΦ, e]; refine List.sum_eq_zero fun y i => ?_
        obtain ⟨L, j, rfl⟩ := List.mem_map.1 i; rw [one_mul, one_mul, dead L j, map_zero]
      rw [Pos, this]; simp
    obtain ⟨m, v, i, q⟩ := f.never _ one no
    have a : S.all (fun s => s.comm A) = true := List.all_eq_true.2 cA
    refine .never l m (!v) ?_ (by simpa using i) a dB
    have at' : At N l (want (some (Word.one.sg v : Word n))) ((Assertion.is .one m).within l) := at_within fun s _ x => by
      have now : LogicalQ.value m s = v := x _ i
      simp only [Assertion.at, now, want, Word.pauli_sg]
    rcases q _ at' with q | ⟨W', q, pos'⟩
    · exact .of_reach rfl q fun _ x => by cases x
    · refine .of_reach rfl q fun _ x => ?_; cases x
      refine same_up_to gS cS (good_one _) (fun s _ => comm_one s _) ?_
      simp only [Pos, LinearMap.smul_apply, hΦ, one_mul] at pos'
      rw [Word.pauli_sg, Pauli.op_sg, Word.pauli_one, op_one, smul_mul_assoc, one_mul, dot_smul_left]
      cases v <;> simpa using pos'

/-- The same for a program: if it meets its specification, then every flow that `Program.meets` asks for has a proof. -/
theorem Program.complete {p : Program n} {spec : List (Term × Term)} {V : Set ℕ} (plain : Plain ∅ 0 p.circuit V)
    (none : signed p.inputs = []) (zero : p.known = 0) (gS : ∀ s ∈ unsigned p.inputs, s.good = true) (cS : ∀ s ∈ unsigned p.inputs, ∀ t ∈ unsigned p.inputs, s.comm t = true)
    (state : ∃ ψ : State n, ψ ≠ 0 ∧ ∀ s ∈ unsigned p.inputs, s.pauli.op ψ = ψ)
    (before : ∀ f ∈ spec, (p.before f).good = true ∧ ∀ s ∈ unsigned p.inputs, s.comm (p.before f) = true)
    (after : ∀ f ∈ (signed p.outputs).map (Term.one, ·) ++ spec, (p.after f).definite = true ∧ (p.after f).uses V) (h : p.Meets spec) :
    (∀ s ∈ unsigned p.outputs, Derived (unsigned p.inputs) p.circuit [] .one (.is s 0)) ∧
    (∀ s ∈ signed p.outputs, Derived (unsigned p.inputs) p.circuit [] .one (p.after (.one, s))) ∧
    ∀ f ∈ spec, Derived (unsigned p.inputs) p.circuit [] (p.before f) (p.after f) := by
  have h : ∀ ψ : State n, (∀ s ∈ unsigned p.inputs, s.pauli.op ψ = ψ) → _ :=
    fun ψ a => h [] zero.symm ψ ((checks_iff _ _ _).2 ⟨a, by simp [none]⟩)
  have there : ∀ f t K, Run p.circuit.prog [] t K → (p.after f).at t = .is ((f.2.word p.outputs).pauli.sg ((f.2.cond p.outputs).at t)) :=
    fun f t K r => by
      rw [Program.after_at _ (by rw [Program.size, zero]; simpa using Circuit.size_right _ r), Program.sign, if_pos zero]
  refine ⟨fun s i => ?_, fun s i => ?_, fun f i => ?_⟩
  · refine LogicalQ.complete plain gS cS state (good_one false) (fun s _ => comm_one s false) rfl (by intro i a; simp at a) (.zero fun ψ a t K r => ?_)
    refine ⟨s.pauli, by simp [Assertion.at, value_zero, Pauli.sg], ?_⟩
    rw [Word.pauli_one, op_one]; exact ((checks_iff _ _ _).1 (h ψ a t K r).1).1 s i
  · have now := after (.one, s) (List.mem_append_left _ (List.mem_map.2 ⟨s, i, rfl⟩))
    refine LogicalQ.complete plain gS cS state (good_one false) (fun s _ => comm_one s false) now.1 now.2 (.zero fun ψ a t K r => ?_)
    refine ⟨_, there _ t K r, ?_⟩
    rw [Word.pauli_one, op_one, ← Term.word_right]; exact ((checks_iff _ _ _).1 (h ψ a t K r).1).2 s i
  · have now := after f (List.mem_append_right _ i)
    refine LogicalQ.complete plain gS cS state (before f i).1 (before f i).2 now.1 now.2 (.zero fun ψ a t K r => ?_)
    have := (h ψ a t K r).2 f i
    rw [Term.word_right, Term.word_right, ← Word.pauli_sg _ (f.1.word _)] at this
    exact ⟨_, there _ t K r, this⟩

/-! ## To see whether the theorem is about a circuit

`Plain` can be computed.  A set of results is a number here, as everywhere in this library. -/

deriving instance DecidableEq for Cond, Circuit

/-- The results whose bit is set in `V` -/
def named (V : ℕ) : Set ℕ := {i | V.testBit i = true}
def Cond.names (V N : ℕ) : Cond → Bool
  | sum m => m &&& V = m && m < 2 ^ N
  | back k => N ≤ k || V.testBit (N - 1 - k)
  | not e => e.names V N
  | and e f | or e f | xor e f => e.names V N && f.names V N
theorem names_sum {m V : ℕ} (h : m &&& V = m) {i : ℕ} (a : m.testBit i = true) : i ∈ named V := by
  have := congrArg (Nat.testBit · i) h; simpa [a] using this
theorem Cond.names_right {V N : ℕ} {e : Cond} (h : e.names V N = true) : e.uses (named V) N := by
  induction e with
  | sum m =>
    simp only [names, Bool.and_eq_true, decide_eq_true_eq] at h
    refine fun i a => ⟨?_, names_sum h.1 a⟩
    by_contra c
    rw [Nat.testBit_lt_two_pow (h.2.trans_le (Nat.pow_le_pow_right two_pos (Nat.not_lt.1 c)))] at a; cases a
  | back k =>
    intro c; simp only [names, Bool.or_eq_true, decide_eq_true_eq] at h
    exact h.resolve_left (Nat.not_le.2 c)
  | not e ih => exact ih h
  | and e f he hf | or e f he hf | xor e f he hf => simp only [names, Bool.and_eq_true] at h; exact ⟨he h.1, hf h.2⟩

namespace Circuit
def quiet (V N : ℕ) : Circuit n → Bool
  | skip | abort => true
  | rot p => p.good
  | meas _ => false
  | seq c d => c.quiet V N && d.quiet V N
  | ite e c d => e.names V N && c.quiet V N && d.quiet V N
theorem quiet_right {V N : ℕ} {c : Circuit n} (h : c.quiet V N = true) : Quiet (named V) N c := by
  induction c with
  | skip => exact .skip
  | abort => exact .abort
  | rot => exact .rot h
  | meas => cases h
  | seq c d hc hd => simp only [quiet, Bool.and_eq_true] at h; exact .seq (hc h.1) (hd h.2)
  | ite e c d hc hd => simp only [quiet, Bool.and_eq_true] at h; exact .ite (Cond.names_right h.1.1) (hc h.1.2) (hd h.2)

/-- The qubit `q`, if this is `prepare q` -/
def prepares (c : Circuit n) : Option (Fin n) := (List.finRange n).find? fun q => c = prepare q q.2
/-- The names after two branches with `a` and `b` results -/
def merged (V₁ V₂ N a b : ℕ) : ℕ :=
  (V₁ ||| (2 ^ (max a b - a) - 1) <<< (N + a)) &&& (V₂ ||| (2 ^ (max a b - b) - 1) <<< (N + b)) &&& (2 ^ (N + max a b) - 1)
/-- Is the circuit `Plain`?  Then this is the set of the results that have a name at the end. -/
def plain : Circuit n → ℕ → ℕ → Option ℕ
  | skip, V, _ => some V
  | seq c d, V, N =>
    if c.quiet V N then d.plain V N else if c.prepares.isSome then d.plain V (N + 1) else match c with
      | meas p => if p.good then d.plain (V ||| 2 ^ N) (N + 1) else none
      | ite e a b => if e.names V N then match a.plain V N, b.plain V N with
          | some V₁, some V₂ => d.plain (merged V₁ V₂ N a.size b.size) (N + max a.size b.size)
          | _, _ => none
        else none
      | _ => none
  | _, _, _ => none

theorem plain_right : ∀ (c : Circuit n) {V N V' : ℕ}, c.plain V N = some V' → Plain (named V) N c (named V')
  | skip, V, N, V', h => by rw [plain] at h; cases h; exact .done
  | seq c d, V, N, V', h => by
    unfold plain at h; split at h
    · exact .quiet (quiet_right ‹_›) (plain_right d h)
    split at h
    · rename_i s
      obtain ⟨q, e⟩ := Option.isSome_iff_exists.1 s
      have := of_decide_eq_true (List.find?_some (p := fun q : Fin n => decide (c = prepare q q.2)) e); subst this
      exact .prepare q q.2 (plain_right d h)
    split at h
    · split at h
      · rename_i g; refine .meas g ?_
        have : insert N (named V) = named (V ||| 2 ^ N) := by
          ext i; simp only [named, Set.mem_insert_iff, Set.mem_setOf_eq, Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true, decide_eq_true_eq]
          rw [or_comm, @eq_comm _ i]
        rw [this]; exact plain_right d h
      · cases h
    · rename_i e a b _ _
      split at h
      · split at h
        · rename_i u _ _ V₁ V₂ ha hb
          refine .ite (Cond.names_right u) (plain_right a ha) (plain_right b hb) (fun i j => ?_) (plain_right d h)
          simp only [named, merged, Set.mem_setOf_eq, Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one, Bool.and_eq_true,
            Bool.or_eq_true, decide_eq_true_eq] at j
          exact ⟨j.2, j.1.1.imp id And.left, j.1.2.imp id And.left⟩
        · cases h
      · cases h
    · cases h
  | abort, _, _, _, h | rot _, _, _, _, h | meas _, _, _, _, h | ite _ _ _, _, _, _, h => by cases h
end Circuit

def Assertion.names (V : ℕ) : Assertion n → Bool
  | is _ m => m &&& V = m
  | cases m a b => m &&& V = m && a.names V && b.names V
  | _ => true
theorem Assertion.names_right {V : ℕ} {w : Assertion n} (h : w.names V = true) : w.uses (named V) := by
  induction w with
  | any | fail => trivial
  | is p m => exact fun i a => names_sum (of_decide_eq_true h) a
  | cases m a b ha hb => simp only [names, Bool.and_eq_true, decide_eq_true_eq] at h; exact ⟨fun i a => names_sum h.1.1 a, ha h.1.2, hb h.2⟩

/-- Is `Program.complete` about this program and this specification? -/
def Program.simple (p : Program n) (spec : List (Term × Term)) : Bool := match p.circuit.plain 0 0 with
  | some V => ((signed p.outputs).map (Term.one, ·) ++ spec).all fun f => (p.before f).good && (p.after f).definite && (p.after f).names V
  | none => false

/-- If nothing is known about the checks of what goes in, nothing else is needed: what is true about a simple program can be proved. -/
theorem Program.simple_complete {p : Program n} {spec : List (Term × Term)} (s : p.simple spec = true) (none : unsigned p.inputs = [])
    (none' : signed p.inputs = []) (zero : p.known = 0) (h : p.Meets spec) : (∀ s ∈ unsigned p.outputs, Derived [] p.circuit [] .one (.is s 0)) ∧
    (∀ s ∈ signed p.outputs, Derived [] p.circuit [] .one (p.after (.one, s))) ∧ ∀ f ∈ spec, Derived [] p.circuit [] (p.before f) (p.after f) := by
  unfold simple at s; split at s
  · rename_i V e
    have plain := Circuit.plain_right _ e
    rw [show named 0 = ∅ by ext i; simp [named]] at plain
    simp only [List.all_eq_true, Bool.and_eq_true] at s
    have := Program.complete plain none' zero (by simp [none]) (by simp [none]) ⟨fun _ => 1, fun x => by simpa using congrFun x 0, by simp [none]⟩
      (fun f i => ⟨(s f (List.mem_append_right _ i)).1.1, by simp [none]⟩) (fun f i => ⟨(s f i).1.2, Assertion.names_right (s f i).2⟩) h
    rwa [none] at this
  · cases s
end LogicalQ
