import LogicalQ.Circuit
import Mathlib.Algebra.BigOperators.Fin
/-!
# The checker for derivations

What people read in Python is a list of lines: `{ assertion } command`.  Lean checks exactly these lines, and each check holds for all
results of the measurements at once: signs are sums of results, and nothing goes through the `2^m` records.

Nobody has to read this file.  It ends with `Derivation.meets`, which speaks only of things from `Circuit.lean`; and that theorem is
proved from the rules of the kernel.
-/
namespace LogicalQ
variable {n : ℕ}

/-! ## Words -/

/-- Is the number of ones among the first `2^j` bits odd?  The upper half is added to the lower half, `j` times. -/
def parity : ℕ → ℕ → Bool
  | 0, v => v.testBit 0
  | j + 1, v => parity j (v ^^^ (v >>> 2 ^ j))

/-- The same, bit by bit: slower, but easier to talk about. -/
def odd : ℕ → ℕ → Bool
  | 0, _ => false
  | k + 1, v => v.testBit k ^^ odd k v

theorem odd_xor (k a b : ℕ) : odd k (a ^^^ b) = (odd k a ^^ odd k b) := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [odd, ih, Nat.testBit_xor, Bool.xor_assoc, Bool.xor_left_comm]
theorem odd_add (k m v : ℕ) : odd (k + m) v = (odd k v ^^ odd m (v >>> k)) := by
  induction m with
  | zero => simp [odd]
  | succ m ih => rw [← add_assoc]; simp only [odd, ih, Nat.testBit_shiftRight, Bool.xor_left_comm]
theorem parity_eq (j : ℕ) : ∀ v, parity j v = odd (2 ^ j) v := by
  induction j with
  | zero => intro v; simp [parity, odd]
  | succ j ih => intro v; rw [parity, ih, odd_xor, pow_succ, mul_two, odd_add]
theorem odd_more {n v : ℕ} (h : v < 2 ^ n) (m : ℕ) : odd (n + m) v = odd n v := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [← add_assoc, odd, ih, Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right two_pos (Nat.le_add_right n m))), Bool.false_xor]

/-- Do two sets of qubits have an odd number of qubits in common? -/
def meet (u v : BitVec n) : Bool := parity (n.log2 + 1) (u &&& v).toNat
theorem meet_eq (u v : BitVec n) : meet u v = odd n (u &&& v).toNat := by
  obtain ⟨m, h⟩ := Nat.exists_eq_add_of_lt (Nat.lt_log2_self (n := n))
  rw [meet, parity_eq, h, add_assoc, odd_more (BitVec.isLt _)]

namespace Word
def one : Word n := ⟨0, 0, 0⟩
def mul (p q : Word n) : Word n := ⟨p.a + q.a + if meet p.z q.x then 2 else 0, p.x ^^^ q.x, p.z ^^^ q.z⟩
def turn (p : Word n) : Word n := { p with a := p.a + 1 }
def neg (p : Word n) : Word n := { p with a := p.a + 2 }
def sg (b : Bool) (p : Word n) : Word n := if b then p.neg else p
def comm (p q : Word n) : Bool := meet p.z q.x == meet q.z p.x
def good (p : Word n) : Bool := p.mul p = one

theorem dot (u v : BitVec n) : bits u ⬝ᵥ bits v = if meet u v then 1 else 0 := by
  have h : ∀ (a b k : ℕ), (∑ i : Fin k, (if a.testBit i then 1 else 0) * (if b.testBit i then 1 else 0) : ZMod 2) =
      if odd k (a &&& b) then 1 else 0 := by
    intro a b k
    induction k with
    | zero => simp [odd]
    | succ k ih =>
      have two : ∀ x y z : Bool, (if z then 1 else 0 : ZMod 2) + (if x then 1 else 0) * (if y then 1 else 0) =
          if (x && y) ^^ z then 1 else 0 := by decide
      rw [Fin.sum_univ_castSucc, odd, Nat.testBit_and, ← two, ← ih]; rfl
  rw [meet_eq]; simpa [dotProduct, bits] using h u.toNat v.toNat n

theorem bits_xor (u v : BitVec n) : bits (u ^^^ v) = bits u + bits v := by
  funext q; simp only [bits, BitVec.toNat_xor, Nat.testBit_xor, Pi.add_apply]
  cases u.toNat.testBit q <;> cases v.toNat.testBit q <;> decide

theorem bits_inj {u v : BitVec n} (h : bits u = bits v) : u = v := by
  refine BitVec.eq_of_getLsbD_eq fun i hi => ?_
  have := congrFun h ⟨i, hi⟩; simp only [bits] at this
  rw [← BitVec.testBit_toNat, ← BitVec.testBit_toNat]
  revert this; cases u.toNat.testBit i <;> cases v.toNat.testBit i <;> simp

theorem inj {p q : Word n} (h : p.pauli = q.pauli) : p = q := by
  obtain ⟨a, x, z⟩ := p; obtain ⟨b, y, w⟩ := q
  simp only [pauli, Pauli.mk.injEq] at h
  rw [h.1, bits_inj h.2.1, bits_inj h.2.2]

theorem pauli_one : (one : Word n).pauli = .one := by
  simp only [pauli, one, Pauli.one, Pauli.mk.injEq, true_and]; constructor <;> funext q <;> simp [bits]
theorem pauli_mul (p q : Word n) : (p.mul q).pauli = p.pauli.mul q.pauli := by
  simp only [pauli, mul, Pauli.mul, dot, bits_xor, Pauli.mk.injEq, and_true]
  congr 1; split <;> rfl
theorem pauli_turn (p : Word n) : p.turn.pauli = p.pauli.turn := rfl
theorem pauli_neg (p : Word n) : p.neg.pauli = p.pauli.neg := rfl
theorem pauli_sg (b : Bool) (p : Word n) : (p.sg b).pauli = p.pauli.sg b := by cases b <;> rfl
theorem pauli_comm (p q : Word n) : p.pauli.comm q.pauli = p.comm q := by
  simp only [comm, Pauli.comm, pauli, dot]
  cases meet p.z q.x <;> cases meet q.z p.x <;> decide
theorem pauli_good (p : Word n) : p.pauli.good = p.good := by
  simp only [good, Pauli.good, ← pauli_mul, ← pauli_one]
  exact decide_eq_decide.2 ⟨inj, congrArg pauli⟩
end Word

/-! ## Signs -/
namespace Pauli
theorem neg_neg (p : Pauli n) : p.neg.neg = p := by
  simp only [neg, add_assoc]; rw [show (2 : ZMod 4) + 2 = 0 from rfl, add_zero]
theorem sg_sg (b c : Bool) (p : Pauli n) : (p.sg b).sg c = p.sg (b ^^ c) := by cases b <;> cases c <;> simp [sg, neg_neg]
theorem mul_sg (b : Bool) (p q : Pauli n) : p.mul (q.sg b) = (p.mul q).sg b := by
  cases b <;> simp only [sg, mul, neg, if_true, Bool.false_eq_true, if_false]
  congr 1; ring
theorem turn_sg (b : Bool) (p : Pauli n) : (p.sg b).turn = p.turn.sg b := by
  cases b <;> simp only [sg, turn, neg, if_true, Bool.false_eq_true, if_false]
  congr 1; ring
theorem comm_sg (b : Bool) (p q : Pauli n) : p.comm (q.sg b) = p.comm q := by cases b <;> rfl
theorem op_sg (b : Bool) (p : Pauli n) : (p.sg b).op = (if b then -1 else 1 : ℂ) • p.op := by
  cases b <;> simp only [sg, op_neg, if_true, Bool.false_eq_true, if_false] <;> module
end Pauli

theorem value_xor (a b : ℕ) (s : Record) : value (a ^^^ b) s = (value a s ^^ value b s) := by
  induction s with
  | nil => rfl
  | cons r s ih =>
    simp only [value, ih, Nat.testBit_xor]
    cases a.testBit s.length <;> cases b.testBit s.length <;> cases r <;> cases value a s <;> cases value b s <;> rfl
theorem value_zero (s : Record) : value 0 s = false := by induction s <;> simp_all [value]
theorem value_low {N : ℕ} (m : ℕ) {s : Record} (h : s.length ≤ N) : value (m % 2 ^ N) s = value m s := by
  induction s with
  | nil => rfl
  | cons r s ih =>
    simp only [List.length_cons] at h
    simp only [value, ih (by omega), Nat.testBit_mod_two_pow, show s.length < N by omega, decide_true, Bool.true_and]

theorem value_back (s : Record) : ∀ k, k < s.length → value (2 ^ (s.length - 1 - k)) s = s.getD k false := by
  induction s with
  | nil => intro k h; simp at h
  | cons r s ih =>
    intro k h
    cases k with
    | zero =>
      have := value_low (N := s.length) (2 ^ s.length) le_rfl
      rw [Nat.mod_self, value_zero] at this
      simp [value, ← this]
    | succ k =>
      simp only [List.length_cons] at h
      have e : s.length + 1 - 1 - (k + 1) = s.length - 1 - k := by omega
      simp only [value, List.length_cons, e, List.getD_cons_succ, ih k (by omega),
        Nat.testBit_two_pow_of_ne (show s.length - 1 - k ≠ s.length by omega), Bool.false_and, Bool.false_xor]

/-- The same condition for later, when there are more results.  It is about the first `N` of them. -/
def Cond.early (N : ℕ) : Cond → Cond
  | sum m => sum (m % 2 ^ N)
  | back k => sum (if k < N then 2 ^ (N - 1 - k) else 0)
  | not e => not (e.early N)
  | and e f => and (e.early N) (f.early N)
  | or e f => or (e.early N) (f.early N)
  | xor e f => xor (e.early N) (f.early N)

theorem value_early {m : ℕ} {s : Record} (h : m < 2 ^ s.length) (u : Record) : value m (u ++ s) = value m s := by
  induction u with
  | nil => rfl
  | cons r u ih =>
    have : m.testBit (u ++ s).length = false := Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right two_pos (by simp)))
    simp only [List.cons_append, value, ih, this, Bool.false_and, Bool.false_xor]
theorem Cond.early_right (u : Record) {s : Record} (e : Cond) : (e.early s.length).at (u ++ s) = e.at s := by
  induction e with
  | sum m => simp only [early, Cond.at]; rw [value_early (Nat.mod_lt _ (by positivity)), value_low m le_rfl]
  | back k =>
    simp only [early, Cond.at]; split_ifs with h
    · rw [value_early (Nat.pow_lt_pow_right (by omega) (by omega)), value_back s k h]
    · rw [value_zero, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; rfl
  | _ => simp_all [early, Cond.at]

/-- A run only adds results. -/
theorem run_more {p : Prog n} {s t : Record} {K} (r : Run p s t K) : ∃ u, t = u ++ s := by
  induction r with
  | skip | rot => exact ⟨[], rfl⟩
  | meas v => exact ⟨[v], rfl⟩
  | seq _ _ h k => obtain ⟨u, rfl⟩ := h; obtain ⟨v, rfl⟩ := k; exact ⟨v ++ u, by simp⟩
  | yes _ _ h | no _ _ h => exact h

/-! ## Assertions -/
namespace Assertion

/-- Each sum `m` becomes a constant and another sum. -/
def subst (f : ℕ → Bool × ℕ) : Assertion n → Assertion n
  | is p m => is (p.sg (f m).1) (f m).2
  | cases m a b => match f m with
    | (true, 0) => a.subst f
    | (false, 0) => b.subst f
    | (true, k) => cases k (b.subst f) (a.subst f)
    | (false, k) => cases k (a.subst f) (b.subst f)
  | w => w

theorem at_subst {f : ℕ → Bool × ℕ} {s t : Record} (h : ∀ m, value m t = ((f m).1 ^^ value (f m).2 s)) (w : Assertion n) :
    (w.subst f).at s = w.at t := by
  induction w with
  | any => rfl
  | fail => rfl
  | is p m => simp only [subst, Assertion.at, Word.pauli_sg, Pauli.sg_sg, h]
  | cases m a b ha hb =>
    simp only [subst, Assertion.at]; have := h m
    split <;> rename_i e <;> rw [e] at this <;> simp only [value_zero] at this
    · simp [this, ha]
    · simp [this, hb]
    all_goals
      simp only [Assertion.at, ha, hb, this]
      cases value _ s <;> simp

/-- The result number `N`, the last one, is `v`. -/
def last (N : ℕ) (v : Bool) : Assertion n → Assertion n := subst fun k => (k.testBit N && v, k % 2 ^ N)
/-- The sum `m` is `v`: it can be used to get rid of one result. -/
def known (m : ℕ) (v : Bool) : Assertion n → Assertion n := subst fun k => if k.testBit m.log2 then (v, k ^^^ m) else (false, k)

theorem at_last {N : ℕ} {v : Bool} {s : Record} (h : s.length = N) (w : Assertion n) : (w.last N v).at s = w.at (v :: s) :=
  at_subst (fun m => by simp only [value, h, value_low m h.le]) w
theorem at_known {m : ℕ} {v : Bool} {s : Record} (h : value m s = v) (w : Assertion n) : (w.known m v).at s = w.at s :=
  at_subst (fun k => by
    split
    · rw [value_xor, h]; cases value k s <;> cases v <;> rfl
    · simp) w

/-- `a` if the sum `m` is 1, else `b`; as one operator where that is possible. -/
def split (m : ℕ) (a b : Assertion n) : Assertion n :=
  if m = 0 then b else
  match a.known m true, b.known m false with
  | is p k, is q l => if k = l ∧ p = q then is p k else if k = l ∧ p = q.neg then is q (l ^^^ m) else cases m (is p k) (is q l)
  | a, b => if a = b then a else cases m a b

theorem at_split (m : ℕ) (a b : Assertion n) (s : Record) : (split m a b).at s = if value m s then a.at s else b.at s := by
  have e : (if value m s then a.at s else b.at s) = if value m s then (a.known m true).at s else (b.known m false).at s := by
    cases h : value m s
    · simp [at_known h]
    · simp [at_known h]
  rw [e]; unfold split; split_ifs with z h
  · subst z; rw [value_zero] at h; cases h
  · subst z; rw [at_known (value_zero s)]
  all_goals
    generalize a.known m true = a'; generalize b.known m false = b'
    split
    · rename_i p k q l
      split_ifs with c d
      · simp_all [Assertion.at]
      · obtain ⟨rfl, rfl⟩ := d
        simp_all [Assertion.at, value_xor, Word.pauli_neg]
        try (cases value k s <;> simp [Pauli.sg, Pauli.neg_neg])
      · simp_all [Assertion.at]
    · split_ifs with c
      · simp_all
      · simp_all [Assertion.at]

/-- The same for any condition, where `N` results are there. -/
def branch (N : ℕ) : Cond → Assertion n → Assertion n → Assertion n
  | .sum m, a, b => split m a b
  | .back k, a, b => if k < N then split (2 ^ (N - 1 - k)) a b else b
  | .not e, a, b => branch N e b a
  | .and e f, a, b => branch N e (branch N f a b) b
  | .or e f, a, b => branch N e a (branch N f a b)
  | .xor e f, a, b => branch N e (branch N f b a) (branch N f a b)

theorem at_branch (e : Cond) {N : ℕ} {s : Record} (l : s.length = N) : ∀ a b : Assertion n,
    (branch N e a b).at s = if e.at s then a.at s else b.at s := by
  induction e with
  | sum m => exact fun a b => at_split m a b s
  | back k =>
    intro a b; simp only [branch, Cond.at]
    by_cases h : k < N
    · rw [if_pos h, at_split, ← l, value_back s k (by omega)]; congr
    · rw [if_neg h]; simp [List.getElem?_eq_none (show s.length ≤ k by omega)]
  | not e h => intro a b; simp only [branch, h, Cond.at]; by_cases x : e.at s <;> simp [x]
  | and e f h k => intro a b; simp only [branch, h, k, Cond.at]; by_cases x : e.at s <;> by_cases y : f.at s <;> simp [x, y]
  | or e f h k => intro a b; simp only [branch, h, k, Cond.at]; by_cases x : e.at s <;> by_cases y : f.at s <;> simp [x, y]
  | xor e f h k => intro a b; simp only [branch, h, k, Cond.at]; by_cases x : e.at s <;> by_cases y : f.at s <;> simp [x, y]

/-- `w`, but only where the condition holds.  It is about the first `N` results. -/
def only (N : ℕ) (e : Cond) (w : Assertion n) : Assertion n := branch 0 (e.early N) w any
theorem at_only (e : Cond) {N : ℕ} {s : Record} (l : s.length = N) (h : e.at s = true) (u : Record) (w : Assertion n) :
    (only N e w).at (u ++ s) = w.at (u ++ s) := by
  have sums : ∀ (e : Cond) (t : Record) (a b : Assertion n), (branch 0 (e.early N) a b).at t = if (e.early N).at t then a.at t else b.at t := by
    intro e t
    induction e with
    | sum m | back k => exact fun a b => at_split _ a b t
    | not e h => intro a b; simp only [Cond.early, branch, h, Cond.at]; by_cases x : (e.early N).at t <;> simp [x]
    | and e f h k | or e f h k | xor e f h k =>
      intro a b; simp only [Cond.early, branch, h, k, Cond.at]; by_cases x : (e.early N).at t <;> by_cases y : (f.early N).at t <;> simp [x, y]
  subst l; rw [only, sums, Cond.early_right, h, if_pos rfl]

/-- `f` on every operator. -/
def map (f : Word n → Option (Word n)) : Assertion n → Assertion n
  | is p m => match f p with | some q => is q m | none => fail
  | cases m a b => cases m (a.map f) (b.map f)
  | w => w

/-- Before `rot p`. -/
def rotated (p b : Word n) : Option (Word n) := if p.good then some (if p.comm b then b else (p.mul b).turn) else none

theorem at_rotated (p : Word n) (w : Assertion n) (s : Record) : (w.map (rotated p)).at s = back (.rot p.pauli) w.at s := by
  induction w with
  | any => rfl
  | fail => rfl
  | is b m =>
    simp only [map, rotated, back, Assertion.at, Word.pauli_good, Pauli.comm_sg, Word.pauli_comm, Pauli.mul_sg, Pauli.turn_sg]
    cases p.good <;> simp only [if_true, Bool.false_eq_true, if_false, Assertion.at]
    cases p.comm b <;> simp only [if_true, Bool.false_eq_true, if_false, Word.pauli_turn, Word.pauli_mul]
  | cases m a b ha hb => simp only [map, Assertion.at, back] at *; split <;> assumption

/-! ### Two assertions at the same place -/

/-- `l` says what is known about some sums, the newest first.  With it, the sum `m` becomes a constant and a sum that `l` says nothing
about. -/
def reduce : List (ℕ × Bool) → ℕ → Bool × ℕ
  | [], m => (false, m)
  | (k, v) :: l, m => match reduce l m with
    | (f, j) => if j.testBit k.log2 then (f ^^ v, j ^^^ k) else (f, j)

theorem reduce_right {s : Record} {l : List (ℕ × Bool)} (h : ∀ e ∈ l, value e.1 s = e.2) (m : ℕ) :
    value m s = ((reduce l m).1 ^^ value (reduce l m).2 s) := by
  induction l with
  | nil => simp [reduce]
  | cons e l ih =>
    have := ih fun e k => h e (List.mem_cons_of_mem _ k)
    have x := h e List.mem_cons_self
    obtain ⟨k, v⟩ := e; simp only [reduce]; dsimp only at x
    split_ifs
    · rw [this, value_xor, x]; cases (reduce l m).1 <;> cases value (reduce l m).2 s <;> cases v <;> rfl
    · exact this

/-- Is `R p q` true, whatever the results are, for the operator `p` of the first one and the operator `q` of the second one, both with
the same sign?  Where the second one is `any` nothing is asked.  On the way to the operators, `l` collects what is known there. -/
def both (R : Word n → Word n → Bool) (a w : Assertion n) : Bool := from_ a [] w
where
  from_ : Assertion n → List (ℕ × Bool) → Assertion n → Bool
    | cases m a b, l, w => match reduce l m with
      | (true, 0) => from_ a l w
      | (false, 0) => from_ b l w
      | (f, k) => from_ a ((k, !f) :: l) w && from_ b ((k, f) :: l) w
    | a, l, w => leaf a w l
  leaf (a : Assertion n) : Assertion n → List (ℕ × Bool) → Bool
    | cases m u v, l => match reduce l m with
      | (true, 0) => leaf a u l
      | (false, 0) => leaf a v l
      | (f, k) => leaf a u ((k, !f) :: l) && leaf a v ((k, f) :: l)
    | any, _ => true
    | is q j, l => match a with
      | is p i => match reduce l i, reduce l j with
        | (f, i), (g, j) => i = j && R (p.sg f) (q.sg g)
      | _ => false
    | fail, _ => false

/-- What `both` says about one record. -/
def Pair (R : Word n → Word n → Bool) (v w : Want n) : Prop :=
  w = .any ∨ ∃ p q b, R p q = true ∧ v = .is (p.pauli.sg b) ∧ w = .is (q.pauli.sg b)

/-- One of two branches, and what is known there. -/
theorem known_right {s : Record} {l : List (ℕ × Bool)} (h : ∀ e ∈ l, value e.1 s = e.2) {m : ℕ} {f : Bool} {k : ℕ}
    (e : reduce l m = (f, k)) {b : Bool} (x : value m s = b) : ∀ e ∈ (k, b ^^ f) :: l, value e.1 s = e.2 := by
  have := reduce_right h m
  rw [e, x] at this
  rintro _ (_ | ⟨_, i⟩)
  · simp only [this]; cases f <;> cases value k s <;> rfl
  · exact h _ i

theorem leaf_right {R : Word n → Word n → Bool} {s : Record} {a : Assertion n} (w : Assertion n) : ∀ {l : List (ℕ × Bool)},
    (∀ e ∈ l, value e.1 s = e.2) → both.leaf R a w l = true → Pair R (a.at s) (w.at s) := by
  induction w with
  | any => exact fun _ _ => .inl rfl
  | fail => intro l _ h; simp [both.leaf] at h
  | is q j =>
    intro l k h; cases a <;> simp only [both.leaf, Bool.false_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
    rename_i p i
    refine .inr ⟨_, _, value (reduce l i).2 s, h.2, ?_, ?_⟩ <;> simp only [Assertion.at, Word.pauli_sg, Pauli.sg_sg]
    · rw [reduce_right k i]
    · rw [reduce_right k j, h.1]
  | cases m u v hu hv =>
    intro l k h; simp only [both.leaf] at h; simp only [Assertion.at]
    split at h
    · rename_i e; have := reduce_right k m; rw [e, value_zero] at this; rw [this]; exact hu k h
    · rename_i e; have := reduce_right k m; rw [e, value_zero] at this; rw [this]; exact hv k h
    · rename_i e; rw [Bool.and_eq_true] at h
      cases x : value m s
      · exact hv (by simpa using known_right k e x) h.2
      · exact hu (by simpa using known_right k e x) h.1

theorem from_right {R : Word n → Word n → Bool} {s : Record} {w : Assertion n} (a : Assertion n) : ∀ {l : List (ℕ × Bool)},
    (∀ e ∈ l, value e.1 s = e.2) → both.from_ R a l w = true → Pair R (a.at s) (w.at s) := by
  induction a with
  | cases m a b ha hb =>
    intro l k h; simp only [both.from_] at h; simp only [Assertion.at]
    split at h
    · rename_i e; have := reduce_right k m; rw [e, value_zero] at this; rw [this]; exact ha k h
    · rename_i e; have := reduce_right k m; rw [e, value_zero] at this; rw [this]; exact hb k h
    · rename_i e; rw [Bool.and_eq_true] at h
      cases x : value m s
      · exact hb (by simpa using known_right k e x) h.2
      · exact ha (by simpa using known_right k e x) h.1
  | _ => intro l k h; exact leaf_right w k (by simpa only [both.from_] using h)

theorem both_right {R : Word n → Word n → Bool} {s : Record} (a : Assertion n) {w} (h : both R a w = true) :
    Pair R (a.at s) (w.at s) := from_right a (by simp) h

/-- `p` is measured with the result `v`: is `b` afterwards the same as `a` before? -/
def seen (p : Word n) (v : Bool) (a b : Word n) : Bool := p.comm a && (b = a || b = (p.mul a).sg v)

/-- The rule for measurements: `a` before; `u` after the result 0, `w` after the result 1. -/
def measured (p : Word n) (a u w : Assertion n) : Bool := p.good && both (seen p false) a u && both (seen p true) a w

/-- What has to hold before `p` is measured, if `u` is wanted after the result 0 and `w` after the result 1. -/
def join (p : Word n) : Assertion n → Assertion n → Assertion n
  | cases m a b, w => split m (join p a (w.known m true)) (join p b (w.known m false))
  | u, w => leaf u w
where
  leaf (u : Assertion n) : Assertion n → Assertion n
    | cases m a b => split m (leaf (u.known m true) a) (leaf (u.known m false) b)
    | any => match u with
      | any => any
      | is b k => one false b k
      | _ => fail
    | is c l => match u with
      | any => one true c l
      | is b k => split (k ^^^ l) (pick b.neg c l) (pick b c l)
      | _ => fail
    | fail => fail
  /-- Only the result `v` counts, because the shot is discarded after the other one.  Then `b` or `p b` can be taken; `p b` is better if it
  is the operator 1. -/
  one (v : Bool) (b : Word n) (l : ℕ) : Assertion n :=
    if seen p v .one b then is .one l else if p.comm b then is b l else fail
  /-- `b` or `p b`, if one of them is right for both results -/
  pick (b c : Word n) (l : ℕ) : Assertion n :=
    if seen p false b b && seen p true b c then is b l
    else if seen p false (p.mul b) b && seen p true (p.mul b) c then is (p.mul b) l
    else fail

theorem pick_right {p b c : Word n} {l : ℕ} {s : Record} (v : Bool) : (join.pick p b c l).at s = .fail ∨
    Pair (seen p v) ((join.pick p b c l).at s) (.is (((if v then c else b).pauli).sg (value l s))) := by
  unfold join.pick; cases v <;> simp only [if_true, Bool.false_eq_true, if_false] <;> split_ifs with h k <;>
    simp only [Bool.and_eq_true] at *
  exacts [.inr (.inr ⟨b, b, _, h.1, rfl, rfl⟩), .inr (.inr ⟨_, b, _, k.1, rfl, rfl⟩), .inl rfl,
    .inr (.inr ⟨b, c, _, h.2, rfl, rfl⟩), .inr (.inr ⟨_, c, _, k.2, rfl, rfl⟩), .inl rfl]

theorem seen_self {p b : Word n} (h : p.comm b = true) (v : Bool) : seen p v b b = true := by simp [seen, h]

theorem one_right (p b : Word n) (l : ℕ) (s : Record) (v : Bool) : (join.one p v b l).at s = .fail ∨
    Pair (seen p v) ((join.one p v b l).at s) (.is ((b.pauli).sg (value l s))) := by
  unfold join.one; split_ifs with h k
  · exact .inr (.inr ⟨_, _, _, h, rfl, rfl⟩)
  · exact .inr (.inr ⟨_, _, _, seen_self k _, rfl, rfl⟩)
  · exact .inl rfl

theorem join_leaf {p : Word n} {s : Record} (v : Bool) (w : Assertion n) : ∀ {u}, (join.leaf p u w).at s = .fail ∨
    Pair (seen p v) ((join.leaf p u w).at s) ((if v then w else u).at s) := by
  induction w with
  | any =>
    intro u; cases u <;> cases v <;> simp only [join.leaf, if_true, Bool.false_eq_true, if_false]
    all_goals first | exact .inr (.inl rfl) | exact .inl rfl | exact one_right _ _ _ _ _
  | fail => exact fun {u} => .inl rfl
  | is c l =>
    intro u; cases u <;> simp only [join.leaf]
    · cases v
      · exact .inr (.inl rfl)
      · exact one_right _ _ _ _ _
    · exact .inl rfl
    · rename_i b k
      rw [at_split, value_xor]
      have h := fun b => pick_right (p := p) (b := b) (c := c) (l := l) (s := s) v
      cases v <;> simp only [if_true, Bool.false_eq_true, if_false, Assertion.at] at h ⊢
      · cases x : value k s <;> cases y : value l s <;> rw [y] at h <;>
          simp only [Bool.xor_false, Bool.xor_true, Bool.not_true, Bool.not_false, Bool.false_eq_true, if_true, if_false]
        · exact h b
        · simpa [Word.pauli_neg, Pauli.sg, Pauli.neg_neg] using h b.neg
        · simpa [Word.pauli_neg, Pauli.sg] using h b.neg
        · exact h b
      · split
        exacts [h b.neg, h b]
    · exact .inl rfl
  | cases m a b ha hb =>
    intro u; simp only [join.leaf, at_split]
    cases e : value m s
    · have := hb (u := u.known m false)
      cases v <;> simp only [if_true, Bool.false_eq_true, if_false, Assertion.at, e, at_known e] at this ⊢ <;> exact this
    · have := ha (u := u.known m true)
      cases v <;> simp only [if_true, Bool.false_eq_true, if_false, Assertion.at, e, at_known e] at this ⊢ <;> exact this

theorem join_right {p : Word n} {s : Record} (v : Bool) (u : Assertion n) : ∀ {w}, (join p u w).at s = .fail ∨
    Pair (seen p v) ((join p u w).at s) ((if v then w else u).at s) := by
  induction u with
  | cases m a b ha hb =>
    intro w; simp only [join, at_split]
    cases e : value m s
    · have := hb (w := w.known m false)
      cases v <;> simp only [if_true, Bool.false_eq_true, if_false, Assertion.at, e, at_known e] at this ⊢ <;> exact this
    · have := ha (w := w.known m true)
      cases v <;> simp only [if_true, Bool.false_eq_true, if_false, Assertion.at, e, at_known e] at this ⊢ <;> exact this
  | _ => intro w; simp only [join]; exact join_leaf v w

/-- No `any` and no `fail`: a specification has to say something about every record. -/
def definite : Assertion n → Bool
  | is _ _ => true
  | cases _ a b => a.definite && b.definite
  | _ => false

theorem definite_right {s : Record} {w : Assertion n} (h : w.definite = true) : ∃ b, w.at s = .is b := by
  induction w with
  | is p m => exact ⟨_, rfl⟩
  | cases m a b ha hb =>
    simp only [definite, Bool.and_eq_true] at h; simp only [Assertion.at]; split
    exacts [ha h.1, hb h.2]
  | _ => simp [definite] at h

end Assertion

/-! ## Backwards through a circuit -/
namespace Circuit
open Assertion

/-- Before `k` results 0 that are no measurements. -/
def unpad (N : ℕ) : ℕ → Assertion n → Assertion n
  | 0, w => w
  | k + 1, w => (unpad (N + 1) k w).last N false

/-- What has to hold before the circuit, which starts with `N` results, so that `w` holds afterwards. -/
def pull : Circuit n → ℕ → Assertion n → Assertion n
  | skip, _, w => w
  | abort, _, _ => .any
  | rot p, _, w => w.map (rotated p)
  | meas p, N, w => if p.good then Assertion.join p (w.last N false) (w.last N true) else .fail
  | seq c d, N, w => c.pull N (d.pull (N + c.size) w)
  | ite e c d, N, w => branch N e (c.pull N (unpad (N + c.size) (d.size - c.size) (only N e w)))
      (d.pull N (unpad (N + d.size) (c.size - d.size) (only N (.not e) w)))

/-! ### All of this is right, because the rules of the kernel are -/

/-- Results that cannot occur (`K = 0`), or what the kernel claims. -/
def Right (v w : Want n) (K : Oper n) : Prop := K = 0 ∨ Claim v w K

theorem claim_any (v : Want n) (K : Oper n) : Claim v .any K := by cases v <;> simp [Claim]
theorem Right.trans {u v w : Want n} {K L : Oper n} (h : Right u v K) (k : Right v w L) : Right u w (L * K) := by
  rcases h with rfl | h
  · exact .inl (mul_zero _)
  rcases k with rfl | k
  · exact .inl (zero_mul _)
  right
  cases u with
  | fail => trivial
  | any => simp only [Claim] at h; subst h; exact k
  | is a =>
    rcases h with rfl | ⟨b, rfl, e⟩
    · exact .inl k
    · rcases k with rfl | ⟨c, rfl, e'⟩
      · exact .inl rfl
      · exact .inr ⟨c, rfl, by rw [← mul_assoc, e', mul_assoc, e, mul_assoc]⟩

theorem seen_right {p : Word n} (g : p.good = true) {v : Bool} {x y : Want n} (h : Pair (seen p v) x y) {s : Record} {K : Oper n}
    (r : Run (.meas p.pauli) s (v :: s) K) : Claim x y K := by
  rcases h with rfl | ⟨q, b, c, e, rfl, rfl⟩
  · exact claim_any _ _
  refine .inr ⟨_, rfl, ?_⟩
  simp only [seen, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at e
  have com := op_comm (p := p.pauli) (q := q.pauli.sg c)
  rw [Pauli.comm_sg, Word.pauli_comm, if_pos e.1] at com
  have := Flow.meas (p := p.pauli) (A := fun _ => (q.pauli.sg c).op) (B := fun t => if t = v :: s then (b.pauli.sg c).op else (q.pauli.sg c).op)
    (op_good (by rw [Word.pauli_good]; exact g)) (fun _ => com) ?_ s (v :: s) _ r
  · simpa using this
  intro s' v'; by_cases x : v' :: s' = v :: s
  · simp only [x, if_true]; rw [List.cons.injEq] at x; obtain ⟨rfl, _⟩ := x
    rcases e.2 with rfl | rfl
    · exact .inl rfl
    · right; rw [Word.pauli_sg, Pauli.sg_sg, Bool.xor_comm, ← Pauli.sg_sg, Word.pauli_mul, ← Pauli.mul_sg, Pauli.op_sg, op_mul]
  · simp [x]

theorem pad_right (k : ℕ) : ∀ {N : ℕ} {s t : Record} {K : Oper n}, s.length = N → Run (pad k) s t K →
    t.length = N + k ∧ (K = 0 ∨ K = 1 ∧ ∀ w : Assertion n, (unpad N k w).at s = w.at t) := by
  induction k with
  | zero => rintro N s _ _ h ⟨⟩; exact ⟨h, .inr ⟨rfl, fun _ => rfl⟩⟩
  | succ k ih =>
    intro N s t K h r
    cases r with | seq r q =>
    cases r with | meas v =>
    obtain ⟨l, e⟩ := ih (N := N + 1) (by simp [h]) q
    refine ⟨by omega, ?_⟩
    rcases e with rfl | ⟨rfl, e⟩
    · exact .inl (zero_mul _)
    rw [op_one, one_mul]
    cases v
    · refine .inr ⟨?_, fun w => ?_⟩
      · simp only [Bool.false_eq_true, if_false, one_smul]; rw [← two_smul ℂ (1 : Oper n), smul_smul]; norm_num
      · rw [unpad, at_last h, e]
    · left; simp only [if_true]; module

theorem size_right (c : Circuit n) : ∀ {s t K}, Run c.prog s t K → t.length = s.length + c.size := by
  induction c with
  | skip => rintro _ _ _ ⟨⟩; rfl
  | abort => rintro _ _ _ ⟨⟩
  | rot p => rintro _ _ _ ⟨⟩; rfl
  | meas p => rintro _ _ _ ⟨⟩; rfl
  | seq c d hc hd =>
    intro s t K r; cases r with | seq r q => rw [hd q, hc r, size, add_assoc]
  | ite e c d hc hd =>
    intro s t K r
    cases r with
    | yes _ r => cases r with | seq r q => rw [(pad_right _ rfl q).1, hc r, size]; omega
    | no _ r => cases r with | seq r q => rw [(pad_right _ rfl q).1, hd r, size]; omega

/-- A branch, and the results 0 that follow. -/
theorem padded {c : Circuit n} {k N : ℕ} {w : Assertion n} {x : Want n} {s t K} (h : s.length = N)
    (hc : ∀ {t K}, Run c.prog s t K → Right x ((unpad (N + c.size) k w).at t) K) (r : Run (.seq c.prog (pad k)) s t K) :
    Right x (w.at t) K := by
  cases r with | seq r q =>
  rcases (pad_right k (by rw [size_right c r, h]) q).2 with rfl | ⟨rfl, e⟩
  · exact .inl (zero_mul _)
  · rw [one_mul, ← e]; exact hc r

/-- The same, if `w` has to hold only where the condition holds, and it does. -/
theorem taken {p : Prog n} {N : ℕ} {e : Cond} {w : Assertion n} {x : Want n} {s t K} (h : s.length = N) (y : e.at s = true) (r : Run p s t K)
    (k : Right x ((only N e w).at t) K) : Right x (w.at t) K := by
  obtain ⟨u, rfl⟩ := run_more r; rwa [at_only e h y] at k

theorem pull_right (c : Circuit n) : ∀ {N w s t K}, s.length = N → Run c.prog s t K → Right ((c.pull N w).at s) (w.at t) K := by
  induction c with
  | skip =>
    rintro N w s _ _ h ⟨⟩; right; simp only [pull]
    cases w.at s <;> simp [Claim]
  | abort => rintro _ _ _ _ _ _ ⟨⟩
  | rot p => intro N w s t K _ r; right; simp only [pull, at_rotated]; exact back_sound (.rot p.pauli) r
  | meas p =>
    intro N w s t K h r; right; simp only [pull]
    split_ifs with g
    · cases r with | meas v =>
      rcases join_right (p := p) (s := s) v (w.last N false) (w := w.last N true) with e | e
      · rw [e]; trivial
      · refine seen_right g ?_ (.meas (s := s) v)
        cases v <;> simpa only [if_true, Bool.false_eq_true, if_false, at_last h] using e
    · trivial
  | seq c d hc hd =>
    intro N w s t K h r
    cases r with | seq r q =>
    exact (hc h r).trans (hd (by rw [size_right c r, h]) q)
  | ite e c d hc hd =>
    intro N w s t K h r; rw [pull, at_branch _ h]
    cases r with
    | yes x r => rw [if_pos x]; exact taken h x r (padded h (hc h) r)
    | no x r => rw [if_neg (by simp [x])]; exact taken h (e := .not e) (by simp [Cond.at, x]) r (padded h (hd h) r)
end Circuit

/-! ## Derivations -/

/-- `{ A } c { next }` for one command, where `N` results are there before. -/
def step (N : ℕ) (A : Assertion n) (c : Circuit n) (next : Assertion n) : Bool :=
  match c with
  | .meas p => Assertion.measured p A (next.last N false) (next.last N true)
  | c => A.both (fun a b => a = b) (c.pull N next)

theorem Circuit.Right.of_both {A B : Assertion n} (h : A.both (fun a b => a = b) B = true) {s : Record} {w : Want n} {K : Oper n}
    (k : Circuit.Right (B.at s) w K) : Circuit.Right (A.at s) w K := by
  rcases Assertion.both_right (s := s) _ h with x | ⟨p, q, b, x, y, z⟩
  · rw [x] at k; exact k.imp id fun a => by simp only [Claim] at a; rw [a]; exact Circuit.claim_any _ _
  · rw [y, of_decide_eq_true x, ← z]; exact k

theorem step_right {N : ℕ} {A next : Assertion n} {c : Circuit n} (h : step N A c next = true) {s t K} (e : s.length = N)
    (r : Run c.prog s t K) : Circuit.Right (A.at s) (next.at t) K := by
  unfold step at h; split at h
  · cases r with | meas v =>
    simp only [Assertion.measured, Bool.and_eq_true] at h
    refine .inr (Circuit.seen_right h.1.1 (v := v) ?_ (.meas (s := s) v)); rw [← Assertion.at_last e]; cases v
    exacts [Assertion.both_right _ h.1.2, Assertion.both_right _ h.2]
  · exact .of_both h (c.pull_right e r)

/-- A circuit with an assertion in front of every command. -/
inductive Derivation (n : ℕ)
  | done
  /-- `{ A } c`, then `next` -/
  | line (A : Assertion n) (c : Circuit n) (next : Derivation n)
  /-- `{ A } if e { yes } else { no }`, then `next`.  Each branch has lines of its own. -/
  | cases (A : Assertion n) (e : Cond) (yes no : Derivation n) (next : Derivation n)
namespace Derivation

/-- Several lines without a decision -/
def lines (l : List (Assertion n × Circuit n)) (next : Derivation n) : Derivation n := l.foldr (fun x d => .line x.1 x.2 d) next

def circuit : Derivation n → Circuit n
  | done => .skip
  | line _ c next => .seq c next.circuit
  | cases _ e yes no next => .seq (.ite e yes.circuit no.circuit) next.circuit

/-- The first assertion; `B` is the last one. -/
def first (B : Assertion n) : Derivation n → Assertion n
  | done => B
  | line A _ _ => A
  | cases A _ _ _ _ => A

/-- Is every line right, if the derivation starts with `N` results and ends with `{ B }`?  A branch has to be right only where it is taken. -/
def ok : Derivation n → ℕ → Assertion n → Bool
  | done, _, _ => true
  | line A c next, N, B => step N A c (next.first B) && next.ok (N + c.size) B
  | cases A e yes no next, N, B =>
    let y := yes.circuit.size
    let z := no.circuit.size
    let after := next.first B
    let u := Circuit.unpad (N + y) (z - y) (.only N e after)
    let v := Circuit.unpad (N + z) (y - z) (.only N (.not e) after)
    A.both (fun a b => a = b) (.branch N e (yes.first u) (no.first v)) && yes.ok N u && no.ok N v && next.ok (N + max y z) B

theorem right (d : Derivation n) : ∀ {N B}, d.ok N B = true → ∀ {s t K}, s.length = N → Run d.circuit.prog s t K →
    Circuit.Right ((d.first B).at s) (B.at t) K := by
  induction d with
  | done => intro N B _ s t K _ r; cases r; right; simp only [first]; cases B.at s <;> simp [Claim]
  | line A c next ih =>
    intro N B h s t K e r
    cases r with | seq r q =>
    simp only [ok, Bool.and_eq_true] at h
    exact (step_right h.1 e r).trans (ih h.2 (by rw [Circuit.size_right _ r, e]) q)
  | cases A c yes no next hy hn ih =>
    intro N B h s t K e r
    cases r with | seq r q =>
    simp only [ok, Bool.and_eq_true] at h
    refine Circuit.Right.trans ?_ (ih h.2 (by rw [Circuit.size_right _ r, e]; rfl) q)
    refine .of_both h.1.1.1 ?_
    rw [Assertion.at_branch _ e]
    cases r with
    | yes x r => rw [if_pos x]; exact Circuit.taken e x r (Circuit.padded e (fun r => hy h.1.1.2 e r) r)
    | no x r => rw [if_neg (by simp [x])]; exact Circuit.taken e (e := .not c) (by simp [Cond.at, x]) r (Circuit.padded e (fun r => hn h.1.2 e r) r)

/-- **If every line is right, the circuit meets the specification.** -/
theorem meets (d : Derivation n) (A : Word n) (B : Assertion n) (start : d.first B = .is A 0) (clear : B.definite = true)
    (h : d.ok 0 B = true) : Meets d.circuit A B := by
  intro t K r
  obtain ⟨b, e⟩ := Assertion.definite_right (s := t) clear
  refine ⟨b, e, ?_⟩
  have k := d.right h rfl r
  rw [start, e] at k
  rcases k with rfl | k | ⟨c, x, k⟩
  · simp
  · cases k
  · cases x; exact k
end Derivation
end LogicalQ
