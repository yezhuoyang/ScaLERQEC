import Mathlib.Data.Complex.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.CharP.Two
import Mathlib.Tactic.Abel
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Module
import Mathlib.Tactic.NormNum
/-!
# The kernel of LogicalQ

Six commands, one rule for each, one equation that says what a specification means, and a checker that is proved.
Everything else in the language is translated into this.
-/
namespace LogicalQ
open Complex

/-! ## Pauli operators -/

/-- `i^a X^x Z^z` on `n` qubits. -/
@[ext] structure Pauli (n : ℕ) where
  a : ZMod 4
  x : Fin n → ZMod 2
  z : Fin n → ZMod 2

instance {n} : DecidableEq (Pauli n) := fun p q =>
  decidable_of_iff (p.a = q.a ∧ (∀ i, p.x i = q.x i) ∧ ∀ i, p.z i = q.z i)
    ⟨fun ⟨a, x, z⟩ => Pauli.ext a (funext x) (funext z), by rintro rfl; simp⟩

/-- States of `n` qubits. -/
abbrev State (n : ℕ) := (Fin n → ZMod 2) → ℂ
/-- Operators on them. -/
abbrev Oper (n : ℕ) := Module.End ℂ (State n)

def sign (b : ZMod 2) : ℂ := if b = 0 then 1 else -1

/-- What a Pauli operator does to a state. -/
def Pauli.op {n} (p : Pauli n) : Oper n where
  toFun ψ r := I ^ p.a.val * sign (p.z ⬝ᵥ (r + p.x)) * ψ (r + p.x)
  map_add' _ _ := by ext; simp [mul_add]
  map_smul' _ _ := by ext; simp; ring

/-! ## Programs -/

/-- Results of measurements, the last one first. -/
abbrev Record := List Bool

inductive Prog (n : ℕ)
  | skip
  /-- Give up: the shot is discarded. -/
  | abort
  /-- The gate `(1 - i p) / √2`.  All Clifford gates are products of these. -/
  | rot (p : Pauli n)
  /-- Measure `p`. -/
  | meas (p : Pauli n)
  | seq (c d : Prog n)
  /-- `c` if the results so far say so, else `d`. -/
  | ite (e : Record → Bool) (c d : Prog n)

/-- `Run c s t K`: the program `c`, started with the results `s`, can end with the results `t`, and then it has done `K` to the
state.  The probability of this course is the square of the length of `K ψ` (Born's rule). -/
inductive Run {n} : Prog n → Record → Record → Oper n → Prop
  | skip {s} : Run .skip s s 1
  | rot {p s} : Run (.rot p) s s (((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 - I • p.op))
  | meas {p s} (v : Bool) : Run (.meas p) s (v :: s) ((2 : ℂ)⁻¹ • (1 + (if v then -1 else 1 : ℂ) • p.op))
  | seq {c d s t u K L} : Run c s t K → Run d t u L → Run (.seq c d) s u (L * K)
  | yes {e c d s t K} : e s = true → Run c s t K → Run (.ite e c d) s t K
  | no {e c d s t K} : e s = false → Run d s t K → Run (.ite e c d) s t K

/-! ## Specifications -/

/-- **What a specification means.**  `A ↦ B`: in every course of events, measuring `B` afterwards is the same as measuring `A`
before.  The operators may depend on the results. -/
def Flow {n} (c : Prog n) (A B : Record → Oper n) : Prop := ∀ s t K, Run c s t K → B t * K = K * A s

/-- In terms of states: if `A` has the value 1 before, then `B` has the value 1 afterwards. -/
theorem Flow.state {n} {c : Prog n} {A B : Record → Oper n} (h : Flow c A B) {s t K} (r : Run c s t K) {ψ : State n}
    (a : A s ψ = ψ) : B t (K ψ) = K ψ := by
  have := congrArg (· ψ) (h s t K r); simpa [a] using this

/-! ## The rules, one for each command -/
section Rules
variable {n : ℕ} {A B C : Record → Oper n} {c d : Prog n} {p : Pauli n}

theorem Flow.skip : Flow (n := n) .skip A A := by rintro _ _ _ ⟨⟩; simp

theorem Flow.abort : Flow (n := n) .abort A B := by rintro _ _ _ ⟨⟩

theorem Flow.rot (sq : p.op * p.op = 1)
    (h : ∀ s, p.op * A s = A s * p.op ∧ B s = A s ∨ p.op * A s = -(A s * p.op) ∧ B s = I • (A s * p.op)) :
    Flow (.rot p) A B := by
  rintro s _ _ ⟨⟩
  rcases h s with ⟨com, b⟩ | ⟨com, b⟩ <;> rw [b]
  · simp only [mul_smul_comm, smul_mul_assoc, mul_sub, sub_mul, mul_one, one_mul, com]
  · simp only [mul_smul_comm, smul_mul_assoc, mul_sub, sub_mul, mul_one, one_mul, com, mul_assoc, sq, smul_smul, I_mul_I]
    congr 1; simp [add_comm, sub_eq_add_neg]

theorem Flow.meas (sq : p.op * p.op = 1) (com : ∀ s, p.op * A s = A s * p.op)
    (h : ∀ s v, B (v :: s) = A s ∨ B (v :: s) = (if v then -1 else 1 : ℂ) • (p.op * A s)) : Flow (.meas p) A B := by
  intro s t K r
  cases r with | meas v =>
  rcases h s v with b | b <;> rw [b]
  · simp only [mul_smul_comm, smul_mul_assoc, mul_add, add_mul, mul_one, one_mul, com]
  · have e : p.op * A s * p.op = A s := by rw [com, mul_assoc, sq, mul_one]
    simp only [mul_smul_comm, smul_mul_assoc, mul_add, add_mul, mul_one, one_mul, e]
    cases v <;> simp only [if_true, if_false, Bool.false_eq_true] <;> module

theorem Flow.seq (h : Flow c A B) (k : Flow d B C) : Flow (.seq c d) A C := by
  rintro s u _ (_ | _ | _ | ⟨r, q⟩)
  rw [← mul_assoc, k _ _ _ q, mul_assoc, h _ _ _ r, mul_assoc]

theorem Flow.ite {e : Record → Bool} (h : Flow c (fun s => if e s then A s else B s) C)
    (k : Flow d (fun s => if e s then A s else B s) C) : Flow (.ite e c d) (fun s => if e s then A s else B s) C := by
  rintro s t K (_ | _ | _ | _ | ⟨_, r⟩ | ⟨_, r⟩)
  · exact h _ _ _ r
  · exact k _ _ _ r

end Rules

/-! ## Symbols and operators agree -/
section Symbols
variable {n : ℕ}

theorem sign_add (a b : ZMod 2) : sign (a + b) = sign a * sign b := by
  have h : ∀ a b : ZMod 2, a + b = 0 ↔ (a = 0 ↔ b = 0) := by decide
  unfold sign; simp only [h]; by_cases x : a = 0 <;> by_cases y : b = 0 <;> simp [x, y]
theorem sign_sq (a : ZMod 2) : sign a * sign a = 1 := by unfold sign; split <;> norm_num
theorem turns_add (a b : ZMod 4) : I ^ (a + b).val = I ^ a.val * I ^ b.val := by
  rw [ZMod.val_add, ← I_pow_eq_pow_mod, pow_add]

/-- 0 or 2: `i` to this power is the sign. -/
def twice (b : ZMod 2) : ZMod 4 := if b = 0 then 0 else 2
theorem turns_twice (b : ZMod 2) : I ^ (twice b).val = sign b := by
  unfold twice sign; split
  · simp
  · rw [show (2 : ZMod 4).val = 2 from rfl]; exact I_sq

def Pauli.one : Pauli n := ⟨0, 0, 0⟩
def Pauli.mul (p q : Pauli n) : Pauli n := ⟨p.a + q.a + twice (p.z ⬝ᵥ q.x), p.x + q.x, p.z + q.z⟩
/-- `i p` -/
def Pauli.turn (p : Pauli n) : Pauli n := { p with a := p.a + 1 }
/-- `-p` -/
def Pauli.neg (p : Pauli n) : Pauli n := { p with a := p.a + 2 }
def Pauli.comm (p q : Pauli n) : Bool := p.z ⬝ᵥ q.x = q.z ⬝ᵥ p.x
/-- `p` is an observable: its square is 1. -/
def Pauli.good (p : Pauli n) : Bool := p.mul p = .one

theorem op_one : (Pauli.one : Pauli n).op = 1 := by ext ψ r; simp [Pauli.op, Pauli.one, sign]
theorem op_mul (p q : Pauli n) : (p.mul q).op = p.op * q.op := by
  refine LinearMap.ext fun ψ => funext fun r => ?_
  simp only [Pauli.op, Pauli.mul, Module.End.mul_apply, LinearMap.coe_mk, AddHom.coe_mk, turns_add, turns_twice]
  rw [show r + (p.x + q.x) = r + p.x + q.x by abel, add_dotProduct, sign_add, dotProduct_add p.z (r + p.x), sign_add]
  linear_combination (I ^ p.a.val * I ^ q.a.val * sign (p.z ⬝ᵥ (r + p.x)) * sign (q.z ⬝ᵥ (r + p.x + q.x)) * ψ (r + p.x + q.x)) *
    sign_sq (p.z ⬝ᵥ q.x)
theorem op_turn (p : Pauli n) : p.turn.op = I • p.op := by
  refine LinearMap.ext fun ψ => funext fun r => ?_
  simp only [Pauli.op, Pauli.turn, LinearMap.coe_mk, AddHom.coe_mk, turns_add, LinearMap.smul_apply, Pi.smul_apply, smul_eq_mul]
  rw [show (1 : ZMod 4).val = 1 from rfl]; ring
theorem op_neg (p : Pauli n) : p.neg.op = -p.op := by
  refine LinearMap.ext fun ψ => funext fun r => ?_
  simp only [Pauli.op, Pauli.neg, LinearMap.coe_mk, AddHom.coe_mk, turns_add, LinearMap.neg_apply, Pi.neg_apply]
  rw [show (2 : ZMod 4).val = 2 from rfl, I_sq]; ring
theorem op_good {p : Pauli n} (h : p.good) : p.op * p.op = 1 := by rw [← op_mul, of_decide_eq_true h, op_one]
theorem twice_ne {a b : ZMod 2} (h : a ≠ b) : twice a = twice b + 2 := by revert a b; decide
theorem op_comm {p q : Pauli n} : if p.comm q then p.op * q.op = q.op * p.op else p.op * q.op = -(q.op * p.op) := by
  simp only [Pauli.comm, decide_eq_true_eq, ← op_mul, ← op_neg]
  split <;> rename_i h
  · congr 1; simp only [Pauli.mul, h, add_comm]
  · congr 1; simp only [Pauli.mul, Pauli.neg, twice_ne h]; congr 1 <;> abel
end Symbols

/-! ## The checker -/

/-- What has to hold before: anything will do, nothing will do, or this operator. -/
inductive Want (n : ℕ)
  | any
  | fail
  | is (p : Pauli n)

instance {n} : DecidableEq (Want n)
  | .is p, .is q => decidable_of_iff (p = q) (by simp)
  | .any, .any | .fail, .fail => isTrue rfl
  | .any, .fail | .fail, .any | .is _, .any | .is _, .fail | .any, .is _ | .fail, .is _ => isFalse (by simp)

/-- Before a measurement of `p`, if `u` is wanted after the result 0 and `v` after the result 1. -/
def join {n} (p : Pauli n) : Want n → Want n → Want n
  | .any, .any => .any
  | .is b, .any | .any, .is b => if p.comm b then .is b else .fail
  | .is b, .is b' =>
    if p.comm b && (b = b' || b = (p.mul b').neg) then .is b
    else if p.comm b && (p.mul b = b' || p.mul b = (p.mul b').neg) then .is (p.mul b)
    else .fail
  | _, _ => .fail

/-- Goes backwards through the program: what has to hold before `c`, so that `B` holds afterwards. -/
def back {n} : Prog n → (Record → Want n) → Record → Want n
  | .skip, B, s => B s
  | .abort, _, _ => .any
  | .rot p, B, s => match B s with
    | .is b => if p.good then if p.comm b then .is b else .is (p.mul b).turn else .fail
    | w => w
  | .meas p, B, s => if p.good then join p (B (false :: s)) (B (true :: s)) else .fail
  | .seq c d, B, s => back c (back d B) s
  | .ite e c d, B, s => if e s then back c B s else back d B s

/-- Does the program take `A` to `B`? -/
def check {n} (c : Prog n) (A : Pauli n) (B : Record → Pauli n) : Bool :=
  match back c (fun t => .is (B t)) [] with
  | .is a => a = A
  | .any => true
  | .fail => false

/-- What the checker claims about one course of events. -/
def Claim {n} (w : Want n) (after : Want n) (K : Oper n) : Prop := match w with
  | .fail => True
  | .any => after = .any
  | .is a => after = .any ∨ ∃ b, after = .is b ∧ b.op * K = K * a.op

theorem comm_mul {n} {p b : Pauli n} (c : p.comm b = true) : p.comm (p.mul b) = true := by
  simp only [Pauli.comm, decide_eq_true_eq] at c ⊢; simp only [Pauli.mul, dotProduct_add, add_dotProduct, c]

section Algebra
variable {R : Type*} [Ring R] [Algebra ℂ R] {p b b' : R}
theorem flipped (sq : p * p = 1) (e : b = -(p * b')) : b' = (if true = true then -1 else 1 : ℂ) • (p * b) := by
  rw [e, mul_neg, ← mul_assoc, sq, one_mul]; simp
theorem flipped' (sq : p * p = 1) : b' = (if true = true then -1 else 1 : ℂ) • (p * -(p * b')) := by
  rw [mul_neg, ← mul_assoc, sq, one_mul]; simp
theorem turned (com : p * b = -(b * p)) : p * (I • (p * b)) = -((I • (p * b)) * p) := by
  have h : p * (p * b) = -(p * b * p) := by conv_lhs => rw [com]
                                            rw [mul_neg, mul_assoc]
  rw [mul_smul_comm, h, smul_neg, smul_mul_assoc]
theorem turned' (sq : p * p = 1) (com : p * b = -(b * p)) : b = I • ((I • (p * b)) * p) := by
  rw [smul_mul_assoc, smul_smul, I_mul_I, com, neg_mul, mul_assoc, sq, mul_one]; simp
end Algebra

theorem join_sound {n} {p : Pauli n} (g : p.good) {B : Record → Want n} {s t K} (r : Run (.meas p) s t K) :
    Claim (join p (B (false :: s)) (B (true :: s))) (B t) K := by
  have sq := op_good g
  -- the two ways to use the rule for measurements
  have same : ∀ {b : Pauli n} (v : Bool), p.comm b = true →
      b.op * ((2 : ℂ)⁻¹ • (1 + (if v then -1 else 1 : ℂ) • p.op)) = ((2 : ℂ)⁻¹ • (1 + (if v then -1 else 1 : ℂ) • p.op)) * b.op := by
    intro b v c
    have com := op_comm (p := p) (q := b); rw [if_pos c] at com
    simp only [mul_smul_comm, smul_mul_assoc, mul_add, add_mul, mul_one, one_mul, com]
  have other : ∀ {a b : Pauli n} (v : Bool), p.comm a = true → b.op = (if v then -1 else 1 : ℂ) • (p.op * a.op) →
      b.op * ((2 : ℂ)⁻¹ • (1 + (if v then -1 else 1 : ℂ) • p.op)) = ((2 : ℂ)⁻¹ • (1 + (if v then -1 else 1 : ℂ) • p.op)) * a.op := by
    intro a b v c e
    have com := op_comm (p := p) (q := a); rw [if_pos c] at com
    have k : p.op * a.op * p.op = a.op := by rw [com, mul_assoc, sq, mul_one]
    rw [e]; simp only [mul_smul_comm, smul_mul_assoc, mul_add, add_mul, mul_one, one_mul, k]
    cases v <;> simp only [if_true, if_false, Bool.false_eq_true] <;> module
  have twice_p : ∀ q : Pauli n, p.op * (p.op * q.op) = q.op := fun q => by rw [← mul_assoc, sq, one_mul]
  cases r with | meas v =>
  generalize e0 : B (false :: s) = u
  generalize e1 : B (true :: s) = w
  have now : B (v :: s) = if v then w else u := by cases v <;> simp [e0, e1]
  rw [now]
  rcases u with _ | _ | b <;> rcases w with _ | _ | b' <;> cases v <;>
    simp only [join, Claim, if_true, if_false, Bool.false_eq_true]
  · split_ifs with c
    · exact Or.inl trivial
    · exact True.intro
  · split_ifs with c
    · exact Or.inr ⟨b', rfl, same true c⟩
    · exact True.intro
  · split_ifs with c
    · exact Or.inr ⟨b, rfl, same false c⟩
    · exact True.intro
  · split_ifs with c
    · exact Or.inl trivial
    · exact True.intro
  all_goals
    split_ifs with h k
    rotate_left 2
    · exact True.intro
  · simp only [Bool.and_eq_true] at h
    exact Or.inr ⟨b, rfl, same false h.1⟩
  · simp only [Bool.and_eq_true] at k
    refine Or.inr ⟨b, rfl, other false (comm_mul k.1) ?_⟩
    rw [op_mul, twice_p]; simp
  · simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    refine Or.inr ⟨b', rfl, ?_⟩
    rcases h.2 with e | e
    · subst e; exact same true h.1
    · refine other true h.1 ?_
      have e := congrArg Pauli.op e; rw [op_neg, op_mul] at e
      exact flipped (p := p.op) (b := b.op) (b' := b'.op) sq e
  · simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at k
    refine Or.inr ⟨b', rfl, ?_⟩
    rcases k.2 with e | e
    · rw [← e]; exact same true (comm_mul k.1)
    · refine other true (comm_mul k.1) ?_
      have e := congrArg Pauli.op e; rw [op_neg, op_mul, op_mul] at e
      rw [op_mul, e]; exact flipped' (p := p.op) (b' := b'.op) sq

/-- **The checker is right** about every command, whatever is wanted afterwards. -/
theorem back_sound {n} (c : Prog n) : ∀ {B : Record → Want n} {s t K}, Run c s t K → Claim (back c B s) (B t) K := by
  induction c with
  | skip =>
    rintro B s _ _ ⟨⟩; simp only [back]
    cases h : B s with
    | any => simp [Claim]
    | fail => trivial
    | is a => exact .inr ⟨a, rfl, by simp⟩
  | abort => rintro B s _ _ ⟨⟩
  | rot p =>
    rintro B s _ _ ⟨⟩; simp only [back]
    cases h : B s with
    | any => simp [Claim]
    | fail => trivial
    | is b =>
      simp only []
      split_ifs with g c
      · refine .inr ⟨b, rfl, ?_⟩
        have com := op_comm (p := p) (q := b); rw [if_pos c] at com
        exact Flow.rot (A := fun _ => b.op) (B := fun _ => b.op) (op_good g) (fun _ => .inl ⟨com, rfl⟩) s s _ .rot
      · refine .inr ⟨b, rfl, ?_⟩
        have com := op_comm (p := p) (q := b); rw [if_neg c] at com
        refine Flow.rot (A := fun _ => (p.mul b).turn.op) (B := fun _ => b.op) (op_good g) (fun _ => .inr ⟨?_, ?_⟩) s s _ .rot
        · rw [op_turn, op_mul]; exact turned com
        · show b.op = _; rw [op_turn, op_mul]; exact turned' (op_good g) com
      · trivial
  | meas p =>
    intro B s t K r; simp only [back]
    split_ifs with g
    · exact join_sound g r
    · trivial
  | seq c d hc hd =>
    intro B s u M r
    cases r with | seq r q =>
    have h := hc (B := back d B) r; have k := hd (B := B) q
    simp only [back]
    cases w : back c (back d B) s with
    | fail => trivial
    | any => rw [w] at h; simp only [Claim] at h ⊢; rw [h] at k; exact k
    | is a =>
      rw [w] at h; simp only [Claim] at h ⊢
      rcases h with h | ⟨b, h, e⟩
      · rw [h] at k; exact .inl k
      · rw [h] at k; rcases k with k | ⟨b', k, e'⟩
        · exact .inl k
        · exact .inr ⟨b', k, by rw [← mul_assoc, e', mul_assoc, e, mul_assoc]⟩
  | ite e c d hc hd =>
    intro B s t K r; simp only [back]
    cases r with
    | yes h r => rw [if_pos h]; exact hc r
    | no h r => rw [if_neg (by simp [h])]; exact hd r

/-- **Main theorem.**  If the checker accepts, then the program does what the specification says: in every course of events,
measuring `B` afterwards is the same as measuring `A` before. -/
theorem check_sound {n} {c : Prog n} {A : Pauli n} {B : Record → Pauli n} (h : check c A B = true) {t K} (r : Run c [] t K) :
    (B t).op * K = K * A.op := by
  have k := back_sound c (B := fun t => .is (B t)) r
  unfold check at h
  cases w : back c (fun t => .is (B t)) [] with
  | fail => simp [w] at h
  | any => rw [w] at k; simp [Claim] at k
  | is a =>
    rw [w] at k h; simp only [Claim, decide_eq_true_eq] at k h; subst h
    rcases k with k | ⟨b, e, k⟩
    · simp at k
    · simp only [Want.is.injEq] at e; rw [e]; exact k

/-! ## Example: teleportation with feedback -/
section Example
/-- The Pauli operator `p` if the results say so.  Two quarter turns are a half turn. -/
def flip {n} (e : Record → Bool) (p : Pauli n) : Prog n := .ite e (.seq (.rot p) (.rot p)) .skip
def X (q : Fin 2) : Pauli 2 := ⟨0, Pi.single q 1, 0⟩
def Z (q : Fin 2) : Pauli 2 := ⟨0, 0, Pi.single q 1⟩
infixr:60 " ;; " => Prog.seq

/-- Qubit 0 is `a`, qubit 1 is `b`.  The last result is the first in the list. -/
def teleport : Prog 2 :=
  .meas (Z 1) ;; flip (·[0]!) (X 1) ;;              -- b ← |0⟩
  .meas ((X 0).mul (X 1)) ;; .meas (Z 0) ;;         -- x ← M(X(a) X(b)) ; z ← M(Z(a))
  flip (·[1]!) (Z 1) ;; flip (·[0]!) (X 1)          -- Z(b)^x ; X(b)^z

theorem teleport_X : check teleport (X 0) (fun _ => X 1) = true := by decide +kernel
theorem teleport_Z : check teleport (Z 0) (fun _ => Z 1) = true := by decide +kernel
/-- Without the last correction it is refused. -/
example : check (.meas (Z 1) ;; flip (·[0]!) (X 1) ;; .meas ((X 0).mul (X 1)) ;; .meas (Z 0) ;; flip (·[1]!) (Z 1)) (Z 0)
    (fun _ => Z 1) = false := by decide +kernel
/-- So for every state, in every course of events, `X` of `a` before is `X` of `b` afterwards. -/
theorem teleport_right {t K} (r : Run teleport [] t K) : (X 1).op * K = K * (X 0).op ∧ (Z 1).op * K = K * (Z 0).op :=
  ⟨check_sound teleport_X r, check_sound teleport_Z r⟩

/-- Repeat until success, at most `k` times: turn both qubits, measure `Z Z`; at the result 1 try again.  A loop is a recursion. -/
def tries : ℕ → Prog 2
  | 0 => .abort
  | k + 1 => .meas (X 0) ;; .meas ((Z 0).mul (Z 1)) ;; .ite (·.headD false) (tries k) .skip

/-- For EVERY number of attempts: whoever gets through has `Z Z = +1`. -/
theorem tries_right : ∀ k, Flow (tries k) (fun _ => 1) (fun _ => ((Z 0).mul (Z 1)).op)
  | 0 => .abort
  | k + 1 => by
    refine .seq (B := fun _ => 1) (.meas (op_good (by decide +kernel)) (by simp) fun _ _ => .inl rfl) ?_
    refine .seq (B := fun s => if s.headD false then 1 else ((Z 0).mul (Z 1)).op)
      (.meas (op_good (by decide +kernel)) (by simp) ?_) ?_
    · intro s v; cases v
      · exact .inr (by simp)
      · exact .inl rfl
    · rintro s t K (_ | _ | _ | _ | ⟨h, r⟩ | ⟨h, r⟩)
      · show _ = K * (if s.headD false = true then (1 : Oper 2) else _)
        rw [if_pos h]; exact tries_right k _ _ _ r
      · cases r; show _ = _ * (if s.headD false = true then (1 : Oper 2) else _)
        rw [if_neg (by rw [show s.headD false = false from h]; decide), mul_one, one_mul]
end Example
#print axioms check_sound
#print axioms teleport_right
#print axioms tries_right

end LogicalQ
