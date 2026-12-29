import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
/-!
# Magic state distillation with density matrices

The model of arXiv:1905.06903, section 3: `n` qubits start in |+⟩, and some rotations `P_{±π/8} = e^{−iP(±π/8)}` follow, where `P` is a product of Z.  Instead of `P_φ`, a rotation
does `P_{φ + δ}` with the probability `w`, for some pairs `(w, δ)`.  In the end some qubits are measured in the basis X, and the state is thrown away if one result is −1.

    ρ_out = (1/(1 − p_fail))·(1 ⊗ Π_X ⊗ … ⊗ Π_X)·ρ·(1 ⊗ Π_X ⊗ … ⊗ Π_X)        1 − p_fail = tr[(1 ⊗ Π_X ⊗ … ⊗ Π_X)·ρ]        p_out = 1 − tr(ρ_ideal·ρ_out)

**To be read** up to `Protocol.error`: these are the definitions of the paper.  `Protocol.error_eq` says that `p_out` is 1 minus a quotient of two sums of powers of `1 − 2q`, where `q`
is the probability of a Z error that has the same effect as the pairs `(w, δ)`.
-/
namespace LogicalQ.Distillation
open Matrix Complex
open scoped Real ComplexConjugate
variable {n : ℕ}

/-! ## The definitions of the paper -/

/-- A state of the basis: 0 or 1 for each qubit -/
abbrev Basis (n : ℕ) := Fin n → Bool
/-- `A₀ ⊗ A₁ ⊗ …` -/
def tensor (A : Fin n → Matrix Bool Bool ℂ) : Matrix (Basis n) (Basis n) ℂ := of fun x y => ∏ q, A q (x q) (y q)
def X : Matrix Bool Bool ℂ := of fun a b => if a = b then 0 else 1
def Z : Matrix Bool Bool ℂ := diagonal fun b => if b then -1 else 1
/-- `|+⟩ = (|0⟩ + |1⟩)/√2` -/
noncomputable def plus : Bool → ℂ := fun _ => 1 / √2
/-- `|m̃⟩ = (|0⟩ + e^{−iπ/4}|1⟩)/√2` -/
noncomputable def magic : Bool → ℂ := fun b => (if b then exp (-(I * (π / 4))) else 1) / √2
/-- `|v⟩⟨v|` -/
noncomputable def pure (v : Bool → ℂ) : Matrix Bool Bool ℂ := vecMulVec v (star v)
/-- `Π_X = (1 + X)/2` -/
noncomputable def projector : Matrix Bool Bool ℂ := (1 / 2 : ℂ) • (1 + X)

/-- The product of Z on these qubits -/
def product (P : Fin n → Bool) : Matrix (Basis n) (Basis n) ℂ := tensor fun q => if P q then Z else 1
/-- `P_φ = e^{−iPφ}` -/
noncomputable def turn (P : Fin n → Bool) (φ : ℝ) : Matrix (Basis n) (Basis n) ℂ := NormedSpace.exp ((-(I * φ)) • product P)

/-- `P_{π/8}`, or `P_{−π/8}` if `minus`, where `P` is Z on the qubits `on` -/
structure Rotation (n : ℕ) where
  on : Fin n → Bool
  minus : Bool := false
/-- The same with the numbers of the qubits, from 1 as in the figures -/
def Rotation.at (l : List ℕ) (minus : Bool := false) : Rotation n := ⟨fun q => l.contains (q.val + 1), minus⟩
noncomputable def Rotation.angle (r : Rotation n) : ℝ := if r.minus then -(π / 8) else π / 8

/-- `(w, δ)`: with the probability `w`, a rotation has the angle `φ + δ`. -/
abbrev Errors := List (ℝ × ℝ)
/-- A Z error on the magic state: `P_{π/2}` follows with the probability `p`. -/
noncomputable def zErrors (p : ℝ) : Errors := [(1 - p, 0), (p, π / 2)]
/-- X, Y and Z errors on the magic state, each with the probability `p/3`: `P_{−π/4}`, `P_{π/4}` or `P_{π/2}` follows. -/
noncomputable def pauliErrors (p : ℝ) : Errors := [(1 - p, 0), (p / 3, -(π / 4)), (p / 3, π / 4), (p / 3, π / 2)]
/-- `ρ ↦ Σ w·P_{φ+δ} ρ P_{φ+δ}†` -/
noncomputable def Rotation.apply (r : Rotation n) (E : Errors) (ρ : Matrix (Basis n) (Basis n) ℂ) : Matrix (Basis n) (Basis n) ℂ :=
  (E.map fun e => (e.1 : ℂ) • (turn r.on (r.angle + e.2) * ρ * (turn r.on (r.angle + e.2))ᴴ)).sum

/-- The rotations, and which qubits come out.  The others are measured. -/
structure Protocol (n : ℕ) where
  rotations : List (Rotation n)
  output : Fin n → Bool
namespace Protocol
variable (C : Protocol n) (E : Errors)
/-- The state before the measurements -/
noncomputable def state : Matrix (Basis n) (Basis n) ℂ := C.rotations.foldl (fun ρ r => r.apply E ρ) (tensor fun _ => pure plus)
/-- `1 ⊗ Π_X ⊗ … ⊗ Π_X` -/
noncomputable def project : Matrix (Basis n) (Basis n) ℂ := tensor fun q => if C.output q then 1 else projector
/-- `1 − p_fail` -/
noncomputable def kept : ℂ := (C.project * C.state E).trace
/-- `ρ_out` -/
noncomputable def out : Matrix (Basis n) (Basis n) ℂ := (1 / C.kept E) • (C.project * C.state E * C.project)
/-- `ρ_ideal = |m̃⟩⟨m̃| ⊗ |+⟩⟨+| ⊗ … ⊗ |+⟩⟨+|` -/
noncomputable def ideal : Matrix (Basis n) (Basis n) ℂ := tensor fun q => if C.output q then pure magic else pure plus
/-- **`p_out = 1 − tr(ρ_ideal·ρ_out)`** -/
noncomputable def error : ℂ := 1 - (C.ideal * C.out E).trace
end Protocol

/-! ## The state, entry by entry -/

/-- The value of a product of Z in a state of the basis, 1 or −1 -/
def value (P : Fin n → Bool) (x : Basis n) : ℤ := ∏ q, if P q && x q then -1 else 1

theorem product_eq (P : Fin n → Bool) : product P = diagonal fun x => ((value P x : ℤ) : ℂ) := by
  ext x y
  by_cases h : x = y
  · subst h
    simp only [product, tensor, of_apply, diagonal_apply_eq, value, Int.cast_prod]
    refine Finset.prod_congr rfl fun q _ => ?_
    cases P q <;> cases x q <;> simp [Z]
  · obtain ⟨q, hq⟩ := Function.ne_iff.1 h
    rw [diagonal_apply_ne _ h]
    refine Finset.prod_eq_zero (Finset.mem_univ q) ?_
    show (if P q = true then Z else 1) (x q) (y q) = 0
    by_cases o : P q = true
    · rw [if_pos o]; exact diagonal_apply_ne _ hq
    · rw [if_neg o]; exact one_apply_ne hq

theorem value_mul (P : Fin n → Bool) (x y : Basis n) : value P x * value P y = value P fun q => x q ^^ y q := by
  simp only [value, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun q _ => ?_
  have : ∀ a b c : Bool, ((if (a && b) = true then (-1 : ℤ) else 1) * if (a && c) = true then -1 else 1) = if (a && (b ^^ c)) = true then -1 else 1 := by decide
  exact this _ _ _

theorem value_cases (P : Fin n → Bool) (x : Basis n) : value P x = 1 ∨ value P x = -1 := by
  have h : value P x * value P x = 1 := by rw [value_mul]; simp [value]
  exact mul_self_eq_one_iff.1 h

theorem turn_eq (P : Fin n → Bool) (φ : ℝ) : turn P φ = diagonal fun x => exp (-(I * φ) * (value P x : ℤ)) := by
  rw [turn, product_eq, ← diagonal_smul, exp_diagonal]
  congr 1
  ext x
  rw [Pi.coe_exp, ← exp_eq_exp_ℂ]
  simp

/-- The factor that a rotation gives to an entry -/
theorem turned (P : Fin n → Bool) (φ : ℝ) (ρ : Matrix (Basis n) (Basis n) ℂ) (x y : Basis n) :
    (turn P φ * ρ * (turn P φ)ᴴ) x y = ρ x y * exp (-(I * φ) * ((value P x - value P y : ℤ) : ℂ)) := by
  rw [turn_eq, diagonal_conjTranspose, mul_diagonal, diagonal_mul]
  have : star (fun x => exp (-(I * φ) * ((value P x : ℤ) : ℂ))) y = exp (I * φ * ((value P y : ℤ) : ℂ)) := by
    rw [Pi.star_apply, star_def, ← exp_conj]; simp
  rw [this, mul_comm _ (ρ x y), mul_assoc, ← Complex.exp_add]
  congr 2
  push_cast; ring

/-- These errors have the same effect as a Z error with the probability `q`. -/
def Errors.Like (E : Errors) (q : ℝ) : Prop := (E.map fun e => (e.1 : ℂ)).sum = 1 ∧
  (E.map fun e => (e.1 : ℂ) * exp (-(I * e.2) * 2)).sum = 1 - 2 * q ∧ (E.map fun e => (e.1 : ℂ) * exp (-(I * e.2) * (-2))).sum = 1 - 2 * q

theorem zErrors_like (p : ℝ) : Errors.Like (zErrors p) p := by
  have a : exp (-(I * ((π / 2 : ℝ) : ℂ)) * 2) = -1 := by
    rw [show -(I * ((π / 2 : ℝ) : ℂ)) * 2 = -(π * I) by push_cast; ring, Complex.exp_neg, exp_pi_mul_I]; norm_num
  have b : exp (-(I * ((π / 2 : ℝ) : ℂ)) * (-2)) = -1 := by
    rw [show -(I * ((π / 2 : ℝ) : ℂ)) * (-2) = π * I by push_cast; ring, exp_pi_mul_I]
  refine ⟨by simp [zErrors], ?_, ?_⟩
  · simp only [zErrors, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, a]; simp; ring
  · simp only [zErrors, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, b]; simp; ring

/-- Half of the time, a rotation by ±π/4 is a Z error. -/
theorem pauliErrors_like (p : ℝ) : Errors.Like (pauliErrors p) (2 * p / 3) := by
  have a : exp (-(I * ((π / 2 : ℝ) : ℂ)) * 2) = -1 := by
    rw [show -(I * ((π / 2 : ℝ) : ℂ)) * 2 = -(π * I) by push_cast; ring, Complex.exp_neg, exp_pi_mul_I]; norm_num
  have b : exp (-(I * ((π / 2 : ℝ) : ℂ)) * (-2)) = -1 := by
    rw [show -(I * ((π / 2 : ℝ) : ℂ)) * (-2) = π * I by push_cast; ring, exp_pi_mul_I]
  have c : exp (-(I * ((π / 4 : ℝ) : ℂ)) * 2) = -I := by
    rw [show -(I * ((π / 4 : ℝ) : ℂ)) * 2 = -(π / 2 * I) by push_cast; ring, Complex.exp_neg, exp_pi_div_two_mul_I, inv_I]
  have d : exp (-(I * ((π / 4 : ℝ) : ℂ)) * (-2)) = I := by
    rw [show -(I * ((π / 4 : ℝ) : ℂ)) * (-2) = π / 2 * I by push_cast; ring, exp_pi_div_two_mul_I]
  have c' : exp (-(I * ((-(π / 4) : ℝ) : ℂ)) * 2) = I := (congrArg exp (by push_cast; ring)).trans d
  have d' : exp (-(I * ((-(π / 4) : ℝ) : ℂ)) * (-2)) = -I := (congrArg exp (by push_cast; ring)).trans c
  refine ⟨by simp [pauliErrors]; ring, ?_, ?_⟩
  · simp only [pauliErrors, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, a, c, c']; push_cast; simp; ring
  · simp only [pauliErrors, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, b, d, d']; push_cast; simp; ring

/-- −1 or 1, and the sign of the angle -/
def Rotation.sign (r : Rotation n) : ℤ := if r.minus then -1 else 1

theorem Rotation.apply_entry (r : Rotation n) {E : Errors} {q : ℝ} (like : E.Like q) (ρ : Matrix (Basis n) (Basis n) ℂ) (x y : Basis n) :
    r.apply E ρ x y = ρ x y * exp (-(I * (π / 8)) * ((r.sign * (value r.on x - value r.on y) : ℤ) : ℂ)) *
      if value r.on (fun j => x j ^^ y j) = -1 then 1 - 2 * (q : ℂ) else 1 := by
  have one : ∀ E : Errors, (E.map fun e => (e.1 : ℂ) • (turn r.on (r.angle + e.2) * ρ * (turn r.on (r.angle + e.2))ᴴ)).sum x y =
      ρ x y * exp (-(I * (π / 8)) * ((r.sign * (value r.on x - value r.on y) : ℤ) : ℂ)) *
        (E.map fun e => (e.1 : ℂ) * exp (-(I * e.2) * ((value r.on x - value r.on y : ℤ) : ℂ))).sum := by
    intro E
    induction E with
    | nil => simp
    | cons e E ih =>
      simp only [List.map_cons, List.sum_cons, add_apply, ih, smul_apply, turned, mul_add]
      congr 1
      have : exp (-(I * ((r.angle + e.2 : ℝ) : ℂ)) * ((value r.on x - value r.on y : ℤ) : ℂ)) =
          exp (-(I * (π / 8)) * ((r.sign * (value r.on x - value r.on y) : ℤ) : ℂ)) * exp (-(I * e.2) * ((value r.on x - value r.on y : ℤ) : ℂ)) := by
        rw [← Complex.exp_add]
        congr 1
        unfold angle sign
        split_ifs <;> push_cast <;> ring
      rw [this, smul_eq_mul]; ring
  rw [apply, one]
  congr 1
  obtain ⟨h0, h1, h2⟩ := like
  rw [← value_mul]
  rcases value_cases r.on x with a | a <;> rcases value_cases r.on y with b | b <;> rw [a, b]
  · simpa using h0
  · simpa using h1
  · simpa using h2
  · simpa using h0

namespace Protocol
variable (C : Protocol n)
/-- How many rotations see this change of the state: the product of Z has another value. -/
def places (χ : Basis n) : ℕ := C.rotations.countP fun r => value r.on χ = -1
/-- The angle that all rotations together give to a state of the basis, in units of π/8 -/
def phase (x : Basis n) : ℤ := (C.rotations.map fun r => r.sign * value r.on x).sum

theorem folded {E : Errors} {q : ℝ} (like : E.Like q) (l : List (Rotation n)) (ρ : Matrix (Basis n) (Basis n) ℂ) (x y : Basis n) :
    l.foldl (fun ρ r => r.apply E ρ) ρ x y = ρ x y *
      exp (-(I * (π / 8)) * (((l.map fun r => r.sign * value r.on x).sum - (l.map fun r => r.sign * value r.on y).sum : ℤ) : ℂ)) *
      (1 - 2 * (q : ℂ)) ^ l.countP fun r => value r.on (fun j => x j ^^ y j) = -1 := by
  induction l generalizing ρ with
  | nil => simp
  | cons r l ih =>
    rw [List.foldl_cons, ih, r.apply_entry like]
    simp only [List.map_cons, List.sum_cons, List.countP_cons, pow_add]
    have : exp (-(I * (π / 8)) * ((r.sign * value r.on x + (l.map fun r => r.sign * value r.on x).sum -
          (r.sign * value r.on y + (l.map fun r => r.sign * value r.on y).sum) : ℤ) : ℂ)) =
        exp (-(I * (π / 8)) * ((r.sign * (value r.on x - value r.on y) : ℤ) : ℂ)) *
        exp (-(I * (π / 8)) * (((l.map fun r => r.sign * value r.on x).sum - (l.map fun r => r.sign * value r.on y).sum : ℤ) : ℂ)) := by
      rw [← Complex.exp_add]; congr 1; push_cast; ring
    rw [this]
    by_cases h : value r.on (fun j => x j ^^ y j) = -1
    · simp only [h, decide_true, if_true, pow_one]; ring
    · simp only [h, decide_false, Bool.false_eq_true, if_false, pow_zero]; ring

private theorem half : (1 : ℂ) / (√2 : ℝ) * (1 / (√2 : ℝ)) = 1 / 2 := by
  rw [div_mul_div_comm, ← ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
theorem pure_plus (a b : Bool) : pure plus a b = 1 / 2 := by
  simp only [pure, plus, vecMulVec_apply, Pi.star_apply, star_def, map_div₀, map_one, conj_ofReal]
  exact half

/-- The state before the measurements, entry by entry -/
theorem state_entry {E : Errors} {q : ℝ} (like : E.Like q) (x y : Basis n) :
    C.state E x y = (1 / 2) ^ n * exp (-(I * (π / 8)) * ((C.phase x - C.phase y : ℤ) : ℂ)) * (1 - 2 * (q : ℂ)) ^ C.places fun j => x j ^^ y j := by
  rw [state, folded like]
  simp [tensor, pure_plus, phase, places]

/-- The sum of ±1 over the qubits that come out -/
def outputs (x : Basis n) : ℤ := ∑ j, if C.output j then (if x j then -1 else 1) else 0
/-- **Without errors, the state is `ρ_ideal`**: all rotations together are a rotation by −π/8 of each qubit that comes out, for each state of the basis. -/
def Prepares : Prop := ∀ x : Basis n, (C.phase x + C.outputs x) % 16 = (C.phase (fun _ => false) + C.outputs fun _ => false) % 16
instance : Decidable C.Prepares := inferInstanceAs (Decidable (∀ _ : Basis n, _))

theorem pure_magic (a b : Bool) : pure magic a b = 1 / 2 * exp (I * (π / 8) * (((if a then -1 else 1) - (if b then -1 else 1) : ℤ) : ℂ)) := by
  have h := half
  have c : conj (exp (-(I * (π / 4)))) = exp (I * (π / 4)) := by
    rw [← exp_conj, map_neg, map_mul, conj_I, map_div₀, conj_ofReal, show conj (4 : ℂ) = 4 from map_ofNat _ 4]; congr 1; ring
  simp only [pure, magic, vecMulVec_apply, Pi.star_apply, star_def, map_div₀, conj_ofReal]
  cases a <;> cases b
  · simpa using half
  · rw [show ((1 : ℂ)) = 1 from rfl]
    simp only [Bool.false_eq_true, if_false, if_true, c]
    rw [show (1 : ℂ) / (√2 : ℝ) * (exp (I * (π / 4)) / (√2 : ℝ)) = 1 / (√2 : ℝ) * (1 / (√2 : ℝ)) * exp (I * (π / 4)) by ring, half]
    congr 2; push_cast; ring
  · simp only [Bool.false_eq_true, if_false, if_true, map_one]
    rw [show exp (-(I * (π / 4))) / (√2 : ℝ) * ((1 : ℂ) / (√2 : ℝ)) = 1 / (√2 : ℝ) * (1 / (√2 : ℝ)) * exp (-(I * (π / 4))) by ring, half]
    congr 2; push_cast; ring
  · simp only [if_true, c]
    rw [show exp (-(I * (π / 4))) / (√2 : ℝ) * (exp (I * (π / 4)) / (√2 : ℝ)) = 1 / (√2 : ℝ) * (1 / (√2 : ℝ)) * (exp (-(I * (π / 4))) * exp (I * (π / 4))) by ring, half,
      ← Complex.exp_add]
    simp

theorem ideal_entry (x y : Basis n) : C.ideal x y = (1 / 2) ^ n * exp (I * (π / 8) * ((C.outputs x - C.outputs y : ℤ) : ℂ)) := by
  have : ∀ j, (if C.output j then pure magic else pure plus) (x j) (y j) =
      1 / 2 * exp (I * (π / 8) * (((if C.output j then (if x j then -1 else 1) else 0) - (if C.output j then (if y j then -1 else 1) else 0) : ℤ) : ℂ)) := by
    intro j
    cases C.output j
    · simp [pure_plus]
    · simpa using pure_magic (x j) (y j)
  simp only [ideal, tensor, of_apply, this, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin, ← Complex.exp_sum, ← Finset.mul_sum, outputs,
    ← Finset.sum_sub_distrib]
  push_cast
  rfl

theorem turn_sixteen {m : ℤ} (h : m % 16 = 0) : exp (I * (π / 8) * (m : ℂ)) = 1 := by
  obtain ⟨k, rfl⟩ := Int.dvd_of_emod_eq_zero h
  rw [show I * (π / 8) * ((16 * k : ℤ) : ℂ) = k * (2 * π * I) by push_cast; ring]
  exact exp_int_mul_two_pi_mul_I k

/-- A sum over two states that looks only at their difference -/
theorem sum_differences (f : Basis n → ℂ) : ∑ x : Basis n, ∑ y : Basis n, f (fun j => x j ^^ y j) = 2 ^ n * ∑ χ, f χ := by
  have (x : Basis n) : ∑ y : Basis n, f (fun j => x j ^^ y j) = ∑ χ, f χ :=
    Fintype.sum_equiv ⟨fun y j => x j ^^ y j, fun y j => x j ^^ y j, fun y => by ext; simp, fun y => by ext; simp⟩ _ _ fun y => rfl
  simp [this]

variable {C} in
/-- `tr(ρ_ideal·ρ)` -/
theorem trace_ideal {E : Errors} {q : ℝ} (like : E.Like q) (prepares : C.Prepares) :
    (C.ideal * C.state E).trace = (∑ χ, (1 - 2 * (q : ℂ)) ^ C.places χ) / 2 ^ n := by
  have entry (x y : Basis n) : C.ideal x y * C.state E y x = (1 / 4) ^ n * (1 - 2 * (q : ℂ)) ^ C.places fun j => x j ^^ y j := by
    rw [ideal_entry, C.state_entry like]
    have phases : exp (I * (π / 8) * ((C.outputs x - C.outputs y : ℤ) : ℂ)) * exp (-(I * (π / 8)) * ((C.phase y - C.phase x : ℤ) : ℂ)) = 1 := by
      rw [← Complex.exp_add, ← turn_sixteen (m := (C.phase x + C.outputs x) - (C.phase y + C.outputs y)) (by have := prepares x; have := prepares y; omega)]
      congr 1; push_cast; ring
    have swap : (fun j => y j ^^ x j) = fun j => x j ^^ y j := by ext; exact Bool.xor_comm _ _
    rw [swap]
    calc _ = ((1 / 2 : ℂ) ^ n * (1 / 2) ^ n) * (exp (I * (π / 8) * ((C.outputs x - C.outputs y : ℤ) : ℂ)) * exp (-(I * (π / 8)) * ((C.phase y - C.phase x : ℤ) : ℂ))) *
          (1 - 2 * (q : ℂ)) ^ C.places fun j => x j ^^ y j := by ring
      _ = _ := by rw [phases, ← mul_pow]; norm_num
  simp only [trace, diag_apply, mul_apply, entry, ← Finset.mul_sum]
  rw [sum_differences fun χ => (1 - 2 * (q : ℂ)) ^ C.places χ]
  have : (1 / 4 : ℂ) ^ n * 2 ^ n = (1 / 2) ^ n := by rw [← mul_pow]; norm_num
  rw [← mul_assoc, this, one_div, inv_pow, inv_mul_eq_div]

/-- How many qubits are measured -/
def measured : ℕ := (Finset.univ.filter fun j => ¬ C.output j).card
/-- Whether no qubit that comes out is another one -/
def Within (χ : Basis n) : Prop := ∀ j, C.output j → χ j = false
instance : DecidablePred C.Within := fun _ => inferInstanceAs (Decidable (∀ _, _))

theorem project_entry (x y : Basis n) : C.project x y = if C.Within (fun j => x j ^^ y j) then (1 / 2) ^ C.measured else 0 := by
  have : ∀ j, (if C.output j then (1 : Matrix Bool Bool ℂ) else projector) (x j) (y j) = if C.output j then (if (x j ^^ y j) = false then 1 else 0) else 1 / 2 := by
    intro j
    cases C.output j <;> cases x j <;> cases y j <;> simp [projector, X]
  simp only [project, tensor, of_apply, this]
  split_ifs with h
  · have : ∀ j, (if C.output j then (if (x j ^^ y j) = false then (1 : ℂ) else 0) else 1 / 2) = if ¬ C.output j then 1 / 2 else 1 := by
      intro j
      by_cases o : C.output j
      · simp only [o, if_true, not_true, if_false]; exact if_pos (h j o)
      · simp [o]
    simp only [this]
    rw [← Finset.prod_filter, Finset.prod_const, measured]
  · unfold Within at h
    push Not at h
    obtain ⟨j, o, hj⟩ := h
    refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
    rw [if_pos o, if_neg hj]

variable {C} in
/-- `1 − p_fail` -/
theorem kept_eq {E : Errors} {q : ℝ} (like : E.Like q) (prepares : C.Prepares) :
    C.kept E = (∑ χ, if C.Within χ then (1 - 2 * (q : ℂ)) ^ C.places χ else 0) / 2 ^ C.measured := by
  have entry (x y : Basis n) : C.project x y * C.state E y x =
      (1 / 2) ^ n * ((1 / 2) ^ C.measured * if C.Within (fun j => x j ^^ y j) then (1 - 2 * (q : ℂ)) ^ C.places fun j => x j ^^ y j else 0) := by
    rw [project_entry, C.state_entry like]
    have swap : (fun j => y j ^^ x j) = fun j => x j ^^ y j := by ext; exact Bool.xor_comm _ _
    rw [swap]
    split_ifs with h
    · have same : C.outputs x = C.outputs y := Finset.sum_congr rfl fun j _ => by
        by_cases o : C.output j
        · have := h j o
          rw [show x j = y j by simpa using this]
        · simp [o]
      have phases : exp (-(I * (π / 8)) * ((C.phase y - C.phase x : ℤ) : ℂ)) = 1 := by
        rw [← turn_sixteen (m := C.phase x - C.phase y) (by have := prepares x; have := prepares y; omega)]
        congr 1; push_cast; ring
      rw [phases]; ring
    · simp
  simp only [kept, trace, diag_apply, mul_apply, entry, ← Finset.mul_sum]
  rw [sum_differences fun χ => if C.Within χ then (1 - 2 * (q : ℂ)) ^ C.places χ else 0]
  have : (1 / 2 : ℂ) ^ n * 2 ^ n = 1 := by rw [← mul_pow]; norm_num
  calc _ = ((1 / 2 : ℂ) ^ n * 2 ^ n) * ((1 / 2) ^ C.measured * ∑ χ, if C.Within χ then (1 - 2 * (q : ℂ)) ^ C.places χ else 0) := by ring
    _ = _ := by rw [this, one_mul, one_div, inv_pow, inv_mul_eq_div]

/-- If the first `k` qubits come out: which results a Z error after this rotation flips, with a bit for each qubit that is measured, and then one for each qubit that comes out -/
def _root_.LogicalQ.Distillation.Rotation.flips (r : Rotation n) (k : ℕ) : ℕ :=
  ((List.finRange n).map fun q => if r.on q then 2 ^ (if q.val < k then n - k + q.val else q.val - k) else 0).sum

/-! ## The error of the output -/

theorem tensor_mul (A B : Fin n → Matrix Bool Bool ℂ) : tensor A * tensor B = tensor fun j => A j * B j := by
  ext x y
  simp only [tensor, mul_apply, of_apply, ← Finset.prod_mul_distrib]
  exact (Fintype.prod_sum fun j b => A j (x j) b * B j b (y j)).symm

theorem project_ideal : C.project * C.ideal = C.ideal := by
  rw [project, ideal, tensor_mul]
  congr 1; ext j a b
  cases C.output j
  · simp only [Bool.false_eq_true, if_false, mul_apply, Fintype.sum_bool, pure_plus]
    cases a <;> simp [projector, X] <;> norm_num
  · simp
theorem ideal_project : C.ideal * C.project = C.ideal := by
  rw [project, ideal, tensor_mul]
  congr 1; ext j a b
  cases C.output j
  · simp only [Bool.false_eq_true, if_false, mul_apply, Fintype.sum_bool, pure_plus]
    cases b <;> simp [projector, X] <;> norm_num
  · simp

/-- `tr(ρ_ideal·ρ_out) = tr(ρ_ideal·ρ)/(1 − p_fail)` -/
theorem error_trace (E : Errors) : C.error E = 1 - (C.ideal * C.state E).trace / C.kept E := by
  have : (C.ideal * C.out E).trace = 1 / C.kept E * (C.ideal * C.state E).trace := by
    rw [out, Matrix.mul_smul, trace_smul, smul_eq_mul, ← Matrix.mul_assoc, ← Matrix.mul_assoc, ideal_project, trace_mul_comm, ← Matrix.mul_assoc, project_ideal]
  rw [error, this]; ring

/-- Of all changes of the state, or of those that change no qubit that comes out, so many are seen by so many rotations: `(how many, m)`. -/
def Counts (within : Bool) (groups : List (ℕ × ℕ)) : Prop :=
  (Finset.univ.filter fun χ => within = true → C.Within χ).val.map C.places = (groups.flatMap fun g => List.replicate g.1 g.2 : List ℕ)
instance (within : Bool) (groups : List (ℕ × ℕ)) : Decidable (C.Counts within groups) := inferInstanceAs (Decidable (_ = _))

private theorem sum_groups (groups : List (ℕ × ℕ)) (x : ℂ) :
    ((groups.flatMap fun g => List.replicate g.1 g.2).map fun m => x ^ m).sum = (groups.map fun g => (g.1 : ℂ) * x ^ g.2).sum := by
  induction groups with
  | nil => rfl
  | cons g l ih => simp [List.flatMap_cons, ih]

variable {C} in
theorem Counts.sum {within : Bool} {groups : List (ℕ × ℕ)} (h : C.Counts within groups) (x : ℂ) :
    (∑ χ, if within = true → C.Within χ then x ^ C.places χ else 0) = (groups.map fun g => (g.1 : ℂ) * x ^ g.2).sum := by
  rw [← Finset.sum_filter, Finset.sum_eq_multiset_sum, show (fun χ => x ^ C.places χ) = (fun m => x ^ m) ∘ C.places from rfl, ← Multiset.map_map]
  have h : Multiset.map C.places _ = _ := h
  rw [h, Multiset.map_coe, Multiset.sum_coe, sum_groups]

variable {C} in
/-- **The error of the output is a quotient of two polynomials**, for all errors that have the effect of a Z error with probability `q`. -/
theorem error_eq {E : Errors} {q : ℝ} (like : E.Like q) (prepares : C.Prepares) {few every : List (ℕ × ℕ)} (first : C.Counts true few) (second : C.Counts false every) :
    C.error E = 1 - ((every.map fun g => (g.1 : ℂ) * (1 - 2 * q) ^ g.2).sum / 2 ^ n) / ((few.map fun g => (g.1 : ℂ) * (1 - 2 * q) ^ g.2).sum / 2 ^ C.measured) := by
  rw [error_trace, trace_ideal like prepares, kept_eq like prepares, ← first.sum, ← second.sum]
  simp
end Protocol

/-! ## The smallest example, and what Lean refuses -/

/-- One rotation by −π/8 makes `|m̃⟩` from `|+⟩`. -/
theorem one_prepares : (⟨[.at [1] true], fun _ => true⟩ : Protocol 1).Prepares := by decide +kernel
/-- The other angle does not. -/
theorem not_prepares : ¬ (⟨[.at [1]], fun _ => true⟩ : Protocol 1).Prepares := by decide +kernel
/-- `p_out = p` for a Z error, without any check -/
theorem one_error (p : ℝ) : (⟨[.at [1] true], fun _ => true⟩ : Protocol 1).error (zErrors p) = p := by
  rw [Protocol.error_eq (zErrors_like p) one_prepares (few := [(1, 0)]) (every := [(1, 0), (1, 1)]) (by decide +kernel) (by decide +kernel),
    show Protocol.measured (⟨[.at [1] true], fun _ => true⟩ : Protocol 1) = 0 from by decide +kernel]
  simp; ring
end LogicalQ.Distillation
