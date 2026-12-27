import LogicalQ.Gates
import Mathlib.Analysis.Complex.Norm
import Mathlib.LinearAlgebra.Matrix.Notation
/-!
# Every gate is its usual matrix, up to a phase

The list is at the end.  Before it: how a matrix acts on a qubit (`on`, `on₂`), what `Is` means, and tools for the proofs.
-/
namespace LogicalQ.Circuit
open Complex
variable {n : ℕ}

/-! ## What the list says -/

def row (b : ZMod 2) : Fin 2 := if b = 0 then 0 else 1
/-- The matrix `M` on qubit `q` -/
def on (q : Fin n) (M : Matrix (Fin 2) (Fin 2) ℂ) : Oper n where
  toFun ψ r := M (row (r q)) 0 * ψ (Function.update r q 0) + M (row (r q)) 1 * ψ (Function.update r q 1)
  map_add' _ _ := by ext; simp; ring
  map_smul' _ _ := by ext; simp; ring

def row₂ (a b : ZMod 2) : Fin 4 := if a = 0 then (if b = 0 then 0 else 1) else if b = 0 then 2 else 3
/-- The matrix `M` on the qubits `a` and `b`; its rows and columns are 00, 01, 10, 11, with the bit of `a` first -/
def on₂ (a b : Fin n) (M : Matrix (Fin 4) (Fin 4) ℂ) : Oper n where
  toFun ψ r :=
    M (row₂ (r a) (r b)) 0 * ψ (Function.update (Function.update r a 0) b 0) +
    M (row₂ (r a) (r b)) 1 * ψ (Function.update (Function.update r a 0) b 1) +
    M (row₂ (r a) (r b)) 2 * ψ (Function.update (Function.update r a 1) b 0) +
    M (row₂ (r a) (r b)) 3 * ψ (Function.update (Function.update r a 1) b 1)
  map_add' _ _ := by ext; simp; ring
  map_smul' _ _ := by ext; simp; ring

/-- The circuit is the gate `U`, up to a phase: it always ends, adds no result, and does `phase • U`. -/
def Is (c : Circuit n) (U : Oper n) : Prop := ∃ phase : ℂ, ‖phase‖ = 1 ∧ ∀ s t K, Run c.prog s t K ↔ t = s ∧ K = phase • U

/-! ## Tools -/

/-- `1/√2` -/
noncomputable def r2 : ℂ := ((Real.sqrt 2 : ℝ) : ℂ)⁻¹
theorem r2_sq : r2 * r2 = 1 / 2 := by
  rw [r2, ← mul_inv, ← ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
/-- `(±1 ± i)/√2` is a phase. -/
theorem phase_norm {z : ℂ} (h : normSq z = 2) : ‖r2 * z‖ = 1 := by
  have k : normSq (r2 * z) = 1 := by
    rw [normSq_mul, h, r2, normSq_inv, normSq_ofReal, Real.mul_self_sqrt (by norm_num)]; norm_num
  rw [norm_def, k, Real.sqrt_one]

theorem one_norm : ‖(1 : ℂ)‖ = 1 := by simp [norm_def]

/-- What `rot p` does -/
noncomputable def turn (p : Word n) : Oper n := r2 • (1 - I • p.pauli.op)
theorem turn_apply (p : Word n) (ψ : State n) (r) : turn p ψ r = r2 * (ψ r - I * p.pauli.op ψ r) := rfl

theorem Is.rot (p : Word n) : (rot p).Is (turn p) :=
  ⟨1, one_norm, fun s t K => ⟨by rintro ⟨⟩; exact ⟨rfl, by rw [one_smul]; rfl⟩, by rintro ⟨rfl, rfl⟩; rw [one_smul]; exact .rot⟩⟩
theorem Is.seq {c d : Circuit n} {U V : Oper n} : c.Is U → d.Is V → (c ;; d).Is (V * U) := by
  rintro ⟨x, hx, h⟩ ⟨y, hy, k⟩
  refine ⟨y * x, by rw [Complex.norm_mul, hx, hy, one_mul], fun s t K => ⟨?_, ?_⟩⟩
  · intro r; cases r with | seq r q =>
    obtain ⟨rfl, rfl⟩ := (h _ _ _).1 r; obtain ⟨rfl, rfl⟩ := (k _ _ _).1 q
    exact ⟨rfl, by simp [smul_smul, mul_comm]⟩
  · rintro ⟨rfl, rfl⟩
    have := Run.seq ((h t t _).2 ⟨rfl, rfl⟩) ((k t t _).2 ⟨rfl, rfl⟩)
    simpa [mul_smul_comm, smul_mul_assoc, smul_smul, mul_comm] using this
theorem Is.of {c : Circuit n} {U V : Oper n} (h : c.Is U) (z : ℂ) (hz : ‖z‖ = 1) (e : U = z • V) : c.Is V := by
  obtain ⟨x, hx, h⟩ := h
  exact ⟨x * z, by rw [Complex.norm_mul, hx, hz, one_mul], fun s t K => by rw [h, e, smul_smul]⟩

theorem bits_twoPow (q : ℕ) (h : q < n) : bits (.twoPow n q) = Pi.single ⟨q, h⟩ 1 := by
  funext i; simp only [bits, BitVec.toNat_twoPow, Nat.testBit_mod_two_pow, i.isLt, decide_true, Bool.true_and, Nat.testBit_two_pow,
    Pi.single_apply, Fin.ext_iff]
  by_cases e : q = i <;> simp [e, eq_comm]
theorem bits_zero : bits (0#n) = 0 := by funext i; simp [bits]
theorem X_apply (q : ℕ) (h : q < n) (ψ : State n) (r) : (Word.X q h).pauli.op ψ r = ψ (r + Pi.single ⟨q, h⟩ 1) := by
  simp [Word.X, Word.pauli, Pauli.op, bits_twoPow q h, bits_zero, sign]
theorem Z_apply (q : ℕ) (h : q < n) (ψ : State n) (r) : (Word.Z q h).pauli.op ψ r = sign (r ⟨q, h⟩) * ψ r := by
  simp [Word.Z, Word.pauli, Pauli.op, bits_twoPow q h, bits_zero]
theorem Y_apply (q : ℕ) (h : q < n) (ψ : State n) (r) :
    (Word.Y q h).pauli.op ψ r = I * (sign (r ⟨q, h⟩ + 1) * ψ (r + Pi.single ⟨q, h⟩ 1)) := by
  simp [Word.Y, Word.pauli, Pauli.op, bits_twoPow q h, show (1 : ZMod 4).val = 1 from rfl, mul_assoc]
theorem neg_apply (p : Word n) (ψ : State n) (r) : p.neg.pauli.op ψ r = -p.pauli.op ψ r := by rw [Word.pauli_neg, op_neg]; rfl
theorem mul_apply (p q : Word n) (ψ : State n) (r) : (p.mul q).pauli.op ψ r = p.pauli.op (q.pauli.op ψ) r := by
  rw [Word.pauli_mul, op_mul]; rfl

theorem bit (b : ZMod 2) : b = 0 ∨ b = 1 := by revert b; decide
theorem same {r : Fin n → ZMod 2} {q b} (h : r q = b) : Function.update r q b = r := by rw [← h, Function.update_eq_self]
theorem other {r : Fin n → ZMod 2} {q b} (h : r q + 1 = b) : Function.update r q b = r + Pi.single q 1 := by
  funext i; by_cases e : i = q
  · subst e; simp [h]
  · simp [e]
theorem back_again (r : Fin n → ZMod 2) (q) : r + Pi.single q 1 + Pi.single q 1 = r := by
  rw [add_assoc, ← Pi.single_add, show (1 : ZMod 2) + 1 = 0 from rfl, Pi.single_zero, add_zero]
theorem sign_zero : sign 0 = 1 := rfl
theorem sign_one : sign 1 = -1 := by simp [sign]
theorem row_zero : row 0 = 0 := rfl
theorem row_one : row 1 = 1 := rfl

theorem one_one : (1 : ZMod 2) + 1 = 0 := rfl
theorem apart {a b : Fin n} (h : a ≠ b) (r : Fin n → ZMod 2) (x y) :
    Function.update (Function.update r a x) b y =
      r + (if r a = x then 0 else Pi.single a 1) + if r b = y then 0 else Pi.single b 1 := by
  have key : ∀ u v : ZMod 2, u ≠ v → v = u + 1 := by decide
  funext i
  by_cases ia : i = a
  · subst ia; by_cases e : r i = x <;> by_cases f : r b = y <;> simp [h, e, f] <;> exact key _ _ e
  · by_cases ib : i = b
    · subst ib; by_cases e : r a = x <;> by_cases f : r i = y <;> simp [ia, e, f] <;> exact key _ _ f
    · by_cases e : r a = x <;> by_cases f : r b = y <;> simp [ia, ib, e, f]
theorem swap_back (r : Fin n → ZMod 2) (a b) : r + Pi.single b 1 + Pi.single a 1 + Pi.single b 1 = r + Pi.single a 1 := by
  rw [add_right_comm, back_again]

/-- Both sides are compared for each value of the qubit. -/
macro "compare" q:term : tactic => `(tactic| (
  refine LinearMap.ext fun ψ => funext fun r => ?_
  have h2 := r2_sq; have hI := I_mul_I
  rcases bit (r $q) with e | e <;>
  · simp [on, turn_apply, X_apply, Y_apply, Z_apply, neg_apply, e, same e, other (b := 0) (r := r) (q := $q), other (b := 1) (r := r) (q := $q),
      sign_zero, sign_one, row_zero, row_one, back_again, one_one]
    try grind))
macro "compare₂" a:term:max b:term:max h:term:max : tactic => `(tactic| (
  refine LinearMap.ext fun ψ => funext fun r => ?_
  have h2 := r2_sq; have hI := I_mul_I; have ab := $h; have ba := Ne.symm ab
  rcases bit (r $a) with e | e <;> rcases bit (r $b) with f | f <;>
  · simp [on₂, turn_apply, X_apply, Y_apply, Z_apply, neg_apply, mul_apply, e, f, apart ab, apart ba, ab, ba,
      sign_zero, sign_one, row₂, back_again, swap_back, one_one]
    try first | grind | rw [add_right_comm]))

/-! ## The list -/

section One
variable (q : ℕ) (h : q < n)
theorem X_is : (pauli (.X q h)).Is (on ⟨q, h⟩ !![0, 1; 1, 0]) :=
  Is.of ((Is.rot _).seq (Is.rot _)) (-I) (by simp) (by compare (⟨q, h⟩ : Fin n))
theorem Y_is : (pauli (.Y q h)).Is (on ⟨q, h⟩ !![0, -I; I, 0]) :=
  Is.of ((Is.rot _).seq (Is.rot _)) (-I) (by simp) (by compare (⟨q, h⟩ : Fin n))
theorem Z_is : (pauli (.Z q h)).Is (on ⟨q, h⟩ !![1, 0; 0, -1]) :=
  Is.of ((Is.rot _).seq (Is.rot _)) (-I) (by simp) (by compare (⟨q, h⟩ : Fin n))
theorem S_is : (S q h).Is (on ⟨q, h⟩ !![1, 0; 0, I]) :=
  Is.of (Is.rot _) (r2 * (1 - I)) (phase_norm (by simp [normSq_apply]; norm_num)) (by compare (⟨q, h⟩ : Fin n))
theorem S_DAG_is : (S_DAG q h).Is (on ⟨q, h⟩ !![1, 0; 0, -I]) :=
  Is.of (Is.rot _) (r2 * (1 + I)) (phase_norm (by simp [normSq_apply]; norm_num)) (by compare (⟨q, h⟩ : Fin n))
theorem H_is : (H q h).Is (on ⟨q, h⟩ (r2 • !![1, 1; 1, -1])) :=
  Is.of ((Is.rot _).seq ((Is.rot _).seq (Is.rot _))) (-I) (by simp) (by compare (⟨q, h⟩ : Fin n))
theorem SQRT_X_is : (SQRT_X q h).Is (on ⟨q, h⟩ ((1 / 2 : ℂ) • !![1 + I, 1 - I; 1 - I, 1 + I])) :=
  Is.of (Is.rot _) (r2 * (1 - I)) (phase_norm (by simp [normSq_apply]; norm_num)) (by compare (⟨q, h⟩ : Fin n))
theorem SQRT_X_DAG_is : (SQRT_X_DAG q h).Is (on ⟨q, h⟩ ((1 / 2 : ℂ) • !![1 - I, 1 + I; 1 + I, 1 - I])) :=
  Is.of (Is.rot _) (r2 * (1 + I)) (phase_norm (by simp [normSq_apply]; norm_num)) (by compare (⟨q, h⟩ : Fin n))
theorem SQRT_Y_is : (SQRT_Y q h).Is (on ⟨q, h⟩ ((1 / 2 : ℂ) • !![1 + I, -1 - I; 1 + I, 1 + I])) :=
  Is.of (Is.rot _) (r2 * (1 - I)) (phase_norm (by simp [normSq_apply]; norm_num)) (by compare (⟨q, h⟩ : Fin n))
theorem SQRT_Y_DAG_is : (SQRT_Y_DAG q h).Is (on ⟨q, h⟩ ((1 / 2 : ℂ) • !![1 - I, 1 - I; -1 + I, 1 - I])) :=
  Is.of (Is.rot _) (r2 * (1 + I)) (phase_norm (by simp [normSq_apply]; norm_num)) (by compare (⟨q, h⟩ : Fin n))
theorem C_XYZ_is : (C_XYZ q h).Is (on ⟨q, h⟩ ((1 / 2 : ℂ) • !![1 - I, -1 - I; 1 - I, 1 + I])) :=
  Is.of ((Is.rot _).seq (Is.rot _)) 1 one_norm (by compare (⟨q, h⟩ : Fin n))
theorem C_ZYX_is : (C_ZYX q h).Is (on ⟨q, h⟩ ((1 / 2 : ℂ) • !![1 + I, 1 + I; -1 + I, 1 - I])) :=
  Is.of ((Is.rot _).seq (Is.rot _)) 1 one_norm (by compare (⟨q, h⟩ : Fin n))
end One

section Two
variable (a b : ℕ) (ha : a < n) (hb : b < n) (h : (⟨a, ha⟩ : Fin n) ≠ ⟨b, hb⟩)
include h
theorem CX_is : (CX a b ha hb).Is (on₂ ⟨a, ha⟩ ⟨b, hb⟩ !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 0, 1; 0, 0, 1, 0]) :=
  Is.of ((Is.rot _).seq ((Is.rot _).seq (Is.rot _))) (r2 * (1 - I)) (phase_norm (by simp [normSq_apply]; norm_num))
    (by compare₂ (⟨a, ha⟩ : Fin n) (⟨b, hb⟩ : Fin n) h)
theorem CY_is : (CY a b ha hb).Is (on₂ ⟨a, ha⟩ ⟨b, hb⟩ !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 0, -I; 0, 0, I, 0]) :=
  Is.of ((Is.rot _).seq ((Is.rot _).seq (Is.rot _))) (r2 * (1 - I)) (phase_norm (by simp [normSq_apply]; norm_num))
    (by compare₂ (⟨a, ha⟩ : Fin n) (⟨b, hb⟩ : Fin n) h)
theorem CZ_is : (CZ a b ha hb).Is (on₂ ⟨a, ha⟩ ⟨b, hb⟩ !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 1, 0; 0, 0, 0, -1]) :=
  Is.of ((Is.rot _).seq ((Is.rot _).seq (Is.rot _))) (r2 * (1 - I)) (phase_norm (by simp [normSq_apply]; norm_num))
    (by compare₂ (⟨a, ha⟩ : Fin n) (⟨b, hb⟩ : Fin n) h)
theorem SWAP_is : (SWAP a b ha hb).Is (on₂ ⟨a, ha⟩ ⟨b, hb⟩ !![1, 0, 0, 0; 0, 0, 1, 0; 0, 1, 0, 0; 0, 0, 0, 1]) :=
  Is.of ((CX_is a b ha hb h).seq ((CX_is b a hb ha h.symm).seq (CX_is a b ha hb h))) 1 one_norm
    (by compare₂ (⟨a, ha⟩ : Fin n) (⟨b, hb⟩ : Fin n) h)
end Two

/-! ## Commands that use a result -/

/-- `fix e p` is the operator `p` (up to a phase) if `e` holds, else nothing. -/
theorem fix_is (e : Cond) {p : Word n} (g : p.good = true) (s t K) :
    Run (fix e p).prog s t K ↔ t = s ∧ K = if e.at s then -I • p.pauli.op else 1 := by
  have sq := op_good ((Word.pauli_good p).trans g)
  obtain ⟨x, -, h⟩ := (Is.rot p).seq (Is.rot p)
  have half : ∀ t K, Run (rot p ;; rot p).prog s t K ↔ t = s ∧ K = -I • p.pauli.op := by
    have e : turn p * turn p = -I • p.pauli.op := by
      have : turn p * turn p = (r2 * r2) • ((1 - I • p.pauli.op) * (1 - I • p.pauli.op)) := by
        simp [turn, smul_smul]
      rw [this, r2_sq, sub_mul, mul_sub, mul_sub, one_mul, mul_one, one_mul, smul_mul_smul_comm, sq, I_mul_I]; module
    intro t K; constructor
    · rintro (_ | _ | _ | ⟨⟨⟩, ⟨⟩⟩); exact ⟨rfl, e⟩
    · rintro ⟨rfl, rfl⟩; rw [← e]; exact .seq .rot .rot
  constructor
  · intro r; cases r with
    | yes c r => cases r with | seq r q => cases q; rw [if_pos c, one_mul]; exact (half _ _).1 r
    | no c r => cases r with | seq r q => cases q; cases r; simp [c]
  · rintro ⟨rfl, rfl⟩
    cases c : e.at t
    · have := Run.no (c := .seq (rot p ;; rot p).prog (pad 0)) c (Run.seq (Run.skip (n := n)) .skip); simpa using this
    · have := Run.yes (d := .seq (.skip : Prog n) (pad 0)) c (Run.seq ((half _ _).2 ⟨rfl, rfl⟩) .skip)
      rw [one_mul] at this; exact this

/-- `prepare q` measures `q` and leaves it in the state 0: it does `|0⟩⟨v|` (up to a phase), where `v` is the result. -/
theorem prepare_is (q : ℕ) (h : q < n) (s t K) : Run (prepare q h).prog s t K ↔
    ∃ v : Bool, t = v :: s ∧ K = if v then -I • on ⟨q, h⟩ !![0, 1; 0, 0] else on ⟨q, h⟩ !![1, 0; 0, 0] := by
  have g : (Word.X q h : Word n).good = true := by
    rw [← Word.pauli_good, Pauli.good, decide_eq_true_iff]
    simp [Word.X, Word.pauli, Pauli.mul, Pauli.one, bits_zero, twice]
    exact funext fun _ => CharTwo.add_self_eq_zero _
  have no : (2 : ℂ)⁻¹ • (1 + (1 : ℂ) • (Word.Z q h : Word n).pauli.op) = on ⟨q, h⟩ !![1, 0; 0, 0] := by
    refine LinearMap.ext fun ψ => funext fun r => ?_
    change (2 : ℂ)⁻¹ * (ψ r + 1 * (Word.Z q h).pauli.op ψ r) = _
    rcases bit (r ⟨q, h⟩) with e | e <;> simp [on, Z_apply, e, same e, sign_zero, sign_one, row_zero, row_one]; ring
  have yes : (-I • (Word.X q h : Word n).pauli.op) * ((2 : ℂ)⁻¹ • (1 + (-1 : ℂ) • (Word.Z q h : Word n).pauli.op)) =
      -I • on ⟨q, h⟩ !![0, 1; 0, 0] := by
    refine LinearMap.ext fun ψ => funext fun r => ?_
    change -I * ((Word.X q h).pauli.op (fun r => (2 : ℂ)⁻¹ * (ψ r + -1 * (Word.Z q h).pauli.op ψ r)) r) = -I * _
    rcases bit (r ⟨q, h⟩) with e | e <;>
      simp [on, X_apply, Z_apply, e, other (b := 1) (r := r) (q := ⟨q, h⟩), one_one, sign_zero, sign_one, row_zero, row_one]
    ring
  constructor
  · intro r; cases r with | seq r k => cases r with | meas v =>
    obtain ⟨rfl, rfl⟩ := (fix_is _ g _ _ _).1 k
    refine ⟨v, rfl, ?_⟩
    cases v
    · simpa [Cond.at] using no
    · simpa [Cond.at] using yes
  · rintro ⟨v, rfl, rfl⟩
    have := Run.seq (Run.meas (p := (Word.Z q h).pauli) (s := s) v) ((fix_is (.back 0) g (v :: s) _ _).2 ⟨rfl, rfl⟩)
    cases v
    · rw [← no]; simpa [Cond.at] using this
    · rw [← yes]; simpa [Cond.at] using this
end LogicalQ.Circuit
