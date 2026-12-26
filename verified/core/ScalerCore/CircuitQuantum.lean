import ScalerCore.Frame

/-!
# Quantum mechanics of stabilizer circuits

What a circuit really does: the operations of `ScalerCore/Circuit.lean` act on state vectors by the matrices of
`ScalerCore/Gates.lean`, and measurements have probabilities given by Born's rule. `ScalerCore/FrameQuantum.lean` proves
that the frame simulation of `ScalerCore/Frame.lean` describes this correctly.

There are no real numbers here, and nothing is approximated. All matrices have Gaussian integers as entries, up to a
factor that does not depend on what happens in the circuit. So the amplitudes are Gaussian integers, and a probability
is the quotient of two integers.
-/

namespace ScalerCore.Clifford

/-! ### Gaussian integers form a commutative ring -/

namespace GInt

@[ext] theorem ext {a b : GInt} (h₁ : a.re = b.re) (h₂ : a.im = b.im) : a = b := by
  cases a; cases b; simp_all

@[simp] theorem add_parts (a b : GInt) : (a + b).re = a.re + b.re ∧ (a + b).im = a.im + b.im := ⟨rfl, rfl⟩
@[simp] theorem mul_parts (a b : GInt) : (a * b).re = a.re * b.re - a.im * b.im ∧ (a * b).im = a.re * b.im + a.im * b.re :=
  ⟨rfl, rfl⟩
@[simp] theorem neg_parts (a : GInt) : (-a).re = -a.re ∧ (-a).im = -a.im := ⟨rfl, rfl⟩
@[simp] theorem zero_parts : (0 : GInt).re = 0 ∧ (0 : GInt).im = 0 := ⟨rfl, rfl⟩
@[simp] theorem one_parts : (1 : GInt).re = 1 ∧ (1 : GInt).im = 0 := ⟨rfl, rfl⟩

/-- With this instance the tactic `grind` proves the identities of commutative rings. -/
instance : Lean.Grind.CommRing GInt :=
  have h₁ (a : GInt) : a + 0 = a := by ext <;> simp
  have h₂ (a b : GInt) : a + b = b + a := by ext <;> simp <;> grind
  have h₃ (a b c : GInt) : a + b + c = a + (b + c) := by ext <;> simp <;> grind
  have h₄ (a b c : GInt) : a * b * c = a * (b * c) := by ext <;> simp <;> grind
  have h₅ (a : GInt) : a * 1 = a := by ext <;> simp
  have h₆ (a b : GInt) : a * b = b * a := by ext <;> simp <;> grind
  have h₇ (a b c : GInt) : a * (b + c) = a * b + a * c := by ext <;> simp <;> grind
  have h₈ (a : GInt) : 0 * a = 0 := by ext <;> simp
  have h₉ (a : GInt) : -a + a = 0 := by ext <;> simp <;> grind
  have h₀ (n : Int) (a : GInt) : ⟨-n, 0⟩ * a = -(⟨n, 0⟩ * a) := by ext <;> simp <;> grind
  { natCast := ⟨fun n => ⟨n, 0⟩⟩
    intCast := ⟨fun n => ⟨n, 0⟩⟩
    nsmul := ⟨fun n a => ⟨n, 0⟩ * a⟩
    zsmul := ⟨fun n a => ⟨n, 0⟩ * a⟩
    npow := ⟨fun a n => n.rec 1 fun _ b => b * a⟩
    sub a b := a + -b
    add_zero := h₁, add_comm := h₂, add_assoc := h₃, mul_assoc := h₄, mul_one := h₅, mul_comm := h₆
    left_distrib := h₇, zero_mul := h₈, neg_add_cancel := h₉
    one_mul a := by rw [h₆, h₅]
    mul_zero a := by rw [h₆, h₈]
    right_distrib a b c := by rw [h₆, h₇, h₆ c, h₆ c]
    pow_zero _ := rfl, pow_succ _ _ := rfl, sub_eq_add_neg _ _ := rfl, neg_zsmul := h₀ }

/-- `|a|²` -/
def normSq (a : GInt) : Int := a.re * a.re + a.im * a.im

theorem normSq_mul (a b : GInt) : (a * b).normSq = a.normSq * b.normSq := by simp [normSq]; grind

end GInt

/-- The sign that belongs to a bit. -/
def sgn (b : Bool) : GInt := if b then -1 else 1

/-! ### States and operators -/

/-- A state vector: the amplitude of every basis state. A basis state gives each qubit a bit. -/
abbrev State := (Nat → Bool) → GInt

/-- The entry in row `i` and column `j`. -/
def Matrix.entry (M : Matrix) (i j : Nat) : GInt := (M.getD i []).getD j 0

/-- The sum over both values of a bit. -/
def sum2 (F : Bool → GInt) : GInt := F false + F true

/-- Apply a 2 × 2 matrix to qubit `q`. -/
def act1 (M : Matrix) (q : Nat) (ψ : State) : State := fun s =>
  sum2 fun c => M.entry (s q).toNat c.toNat * ψ (put s q c)

/-- Apply a 4 × 4 matrix to the qubits `a` and `b`; `a` is the low bit of row and column numbers. -/
def act2 (M : Matrix) (a b : Nat) (ψ : State) : State := fun s =>
  sum2 fun c => sum2 fun d =>
    M.entry ((s a).toNat + 2 * (s b).toNat) (c.toNat + 2 * d.toNat) * ψ (put (put s a c) b d)

/-- Apply a product of Pauli matrices. -/
def Product.act (P : Product) (ψ : State) : State := P.foldr (fun a φ => act1 (pauli1 a.x a.z) a.qubit φ) ψ

/-- `ψ + c Pψ`. For `c = ±1` this is twice the projection on the eigenvalue `c` of `P`; for `c = ∓i` it is
`√2 exp(∓iπ/4 P) ψ`. -/
def Product.mix (P : Product) (c : GInt) (ψ : State) : State := fun s => ψ s + c * P.act ψ s

/-- A reset to the eigenvalue `+1` of a Pauli matrix `P` measures `P` and, if the result is `-1`, applies a Pauli matrix
that anticommutes with `P`. This is the matrix of both steps for the result `(-1)^t`, times 2. -/
def resetMatrix (x z t : Bool) : Matrix :=
  let projector := List.zipWith (List.zipWith (· + ·)) (pauli1 false false) (Matrix.smul (sgn t) (pauli1 x z))
  if t then (pauli1 z (!z)).mul projector else projector

/-! ### What can happen in a circuit -/

/-- One course of events up to some point of a circuit. -/
structure Branch where
  /-- The results so far, counted from the start of the circuit; the places of later results hold 0. -/
  recs : Nat → Bool
  /-- The outputs so far: detector `i` at `i`, observable `j` at `D + j`. -/
  out : Nat → Bool
  /-- The state vector. The square of its length is the probability of these events, times a factor that depends only on
  the operations so far. -/
  state : State

/-- XOR the bit `b` into place `i`. -/
def toggle (s : Nat → Bool) (i : Nat) (b : Bool) : Nat → Bool := fun j => s j ^^ only i b j

/-- Measure `P` (or `-P` if `neg`) as result number `m`; this is the branch in which the result is `v`. -/
def Branch.measure (b : Branch) (m : Nat) (neg : Bool) (P : Product) (v : Bool) : Branch :=
  { b with recs := toggle b.recs m v, state := P.mix (sgn (v ^^ neg)) b.state }

/-- Reset a qubit; the measurement that is part of a reset has the result `t`, which nobody gets to know. -/
def Branch.reset (b : Branch) (a : Factor) (t : Bool) : Branch :=
  { b with state := act1 (resetMatrix a.x a.z t) a.qubit b.state }

/-- What an operation makes of a branch. Measurements and resets split it in two. -/
def Op.act (D : Nat) : Op → Pos → Branch → List Branch
  | .gate1 g q, _, b => [{ b with state := act1 g.matrix q b.state }]
  | .gate2 g q r, _, b => [{ b with state := act2 g.matrix q r b.state }]
  | .spp dag P, _, b => [{ b with state := P.mix (if dag then I else -I) b.state }]
  | .measure neg P, p, b => [b.measure p.recs neg P false, b.measure p.recs neg P true]
  | .reset a, _, b => [b.reset a false, b.reset a true]
  | .pad v, p, b => [{ b with recs := toggle b.recs p.recs v }]
  | .feedback k P, p, b => [{ b with state := if b.recs (p.recs - k) then P.act b.state else b.state }]
  | .detector ks, p, b => [{ b with out := toggle b.out p.dets (lookback p.recs ks b.recs) }]
  | .observable j ks _, p, b => [{ b with out := toggle b.out (D + j) (lookback p.recs ks b.recs) }]
  | .error P, _, b => [{ b with state := P.act b.state }]
  | .flip, p, b => [{ b with recs := toggle b.recs (p.recs - 1) true }]

/-- All courses of events in the circuit `c` that starts at position `p`. -/
def branches (D : Nat) : List Op → Pos → Branch → List Branch
  | [], _, b => [b]
  | op :: c, p, b => (op.act D p b).flatMap (branches D c (op.next p))

/-! ### Probabilities -/

/-- The sum over the basis states of the qubits `0, …, n - 1`. -/
def sumStates : Nat → ((Nat → Bool) → Int) → Int
  | 0, F => F fun _ => false
  | n + 1, F => sumStates n fun s => F (put s n false) + F (put s n true)

/-- The square of the length of a state vector on `n` qubits. -/
def norm (n : Nat) (ψ : State) : Int := sumStates n fun s => (ψ s).normSq

/-- The sum of a function of the results and outputs over all courses of events, weighted with their probabilities (up to
the common factor). -/
def weight (n : Nat) (φ : (Nat → Bool) → (Nat → Bool) → Int) (l : List Branch) : Int :=
  (l.map fun b => φ b.recs b.out * norm n b.state).sum

/-- The expectation value of a function of the results and outputs when the circuit `c` on `n` qubits runs on the state
`ψ`. The probability of an event is the expectation value of the function that is 1 if it happens, and 0 otherwise. -/
def mean (n : Nat) (c : List Op) (ψ : State) (φ : (Nat → Bool) → (Nat → Bool) → Int) : Rat :=
  let l := branches (after c).dets c {} ⟨fun _ => false, fun _ => false, ψ⟩
  weight n φ l / weight n (fun _ _ => 1) l

/-- The state `|0…0⟩` of `n` qubits. -/
def zeros (n : Nat) : State := fun s => if (List.range n).any s then 0 else 1

/-- The circuit makes sense on `n` qubits. An observable that includes Pauli operators is excluded: it stands for a
measurement that does not take place. -/
def Op.physical (n : Nat) : Op → Prop
  | .gate1 g q => g ∈ table ∧ g.qubits = 1 ∧ q < n
  | .gate2 g a b => g ∈ table ∧ g.qubits = 2 ∧ a ≠ b ∧ a < n ∧ b < n
  | .spp _ P | .measure _ P | .feedback _ P | .error P => P.distinct ∧ ∀ a ∈ P, a.qubit < n
  | .reset a => (a.x || a.z) ∧ a.qubit < n
  | .observable _ _ P => P = []
  | .pad _ | .detector _ | .flip => True

instance (n : Nat) (op : Op) : Decidable (op.physical n) := by
  cases op <;> unfold Op.physical <;> infer_instance

end ScalerCore.Clifford
