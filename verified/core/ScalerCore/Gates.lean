/-!
# The gate table, proved from the exact unitary matrices (theorem T2)

The fault compiler and the samplers know a Clifford gate `U` only by its action on Pauli operators:
`U P U†` for the generators `P = X₁, Z₁, X₂, Z₂`. The C table with these images,
`QEPG/engine/scaler_gates.h`, is printed from the list `table` below (`ScalerCore/GatesPrint.lean`).
Here every gate also has its unitary matrix, and Lean's kernel checks every row against it.

All matrices are exact: up to a global phase and a factor `√scale`, every Clifford gate on one or two
qubits has Gaussian integers as entries.
-/

namespace ScalerCore.Clifford

/-- The Gaussian integer `re + im·i`. -/
structure GInt where
  re : Int
  im : Int
  deriving DecidableEq, Repr

namespace GInt

instance (n : Nat) : OfNat GInt n := ⟨⟨.ofNat n, .ofNat 0⟩⟩
instance : Add GInt := ⟨fun a b => ⟨a.re + b.re, a.im + b.im⟩⟩
instance : Neg GInt := ⟨fun a => ⟨-a.re, -a.im⟩⟩
instance : Mul GInt := ⟨fun a b => ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩⟩

/-- Complex conjugation. -/
def conj (a : GInt) : GInt := ⟨a.re, -a.im⟩

end GInt

/-- The imaginary unit. -/
def I : GInt := ⟨0, 1⟩

/-- A square matrix, as the list of its rows. -/
abbrev Matrix := List (List GInt)

namespace Matrix

/-- The `d` columns of a matrix, as a list. -/
def columns (d : Nat) : Matrix → List (List GInt)
  | [] => List.replicate d []
  | r :: A => List.zipWith List.cons r (columns d A)

def transpose (A : Matrix) : Matrix := columns A.length A

def dot : List GInt → List GInt → GInt
  | a :: r, b :: c => a * b + dot r c
  | _, _ => 0

def mul (A B : Matrix) : Matrix := A.map fun r => (transpose B).map (dot r)

/-- Conjugate transpose. -/
def dagger (A : Matrix) : Matrix := transpose (A.map (·.map GInt.conj))

def smul (a : GInt) (A : Matrix) : Matrix := A.map (·.map (a * ·))

/-- `B ⊗ A`: the low bit of a row or column number belongs to `A`, the high bit to `B`. -/
def kron (B A : Matrix) : Matrix := B.flatMap fun rb => A.map fun ra => rb.flatMap fun b => ra.map (b * ·)

end Matrix

/-- The one-qubit Pauli matrix with the given X and Z part; both together mean `Y`. -/
def pauli1 : Bool → Bool → Matrix
  | false, false => [[1, 0], [0, 1]]
  | true, false => [[0, 1], [1, 0]]
  | false, true => [[1, 0], [0, -1]]
  | true, true => [[0, -I], [I, 0]]

/-- The Pauli matrix on one or two qubits that the bits of `m` stand for: bit 0 is `X₁`, bit 1 is `Z₁`,
bit 2 is `X₂`, bit 3 is `Z₂`. As in Stim, the first qubit is the low bit of row and column numbers. -/
def pauli (qubits m : Nat) : Matrix :=
  let first := pauli1 (m.testBit 0) (m.testBit 1)
  if qubits = 1 then first else Matrix.kron (pauli1 (m.testBit 2) (m.testBit 3)) first

/-- A unitary gate. `matrix` is `√scale · U` up to a global phase. `image[i]` is `U P U†` for the
`i`-th generator `P = X₁, Z₁, X₂, Z₂`, encoded as in `pauli`, without its sign; bit `i` of `negative`
tells whether the sign is minus. -/
structure Gate where
  name : String
  qubits : Nat
  scale : Nat
  matrix : Matrix
  image : List Nat
  negative : Nat
  deriving DecidableEq, Repr

/-- Stim's 46 unitary gates, in alphabetical order. -/
def table : List Gate := [
  ⟨"CX", 2, 1, [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], [5, 2, 4, 10], 0⟩,
  ⟨"CXSWAP", 2, 1, [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]], [5, 8, 1, 10], 0⟩,
  ⟨"CY", 2, 1, [[1, 0, 0, 0], [0, 0, 0, -I], [0, 0, 1, 0], [0, I, 0, 0]], [13, 2, 6, 10], 0⟩,
  ⟨"CZ", 2, 1, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], [9, 2, 6, 8], 0⟩,
  ⟨"CZSWAP", 2, 1, [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, -1]], [6, 8, 9, 2], 0⟩,
  ⟨"C_NXYZ", 1, 2, [[1, -I], [-1, -I]], [3, 1], 3⟩,
  ⟨"C_NZYX", 1, 2, [[1, -1], [-I, -I]], [2, 3], 3⟩,
  ⟨"C_XNYZ", 1, 2, [[1, I], [1, -I]], [3, 1], 1⟩,
  ⟨"C_XYNZ", 1, 2, [[1, I], [-1, I]], [3, 1], 2⟩,
  ⟨"C_XYZ", 1, 2, [[1, -I], [1, I]], [3, 1], 0⟩,
  ⟨"C_ZNYX", 1, 2, [[1, 1], [-I, I]], [2, 3], 2⟩,
  ⟨"C_ZYNX", 1, 2, [[1, -1], [I, I]], [2, 3], 1⟩,
  ⟨"C_ZYX", 1, 2, [[1, 1], [I, -I]], [2, 3], 0⟩,
  ⟨"H", 1, 2, [[1, 1], [1, -1]], [2, 1], 0⟩,
  ⟨"H_NXY", 1, 1, [[0, 1], [-I, 0]], [3, 2], 3⟩,
  ⟨"H_NXZ", 1, 2, [[-1, 1], [1, 1]], [2, 1], 3⟩,
  ⟨"H_NYZ", 1, 2, [[-1, -I], [I, 1]], [1, 3], 3⟩,
  ⟨"H_XY", 1, 1, [[0, 1], [I, 0]], [3, 2], 2⟩,
  ⟨"H_YZ", 1, 2, [[1, -I], [I, -1]], [1, 3], 1⟩,
  ⟨"I", 1, 1, [[1, 0], [0, 1]], [1, 2], 0⟩,
  ⟨"II", 2, 1, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], [1, 2, 4, 8], 0⟩,
  ⟨"ISWAP", 2, 1, [[1, 0, 0, 0], [0, 0, I, 0], [0, I, 0, 0], [0, 0, 0, 1]], [14, 8, 11, 2], 0⟩,
  ⟨"ISWAP_DAG", 2, 1, [[1, 0, 0, 0], [0, 0, -I, 0], [0, -I, 0, 0], [0, 0, 0, 1]], [14, 8, 11, 2], 5⟩,
  ⟨"S", 1, 1, [[1, 0], [0, I]], [3, 2], 0⟩,
  ⟨"SQRT_X", 1, 2, [[1, -I], [-I, 1]], [1, 3], 2⟩,
  ⟨"SQRT_XX", 2, 2, [[1, 0, 0, -I], [0, 1, -I, 0], [0, -I, 1, 0], [-I, 0, 0, 1]], [1, 7, 4, 13], 10⟩,
  ⟨"SQRT_XX_DAG", 2, 2, [[1, 0, 0, I], [0, 1, I, 0], [0, I, 1, 0], [I, 0, 0, 1]], [1, 7, 4, 13], 0⟩,
  ⟨"SQRT_X_DAG", 1, 2, [[1, I], [I, 1]], [1, 3], 0⟩,
  ⟨"SQRT_Y", 1, 2, [[1, -1], [1, 1]], [2, 1], 1⟩,
  ⟨"SQRT_YY", 2, 2, [[1, 0, 0, I], [0, 1, -I, 0], [0, -I, 1, 0], [I, 0, 0, 1]], [14, 13, 11, 7], 5⟩,
  ⟨"SQRT_YY_DAG", 2, 2, [[1, 0, 0, -I], [0, 1, I, 0], [0, I, 1, 0], [-I, 0, 0, 1]], [14, 13, 11, 7], 10⟩,
  ⟨"SQRT_Y_DAG", 1, 2, [[1, 1], [-1, 1]], [2, 1], 2⟩,
  ⟨"SQRT_ZZ", 2, 1, [[1, 0, 0, 0], [0, I, 0, 0], [0, 0, I, 0], [0, 0, 0, 1]], [11, 2, 14, 8], 0⟩,
  ⟨"SQRT_ZZ_DAG", 2, 1, [[1, 0, 0, 0], [0, -I, 0, 0], [0, 0, -I, 0], [0, 0, 0, 1]], [11, 2, 14, 8], 5⟩,
  ⟨"SWAP", 2, 1, [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], [4, 8, 1, 2], 0⟩,
  ⟨"SWAPCX", 2, 1, [[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]], [4, 10, 5, 2], 0⟩,
  ⟨"S_DAG", 1, 1, [[1, 0], [0, -I]], [3, 2], 1⟩,
  ⟨"X", 1, 1, [[0, 1], [1, 0]], [1, 2], 2⟩,
  ⟨"XCX", 2, 4, [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], [1, 6, 4, 9], 0⟩,
  ⟨"XCY", 2, 4, [[1, 1, -I, I], [1, 1, I, -I], [I, -I, 1, 1], [-I, I, 1, 1]], [1, 14, 5, 9], 0⟩,
  ⟨"XCZ", 2, 1, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], [1, 10, 5, 8], 0⟩,
  ⟨"Y", 1, 1, [[0, -I], [I, 0]], [1, 2], 3⟩,
  ⟨"YCX", 2, 4, [[1, -I, 1, I], [I, 1, -I, 1], [1, I, 1, -I], [-I, 1, I, 1]], [5, 6, 4, 11], 0⟩,
  ⟨"YCY", 2, 4, [[1, -I, -I, 1], [I, 1, -1, -I], [I, -1, 1, -I], [1, I, I, 1]], [13, 14, 7, 11], 0⟩,
  ⟨"YCZ", 2, 1, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -I], [0, 0, I, 0]], [9, 10, 7, 8], 0⟩,
  ⟨"Z", 1, 1, [[1, 0], [0, -1]], [1, 2], 1⟩]

/-- `M M† = scale · 1`: up to the scale the matrix `M` is unitary. -/
abbrev Gate.Unitary (g : Gate) : Prop :=
  g.matrix.mul g.matrix.dagger = .smul ⟨g.scale, 0⟩ (pauli g.qubits 0)

/-- Row `i` of the table is right: `M P M† = ± scale · P'` for generator `P` and its image `P'`. -/
abbrev Gate.RowCorrect (g : Gate) (i : Nat) : Prop :=
  (g.matrix.mul (pauli g.qubits (2 ^ i))).mul g.matrix.dagger =
    .smul ⟨if g.negative.testBit i then -g.scale else g.scale, 0⟩ (pauli g.qubits (g.image.getD i 0))

theorem table_unitary : ∀ g ∈ table, g.Unitary := by decide +kernel

/-- **Theorem T2.** Every row of the gate table is conjugation by the gate's exact unitary matrix. -/
theorem table_correct : ∀ g ∈ table, ∀ i < 2 * g.qubits, g.RowCorrect i := by decide +kernel

end ScalerCore.Clifford
