import LerProof.Circuit
import ScalerCore.FrameSampler
/-!
# The rate of a circuit is the probability that quantum mechanics gives
-/
namespace LerProof

open ScalerCore.Clifford (Gate Factor Product Pos Frame table GInt I)

/-- The gates of a circuit, as rows of the table with their unitary matrices. -/
def hadamard : Gate := ⟨"H", 1, 2, [[1, 1], [1, -1]], [2, 1], 0⟩
def phase : Gate := ⟨"S", 1, 1, [[1, 0], [0, I]], [3, 2], 0⟩
def cx : Gate := ⟨"CX", 2, 1, [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], [5, 2, 4, 10], 0⟩
def cz : Gate := ⟨"CZ", 2, 1, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], [9, 2, 6, 8], 0⟩

theorem all_in_table : hadamard ∈ table ∧ phase ∈ table ∧ cx ∈ table ∧ cz ∈ table := by decide +kernel

/-- An operation without its noise, for quantum mechanics. -/
def Op.exact : Op → Option ScalerCore.Clifford.Op
  | .H q => some (.gate1 hadamard q)
  | .S q => some (.gate1 phase q)
  | .CX a b => some (.gate2 cx a b)
  | .CZ a b => some (.gate2 cz a b)
  | .R q => some (.reset ⟨q, false, true⟩)
  | .M q _ => some (.measure false [⟨q, false, true⟩])
  | .noise _ => none

/-- A fault: the Pauli errors, and the inverted result. -/
def Fault.exact (a : Fault) : List ScalerCore.Clifford.Op :=
  a.x.map (fun q => .error [⟨q, true, false⟩]) ++ a.z.map (fun q => .error [⟨q, false, true⟩]) ++ a.m.map fun _ => .flip

/-- The same difference in both languages. -/
structure Same (s : PauliFrame) (f : Frame) : Prop where
  x : s.x = f.x
  z : s.z = f.z
  m : s.m = f.recs

/-- **The frame rule of a circuit is the one that is proved from Born's rule.** -/
theorem spread_exact {D : Nat} {p : Pos} {op : Op} {o : ScalerCore.Clifford.Op} (h : op.exact = some o) {s : PauliFrame}
    {f : Frame} (same : Same s f) (two : ∀ a b, op = .CX a b ∨ op = .CZ a b → a ≠ b) (next : ∀ q i, op = .M q i → i = p.recs) :
    Same (op.spread s) (ScalerCore.Clifford.step D o p f) := by
  obtain ⟨sx, sz, sm⟩ := s
  obtain ⟨fx, fz, fm, fo⟩ := f
  obtain ⟨rfl, rfl, rfl⟩ := same
  cases op with
  | noise l => simp [Op.exact] at h
  | H q =>
    cases h
    constructor <;> funext i <;> simp only [Op.spread, ScalerCore.Clifford.step, ScalerCore.Clifford.put] <;>
      split <;> cases sx q <;> cases sz q <;> rfl
  | S q =>
    cases h
    constructor <;> funext i <;> simp only [Op.spread, ScalerCore.Clifford.step, ScalerCore.Clifford.put]
    · split
      · next e => subst e; cases sx i <;> cases sz i <;> rfl
      · rfl
    · split
      · next e => subst e; cases sx i <;> cases sz i <;> rfl
      · rfl
  | CX a b =>
    cases h
    have := two a b (.inl rfl)
    constructor <;> funext i <;> simp only [Op.spread, ScalerCore.Clifford.step, ScalerCore.Clifford.put]
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
  | CZ a b =>
    cases h
    have := two a b (.inr rfl)
    constructor <;> funext i <;> simp only [Op.spread, ScalerCore.Clifford.step, ScalerCore.Clifford.put]
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
  | R q =>
    cases h
    constructor <;> rfl
  | M q i =>
    cases h
    obtain rfl := next q i rfl
    constructor <;> funext j <;> simp only [Op.spread, ScalerCore.Clifford.step]
    · simp
    · simp
    · by_cases e : j = p.recs <;> simp [e, ScalerCore.Clifford.Product.anti]

end LerProof
