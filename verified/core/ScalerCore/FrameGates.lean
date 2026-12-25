import ScalerCore.CircuitQuantum

/-!
# The gates move Pauli operators as the frame simulation says

Theorem T2 in the form that `ScalerCore/FrameQuantum.lean` needs: for every gate `U` of the table and every Pauli error
`P`, not only the generators, `U P = u P' U` with the image `P'` that `Gate.conj` computes and a phase `u`. An error is a
product `X^x Z^z` on every qubit; the phase of `Y = iXZ` disappears in `u`. Lean's kernel compares all matrix entries.
-/

namespace ScalerCore.Clifford

/-- The powers of `i`. -/
def phases : List GInt := [1, -1, I, -I]

theorem normSq_phase : ∀ u ∈ phases, u.normSq = 1 := by decide

/-- The gate takes `X^x Z^z` to the Pauli operator that the table gives. -/
abbrev Gate.Moves₁ (g : Gate) : Prop := ∀ x z : Bool, ∃ u ∈ phases, ∀ r c : Bool,
  g.matrix.entry r.toNat (c ^^ x).toNat * sgn (z && c) =
    u * (sgn ((g.conj x z false false).testBit 1 && (r ^^ (g.conj x z false false).testBit 0)) *
      g.matrix.entry (r ^^ (g.conj x z false false).testBit 0).toNat c.toNat)

abbrev Gate.Moves₂ (g : Gate) : Prop := ∀ x₁ z₁ x₂ z₂ : Bool, ∃ u ∈ phases, ∀ r₁ r₂ c₁ c₂ : Bool,
  g.matrix.entry (r₁.toNat + 2 * r₂.toNat) ((c₁ ^^ x₁).toNat + 2 * (c₂ ^^ x₂).toNat) * sgn ((z₁ && c₁) ^^ (z₂ && c₂)) =
    u * (sgn (((g.conj x₁ z₁ x₂ z₂).testBit 1 && (r₁ ^^ (g.conj x₁ z₁ x₂ z₂).testBit 0)) ^^
        ((g.conj x₁ z₁ x₂ z₂).testBit 3 && (r₂ ^^ (g.conj x₁ z₁ x₂ z₂).testBit 2))) *
      g.matrix.entry ((r₁ ^^ (g.conj x₁ z₁ x₂ z₂).testBit 0).toNat + 2 * (r₂ ^^ (g.conj x₁ z₁ x₂ z₂).testBit 2).toNat)
        (c₁.toNat + 2 * c₂.toNat))

theorem table_moves₁ : ∀ g ∈ table, g.qubits = 1 → g.Moves₁ := by decide +kernel
theorem table_moves₂ : ∀ g ∈ table, g.qubits = 2 → g.Moves₂ := by decide +kernel

/-- The gate permutes the Pauli operators, and it keeps their commutation relations. -/
abbrev Gate.Permutes₁ (g : Gate) : Prop := ∀ x z : Bool,
  (∃ x' z' : Bool, (g.conj x' z' false false).testBit 0 = x ∧ (g.conj x' z' false false).testBit 1 = z) ∧
  ∀ x' z' : Bool, ((g.conj x z false false).testBit 0 && (g.conj x' z' false false).testBit 1 ^^
    (g.conj x z false false).testBit 1 && (g.conj x' z' false false).testBit 0) = (x && z' ^^ z && x')

abbrev Gate.Permutes₂ (g : Gate) : Prop := ∀ x₁ z₁ x₂ z₂ : Bool,
  (∃ x₁' z₁' x₂' z₂' : Bool,
    (g.conj x₁' z₁' x₂' z₂').testBit 0 = x₁ ∧ (g.conj x₁' z₁' x₂' z₂').testBit 1 = z₁ ∧
    (g.conj x₁' z₁' x₂' z₂').testBit 2 = x₂ ∧ (g.conj x₁' z₁' x₂' z₂').testBit 3 = z₂) ∧
  ∀ x₁' z₁' x₂' z₂' : Bool,
    ((((g.conj x₁ z₁ x₂ z₂).testBit 0 && (g.conj x₁' z₁' x₂' z₂').testBit 1) ^^
      ((g.conj x₁ z₁ x₂ z₂).testBit 2 && (g.conj x₁' z₁' x₂' z₂').testBit 3)) ^^
     (((g.conj x₁ z₁ x₂ z₂).testBit 1 && (g.conj x₁' z₁' x₂' z₂').testBit 0) ^^
      ((g.conj x₁ z₁ x₂ z₂).testBit 3 && (g.conj x₁' z₁' x₂' z₂').testBit 2))) =
    (((x₁ && z₁') ^^ (x₂ && z₂')) ^^ ((z₁ && x₁') ^^ (z₂ && x₂')))

theorem table_permutes₁ : ∀ g ∈ table, g.qubits = 1 → g.Permutes₁ := by decide +kernel
theorem table_permutes₂ : ∀ g ∈ table, g.qubits = 2 → g.Permutes₂ := by decide +kernel

end ScalerCore.Clifford
