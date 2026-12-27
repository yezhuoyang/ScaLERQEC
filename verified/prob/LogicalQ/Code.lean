import LogicalQ.Circuit
/-!
# What `⟦n, k, d⟧` means

This page is the part that people review.  `library/Iceberg.lean` proves it for a family, `Certificate.lean` for a code that is written down.
-/
namespace LogicalQ
variable {n k : ℕ}

/-- On how many qubits is `e` not the identity? -/
def Pauli.weight (e : Pauli n) : ℕ := (Finset.univ.filter fun q => e.x q ≠ 0 ∨ e.z q ≠ 0).card

/-- A stabilizer code: checks, and a pair of logical operators for each logical qubit. -/
structure Code (n k : ℕ) where
  S : Fin (n - k) → Pauli n
  X : Fin k → Pauli n
  Z : Fin k → Pauli n

instance : DecidableEq (Code n k) := fun C D =>
  decidable_of_iff ((∀ i, C.S i = D.S i) ∧ (∀ j, C.X j = D.X j) ∧ ∀ j, C.Z j = D.Z j)
    ⟨fun ⟨s, x, z⟩ => by cases C; cases D; congr 1 <;> funext i; exacts [s i, x i, z i], by rintro rfl; simp⟩

/-- A Pauli operator written down in full: `i^a`, the X part, the Z part. -/
def Pauli.of (a : ZMod 4) (x z : List (ZMod 2)) : Pauli n := ⟨a, fun q => x.getD q 0, fun q => z.getD q 0⟩

/-- `C : ⟦n, k, d⟧` -/
structure Code.Is (C : Code n k) (d : ℕ) : Prop where
  size : k ≤ n
  /-- all of them are observables -/
  good : (∀ i, (C.S i).good) ∧ (∀ j, (C.X j).good) ∧ ∀ j, (C.Z j).good
  /-- the checks commute -/
  checks : ∀ i i', (C.S i).comm (C.S i')
  /-- the logical operators commute with the checks … -/
  logical : ∀ i j, (C.S i).comm (C.X j) ∧ (C.S i).comm (C.Z j)
  /-- … and among themselves they are the operators `X_j`, `Z_j` of `k` qubits -/
  pairs : ∀ j j', (C.X j).comm (C.X j') ∧ (C.Z j).comm (C.Z j') ∧ ((C.X j).comm (C.Z j') ↔ j ≠ j')
  /-- no check is a product of others: each one can be violated alone -/
  free : ∀ i, ∃ e : Pauli n, ∀ i', (C.S i').comm e ↔ i' ≠ i
  /-- an error on fewer than `d` qubits that no check sees changes no logical qubit -/
  distance : ∀ e : Pauli n, e.weight < d → (∀ i, (C.S i).comm e) → ∀ j, (C.X j).comm e ∧ (C.Z j).comm e

/-! ## A code that is written down -/

/-- Checks and logical operators as words. -/
structure Sheet (n k : ℕ) where
  S : List (Word n)
  X : List (Word n)
  Z : List (Word n)

/-- The code that a sheet stands for. -/
def Sheet.code (c : Sheet n k) : Code n k where
  S i := (c.S.getD i ⟨0, 0, 0⟩).pauli
  X j := (c.X.getD j ⟨0, 0, 0⟩).pauli
  Z j := (c.Z.getD j ⟨0, 0, 0⟩).pauli

end LogicalQ
