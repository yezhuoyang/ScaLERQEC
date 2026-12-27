import LogicalQ.Circuit
/-!
# What the specification of a code means

    code Name ⊨ ⟦n, k, d⟧, X̄ = …, Z̄ = …, weight ≤ w, degree ≤ w, CSS ≔ ⟨checks⟩

This page is the part that people review: each promise has one definition.  `Certificate.lean` has the rules that prove them for a code
that is written down, and `library` proves them for families.

| Promise | Definitions |
|---|---|
| `⟦n, k⟧` with X̄ and Z̄ | `Code.Commute`, `Code.Count`, `Code.Logical` |
| `distance ≥ d` | `Code.AtLeast` |
| `distance ≤ d` | `Code.AtMost` |
| `⟦n, k, d⟧` | all of these: `Code.Is` |
| `weight ≤ w`, `degree ≤ w`, `CSS` | `Code.Weight`, `Code.Degree`, `Code.CSS` |
-/
namespace LogicalQ
variable {n k : ℕ}

/-- On how many qubits is `e` not the identity? -/
def Pauli.weight (e : Pauli n) : ℕ := (Finset.univ.filter fun q => e.x q ≠ 0 ∨ e.z q ≠ 0).card

/-- A stabilizer code: independent checks, and a pair of logical operators for each logical qubit.  `T` has more checks, which are products
of those in `S`. -/
structure Code (n k : ℕ) where
  S : Fin (n - k) → Pauli n
  X : Fin k → Pauli n
  Z : Fin k → Pauli n
  T : List (Pauli n) := []

instance : DecidableEq (Code n k) := fun C D =>
  decidable_of_iff ((∀ i, C.S i = D.S i) ∧ (∀ j, C.X j = D.X j) ∧ (∀ j, C.Z j = D.Z j) ∧ C.T = D.T)
    ⟨fun ⟨s, x, z, t⟩ => by cases C; cases D; congr 1 <;> first | exact t | (funext i; first | exact s i | exact x i | exact z i), by rintro rfl; simp⟩

/-- A Pauli operator written down in full: `i^a`, the X part, the Z part. -/
def Pauli.of (a : ZMod 4) (x z : List (ZMod 2)) : Pauli n := ⟨a, fun q => x.getD q 0, fun q => z.getD q 0⟩

namespace Code
variable (C : Code n k)

/-- All checks. -/
def every : List (Pauli n) := List.ofFn C.S ++ C.T

/-- The checks are observables, and they commute. -/
def Commute : Prop := (∀ i, (C.S i).good) ∧ ∀ i i', (C.S i).comm (C.S i')

/-- There are `n - k` independent checks: for each one there is an error that only this one sees.  The others are products of these. -/
def Count : Prop := k ≤ n ∧ (∀ i, ∃ e : Pauli n, ∀ i', (C.S i').comm e ↔ i' ≠ i) ∧
  ∀ t ∈ C.T, ∃ l : List (Fin (n - k)), t = (l.map C.S).foldr Pauli.mul .one

/-- X̄ and Z̄ are observables that commute with the checks.  Among themselves they are like X and Z of `k` qubits: only X̄ and Z̄ of the same
number anticommute. -/
def Logical : Prop := (∀ j, (C.X j).good ∧ (C.Z j).good) ∧ (∀ i j, (C.S i).comm (C.X j) ∧ (C.S i).comm (C.Z j)) ∧
  ∀ j j', (C.X j).comm (C.X j') ∧ (C.Z j).comm (C.Z j') ∧ ((C.X j).comm (C.Z j') ↔ j ≠ j')

/-- `distance ≥ d`: an error on fewer than `d` qubits that no check sees changes no logical qubit. -/
def AtLeast (d : ℕ) : Prop := ∀ e : Pauli n, e.weight < d → (∀ i, (C.S i).comm e) → ∀ j, (C.X j).comm e ∧ (C.Z j).comm e

/-- `distance ≤ d`: there is an error on at most `d` qubits that no check sees and that changes a logical qubit. -/
def AtMost (d : ℕ) : Prop := ∃ e : Pauli n, e.weight ≤ d ∧ (∀ i, (C.S i).comm e) ∧ ∃ j, ¬((C.X j).comm e ∧ (C.Z j).comm e)

/-- `weight ≤ w`: every check is on at most `w` qubits. -/
def Weight (w : ℕ) : Prop := ∀ s ∈ C.every, s.weight ≤ w

/-- `degree ≤ w`: every qubit is in at most `w` checks. -/
def Degree (w : ℕ) : Prop := ∀ q : Fin n, C.every.countP (fun s => s.x q ≠ 0 ∨ s.z q ≠ 0) ≤ w

/-- `CSS`: every check has only X or only Z. -/
def CSS : Prop := ∀ s ∈ C.every, s.z = 0 ∨ s.x = 0

/-- `C ⊨ ⟦n, k, d⟧` -/
structure Is (C : Code n k) (d : ℕ) : Prop where
  commute : C.Commute
  count : C.Count
  logical : C.Logical
  lower : C.AtLeast d
  upper : C.AtMost d

end Code

/-! ## A code that is written down -/

/-- Checks and logical operators as words. -/
structure Sheet (n k : ℕ) where
  S : List (Word n)
  X : List (Word n)
  Z : List (Word n)
  T : List (Word n) := []

/-- The code that a sheet stands for. -/
def Sheet.code (c : Sheet n k) : Code n k where
  S i := (c.S.getD i ⟨0, 0, 0⟩).pauli
  X j := (c.X.getD j ⟨0, 0, 0⟩).pauli
  Z j := (c.Z.getD j ⟨0, 0, 0⟩).pauli
  T := c.T.map Word.pauli

end LogicalQ
