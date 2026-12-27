import LogicalQ.Term
/-!
# What the specification of a code means

    code Name ⊨ ⟦n, k, d⟧, X̄ = …, Z̄ = …, weight ≤ w, degree ≤ w, CSS ≔ ⟨checks⟩

This page has to be read: each promise has one definition, and `Listed` is the text of a code, part by part as it is written.  `Certificate.lean` has the rules that prove them for a code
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

/-- A promise in the specification of a code -/
inductive Promise
  /-- `⟦n, k⟧`, with X̄ and Z̄ -/
  | size
  | atLeast (d : ℕ)
  | atMost (d : ℕ)
  | weight (w : ℕ)
  | degree (w : ℕ)
  | css
/-- **What each promise means.** -/
def Code.Has (C : Code n k) : Promise → Prop
  | .size => C.Commute ∧ C.Count ∧ C.Logical
  | .atLeast d => C.AtLeast d
  | .atMost d => C.AtMost d
  | .weight w => C.Weight w
  | .degree w => C.Degree w
  | .css => C.CSS

/-! ## A code that is written down -/

/-- Checks and logical operators as words. -/
structure Sheet (n k : ℕ) where
  S : List (Word n)
  X : List (Word n)
  Z : List (Word n)
  T : List (Word n) := []
deriving DecidableEq

/-- The code that a sheet stands for. -/
def Sheet.code (c : Sheet n k) : Code n k where
  S i := (c.S.getD i ⟨0, 0, 0⟩).pauli
  X j := (c.X.getD j ⟨0, 0, 0⟩).pauli
  Z j := (c.Z.getD j ⟨0, 0, 0⟩).pauli
  T := c.T.map Word.pauli

/-- The operators of a code as they are written: the checks, X̄ and Z̄.  A term can be `XZZXI` or `X[0]·Z[3]`. -/
structure Listed where
  S : List Term
  X : List Term
  Z : List Term
namespace Listed
/-- The qubits of a code have no names, only numbers. -/
def ports (n : ℕ) : List (Port n) := [{ name := "", qubits := List.finRange n }]

/-- The operators, multiplied out. -/
def words (c : Listed) (n : ℕ) : List (List (Word n)) := [c.S, c.X, c.Z].map (·.map (·.plain (ports n)))
end Listed
/-- The same for the code of a block in a program. -/
def Rows.words (c : Rows) : List (List (Word c.k)) := [c.S, c.X, c.Z]

/-- The code with these checks, X̄ and Z̄.  `free` are the numbers of `n - k` checks that are independent.  Each of the others is in `T`, so none
is forgotten. -/
def Sheet.of {n : ℕ} (words : List (List (Word n))) (k : ℕ) (free : List ℕ) : Sheet n k :=
  let free := free.take (n - k)
  let checks := words.getD 0 []
  { S := free.map fun i => checks.getD i ⟨0, 0, 0⟩
    X := words.getD 1 []
    Z := words.getD 2 []
    T := (checks.zipIdx.filter fun x => x.2 ∉ free).map (·.1) }

theorem Sheet.of_right {n k : ℕ} {given rows : List (List (Word n))} {free : List ℕ} {c : Sheet n k} (h : given = rows) (e : Sheet.of rows k free = c) :
    (Sheet.of given k free).code = c.code := by rw [h, e]
end LogicalQ
