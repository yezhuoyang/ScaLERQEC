import LogicalQ.DecisionMean
/-!
# Syndrome measurement with cat states, with as many rounds as the results ask for (arXiv:2208.05601)

The Steane code, distance 3.  In a round each of the six checks is measured with four qubits in a cat state, which are new each time.  The noise is that of the paper: `CatGates(p, data)`, and `CatGatesTo1(p, data)` for `p = 1`.  Everything here is for both, and the kernel checks both.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test)

/-! ## The noise -/
/-- For p ≤ 3/4: `depolarize` is not defined for more. -/
def gates : Model where
  name := "CatGates"
  parameters := [(["p"], .number), (["data"], .set)]
  promises := [(.range (.name "p") (.div (.num 3 0) (.num 4 0))), .independent, .local, (.each (.name "p")), .pauli, (.ideal ["p"])]
  lets := []
  rules := [
    ⟨.op [.all .gate₁], [], none, [⟨.depolarize (.name "p"), .after, ""⟩]⟩,
    ⟨.op [.all .gate₂], ["a", "b"], (some (.mem [(.name "b")] "data")), [⟨.depolarize₂ (.name "p"), .after, ""⟩]⟩,
    ⟨.op [.all .gate₂], [], none, []⟩,
    ⟨.op [.all .measure], [], none, [⟨.wrong (.name "p"), .there, ""⟩]⟩,
    ⟨.op [.all .reset], [], none, []⟩]
#guard gates.text = [
  "CatGates (p : ℝ, data : Set 𝒬)",
  "p ≤ 3/4",
  "independent",
  "local",
  "each ≤ p",
  "Pauli",
  "ideal if p = 0",
  "gate₁ ↦ depolarize(p) after",
  "gate₂(a, b) if b ∈ data ↦ depolarize₂(p) after",
  "gate₂ ↦ nothing",
  "measure ↦ flip_result(p)",
  "reset ↦ nothing"]
/-- The same noise with a probability for each error, for p ≤ 1 -/
def gatesTo1 : Model where
  name := "CatGatesTo1"
  parameters := [(["p"], .number), (["data"], .set)]
  promises := [(.range (.name "p") (.num 1 0)), .independent, .local, (.each (.name "p")), .pauli, (.ideal ["p"])]
  lets := []
  rules := [
    ⟨.op [.all .gate₁], [], none, [⟨.choice [([(.X, "")], (.div (.name "p") (.num 3 0))), ([(.Y, "")], (.div (.name "p") (.num 3 0))), ([(.Z, "")], (.div (.name "p") (.num 3 0)))] none, .after, ""⟩]⟩,
    ⟨.op [.all .gate₂], ["a", "b"], (some (.mem [(.name "b")] "data")), [⟨.choice [] (some (.div (.name "p") (.num 15 0))), .after, ""⟩]⟩,
    ⟨.op [.all .gate₂], [], none, []⟩,
    ⟨.op [.all .measure], [], none, [⟨.wrong (.name "p"), .there, ""⟩]⟩,
    ⟨.op [.all .reset], [], none, []⟩]
#guard gatesTo1.text = [
  "CatGatesTo1 (p : ℝ, data : Set 𝒬)",
  "p ≤ 1",
  "independent",
  "local",
  "each ≤ p",
  "Pauli",
  "ideal if p = 0",
  "gate₁ ↦ {X : p/3, Y : p/3, Z : p/3} after",
  "gate₂(a, b) if b ∈ data ↦ {others : p/15} after",
  "gate₂ ↦ nothing",
  "measure ↦ flip_result(p)",
  "reset ↦ nothing"]

/-- A model, and what stands behind a gate on one qubit and behind one on two -/
structure Cat where
  model : Model
  one : Instruction
  two : Instruction
def usual : Cat := ⟨gates, .DEPOLARIZE1 (.name "p"), .DEPOLARIZE2 (.name "p")⟩
def upTo1 : Cat := ⟨gatesTo1, .PAULI_CHANNEL_1 (.replicate 3 (.div (.name "p") (.num 3 0))), .PAULI_CHANNEL_2 (.replicate 15 (.div (.name "p") (.num 15 0)))⟩
def both : List Cat := [usual, upTo1]
def data : Data := ⟨[("data", (List.range 7).map ([·]))], []⟩

/-! ## A round beside its noise -/
/-- The place of check `i` in a round: the Z checks are measured first. -/
def place (i : ℕ) : ℕ := [4, 3, 5, 1, 0, 2].getD i 0
/-- A round has 24 results, and these four give each check. -/
def roundReads : ℕ × List (List ℕ) := (24, (List.range 6).map fun i => (List.range 4).map fun j => 4 * place i + j)
def check (N : Cat) (g : Gate) (a : ℕ) (q : List ℕ) : List Noisy :=
  let on := (List.range 4).map fun j => [a + j]
  let pairs := (List.range 4).map fun j => [a + j, q.getD j 0]
  [.line (.op .R [[a]]), .line (.op .RX [[a + 1], [a + 2], [a + 3]]), .line (.op .CX [[a + 1, a]]), .line (.op .CX [[a + 2, a]]), .line (.op .CX [[a + 3, a]]),
    .line (.op .H on), .noise N.one on, .line (.op g pairs), .noise N.two pairs, .reads (some (.name "p")) .MX on []]
def round (N : Cat) (r : ℕ) : List Noisy := let a := 7 + 24 * r
  check N .CZ a [0, 1, 3, 5] ++ check N .CZ (a + 4) [1, 2, 3, 4] ++ check N .CZ (a + 8) [3, 4, 5, 6] ++ check N .CX (a + 12) [0, 1, 3, 5] ++ check N .CX (a + 16) [1, 2, 3, 4] ++ check N .CX (a + 20) [3, 4, 5, 6]

def r₀ (N : Cat) : Straight := .of (round N 0) 1 rfl
def r₁ (N : Cat) : Straight := .of (round N 1) 1 rfl
def r₂ (N : Cat) : Straight := .of (round N 2) 1 rfl
def r₃ (N : Cat) : Straight := .of (round N 3) 1 rfl

/-- The results that a check is the sum of, for the first `k` rounds.  The results 0 to 5 are what the checks are before. -/
def bits (k : ℕ) : List (List ℕ) := (List.range k).flatMap fun r => (List.range 6).map fun i => (List.range 4).map fun j => 6 + 24 * r + 4 * place i + j
def asked (k : ℕ) : Asked := { bits := bits k, parts := [], event := .unequal 0 }
def same (r q : ℕ) : List Factors.Test := (List.range 6).map fun i => .not (.bit [6 * r + i, 6 * q + i])
def differs (r q : ℕ) : Factors.Test := .not (Conditions.every (same r q))
def nonzero (r : ℕ) : Factors.Test := .not (Conditions.every ((List.range 6).map fun i => .not (.bit [6 * r + i])))

def nothing : Straight := { is := rfl }
def strong (N : Cat) : Plan := .decide ((r₀ N).then (r₁ N)) [differs 0 1] (.ends (r₂ N)) (.ends nothing)
def shor (N : Cat) : Plan := .decide ((r₀ N).then (r₁ N)) [differs 0 1] (.decide (r₂ N) [differs 1 2] (.ends (r₃ N)) (.ends nothing)) (.ends nothing)
/-- The second decision says which round counts. -/
def weak (N : Cat) : Plan := .decide (r₀ N) [nonzero 0] (.decide (r₁ N) [differs 0 1] (.ends nothing) (.ends nothing)) (.ends nothing)

/-- The six checks are 1 at the beginning: any state of the code. -/
def known : SignSums := let on (x : Bool) (q : List ℕ) : Product := q.map fun i => ⟨i, x, !x⟩
  [true, false].flatMap fun x => [[1, 2, 3, 4], [0, 1, 3, 5], [3, 4, 5, 6]].map fun q => (on x q, ⟨0, false⟩)
def beside (N : Cat) (n : ℕ) : Setting := ⟨N.model, List.range n, n, known.at 0 []⟩

theorem strong_fine : ∀ N ∈ both, (strong N).fine 79 (bits 3) { recs := 6 } = true := by decide +kernel
theorem shor_fine : ∀ N ∈ both, (shor N).fine 103 (bits 3) { recs := 6 } = true := by decide +kernel
theorem weak_fine : ∀ N ∈ both, (weak N).fine 55 (bits 3) { recs := 6 } = true := by decide +kernel

end LogicalQ.Noise.CatStates
