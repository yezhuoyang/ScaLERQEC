import CatStates.Code
import CatStates.ShorRound
import LogicalQ.Counter
/-!
# The code and the round, each with its proof, and what is proved about each rule

They come from `reproductions/p2208_05601.py`.  Here they get short names, for the theorems with all layers.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates

/-- The Steane code `⟦7, 1, 3⟧`, with all that its specification says -/
def Code : Prop := ∀ c ∈ Checked.Steane.spec, Checked.Steane.code.Has c
theorem code : Code := Checked.Steane.meets

/-- One round: `(q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i]`, for the block of this code -/
def ShorRound : Prop := Checked.ShorRound.program.Meets Checked.ShorRound.spec ∧ Checked.ShorRound.code1 = Checked.Steane.rows
theorem shorRound : ShorRound := ⟨Checked.ShorRound.meets, rfl⟩

/-- A program with `if` and a counter: it keeps its specification, without the counter it is this program, and the counter is between these two numbers for all results. -/
structure Rule {n : ℕ} (P : Program n) (spec : List (Term × Term)) (c : Counted n) (block : Rows) (least most : ℕ) : Prop where
  meets : P.Meets spec
  plain : c.plain = P.circuit
  between : c.Between least most
  code : block = Checked.Steane.rows

end LogicalQ.Noise.CatStates
