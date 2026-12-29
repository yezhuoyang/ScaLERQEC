import CatStates.Code
import CatStates.ShorRound
import CatStates.Shor
import CatStates.AdaptiveStrong
import CatStates.AdaptiveWeak
/-!
# The code and the programs, each with its proof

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

/-- Until two rounds in a row agree, at most four -/
def Shor : Prop := Rule Checked.Shor.program Checked.Shor.spec Checked.Shor.counted Checked.Shor.code1 2 4
theorem shor : Shor := ⟨Checked.Shor.meets, Checked.Shor.counted_right, Checked.Shor.bound1, rfl⟩
/-- A third round if the first two differ -/
def AdaptiveStrong : Prop := Rule Checked.AdaptiveStrong.program Checked.AdaptiveStrong.spec Checked.AdaptiveStrong.counted Checked.AdaptiveStrong.code1 2 3
theorem adaptiveStrong : AdaptiveStrong := ⟨Checked.AdaptiveStrong.meets, Checked.AdaptiveStrong.counted_right, Checked.AdaptiveStrong.bound1, rfl⟩
/-- A second round if a check is violated -/
def AdaptiveWeak : Prop := Rule Checked.AdaptiveWeak.program Checked.AdaptiveWeak.spec Checked.AdaptiveWeak.counted Checked.AdaptiveWeak.code1 1 2
theorem adaptiveWeak : AdaptiveWeak := ⟨Checked.AdaptiveWeak.meets, Checked.AdaptiveWeak.counted_right, Checked.AdaptiveWeak.bound1, rfl⟩

end LogicalQ.Noise.CatStates
