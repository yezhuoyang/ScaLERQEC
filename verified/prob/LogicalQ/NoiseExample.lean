import LogicalQ.NoiseProof
import LogicalQ.NoiseFits
import LogicalQ.NoiseWrong
/-!
# Right and wrong noise models

SI1000 keeps its promises for every circuit and every real `p` with `0 ≤ p ≤ 1/5`.  With `each ≤ 4·p` it does not: for `p = 1/10`, the circuit `M 0`
has an error with the probability 1/2, and that is more than 2/5.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Example

def right : Model where
  name := "SI1000"
  parameters := [(["p"], .number)]
  promises := [.range (.name "p") (.div (.num 1 0) (.num 5 0)), .independent, .local, .each (.mul (.num 5 0) (.name "p")), .pauli, .ideal ["p"]]
  rules := [
    ⟨.op [.all .gate₂], [], none, [⟨.depolarize₂ (.name "p"), .after, ""⟩]⟩,
    ⟨.op [.all .gate₁], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .after, ""⟩]⟩,
    ⟨.op [.all .reset], [], none, [⟨.flip (.mul (.num 2 0) (.name "p")), .after, ""⟩]⟩,
    ⟨.op [.all .measure], [], none, [⟨.flip (.mul (.num 5 0) (.name "p")), .before, ""⟩]⟩,
    ⟨.idle [], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .there, ""⟩]⟩,
    ⟨.wait, [], none, [⟨.depolarize (.mul (.num 2 0) (.name "p")), .there, ""⟩]⟩]

theorem right_promised : right.Promised := by prove_noise right

/-- The same rules, and a promise that is too good. -/
def wrong : Model where
  name := "SI1000"
  parameters := [(["p"], .number)]
  promises := [.range (.name "p") (.div (.num 1 0) (.num 5 0)), .independent, .local, .each (.mul (.num 4 0) (.name "p")), .pauli, .ideal ["p"]]
  rules := [
    ⟨.op [.all .gate₂], [], none, [⟨.depolarize₂ (.name "p"), .after, ""⟩]⟩,
    ⟨.op [.all .gate₁], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .after, ""⟩]⟩,
    ⟨.op [.all .reset], [], none, [⟨.flip (.mul (.num 2 0) (.name "p")), .after, ""⟩]⟩,
    ⟨.op [.all .measure], [], none, [⟨.flip (.mul (.num 5 0) (.name "p")), .before, ""⟩]⟩,
    ⟨.idle [], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .there, ""⟩]⟩,
    ⟨.wait, [], none, [⟨.depolarize (.mul (.num 2 0) (.name "p")), .there, ""⟩]⟩]

/-- For `p = 1/10`, Lean computes the probability at `M 0`. -/
theorem wrong_broken : ¬wrong.Promised :=
  Model.wrong_right (E := .of [("p", 1 / 10)] [] [] []) (resting := []) (c := [.op .M [[0]]]) (by decide +kernel)

/-! A circuit with this noise, and one where a number is wrong. -/

/-- `R 0 1`, `X_ERROR(2·p) 0 1`, `TICK`, `CX 0 1`, `DEPOLARIZE2(p) 0 1`, `TICK`, `X_ERROR(5·p) 0 1`, `M 0 1` -/
def circuit (measured : Rate) : List Noisy := [
  .line (.op .R [[0], [1]]),
  .noise (.X_ERROR (.mul (.num 2 0) (.name "p"))) [[0], [1]],
  .line .tick,
  .line (.op .CX [[0, 1]]),
  .noise (.DEPOLARIZE2 (.name "p")) [[0, 1]],
  .line .tick,
  .noise (.X_ERROR measured) [[0], [1]],
  .line (.op .M [[0], [1]])]

theorem circuit_right : right.IsNoiseOf {} [0, 1] (circuit (.mul (.num 5 0) (.name "p"))) := Model.fits_right (by decide +kernel)
example : right.fits {} [0, 1] (circuit (.mul (.num 4 0) (.name "p"))) = false := by decide +kernel

end LogicalQ.Noise.Example
