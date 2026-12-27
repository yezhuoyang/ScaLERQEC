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

/-! ## Errors that report themselves

After a gate, both qubits are lost with the probability `R·p`, and people see that they are.  With the probability `(1 − R)·p`, another error happens, and
nobody sees it.  For `p = 1` and `R = 1/2`, that is 1/2, and not at most 2/5. -/

def lossy : Model where
  name := "lossy"
  parameters := [(["p", "R"], .number)]
  promises := [.range (.name "p") (.num 1 0), .range (.name "R") (.num 1 0), .independent, .local, .each (.name "p"),
    .unreported (.mul (.sub (.num 1 0) (.name "R")) (.name "p")), .pauli, .ideal ["p"]]
  rules := [
    ⟨.op [.all .gate₂], ["a", "b"], none, [⟨.erase (.mul (.name "R") (.name "p")) [] (some (.div (.mul (.sub (.num 1 0) (.name "R")) (.name "p")) (.num 15 0))), .after, ""⟩]⟩,
    ⟨.op [.all .gate₁, .all .reset, .all .measure], [], none, []⟩]

theorem lossy_promised : lossy.Promised := by prove_noise lossy

theorem lossy_broken : ¬{ lossy with promises := [.range (.name "p") (.num 1 0), .unreported (.num 4 1)] }.Promised :=
  Model.wrong_right (E := .of [("p", 1), ("R", 1 / 2)] [] [] []) (resting := []) (c := [.op .CZ [[0, 1]]]) (by decide +kernel)

/-- `CZ 0 1 2 3` with its noise, and these detectors. -/
def lossyCircuit (heralds : List ℕ) : List Noisy := [
  .line (.op .CZ [[0, 1], [2, 3]]),
  .erase (.mul (.name "R") (.name "p")) [] (some (.div (.mul (.sub (.num 1 0) (.name "R")) (.name "p")) (.num 15 0))) [[0, 1], [2, 3]] heralds]

/-- The order of the detectors does not matter.  But none may be missing, and none may be there twice. -/
example : lossy.IsNoiseOf {} [] (lossyCircuit [1, 0]) := Model.fits_right (by decide +kernel)
example : [[0], [0, 0], [0, 1, 1], [0, 2]].all (fun h => lossy.fits {} [] (lossyCircuit h) = false) := by decide +kernel
example : ¬lossy.IsNoiseOf {} [] (lossyCircuit [0]) := fun h => absurd h.1.2 (by decide +kernel)

/-! ## A circuit

One with the noise of SI1000, and one where a number is wrong. -/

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
