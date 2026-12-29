import CatStates.Rounds
import LogicalQ.NoiseProof
/-!
# The noise keeps what it promises

`CatGates` and `CatGatesTo1`: independent errors, on the qubits of one operation, each with a probability of at most `p`, only Pauli errors, and none for `p = 0`.
That the four qubits of a cat state have independent errors is an assumption of the paper.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
theorem gates_promised : gates.Promised := by prove_noise gates
theorem gatesTo1_promised : gatesTo1.Promised := by prove_noise gatesTo1
end LogicalQ.Noise.CatStates
