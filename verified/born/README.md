# The rate of a circuit and Born's rule

`src/scalerqec/certify/lean` defines the logical error rate of a circuit by carrying each fault through the gates as a Pauli frame.
Here it is proved that this is the probability that quantum mechanics gives.

| File | |
|---|---|
| `Born.lean` | `Circuit.quantum`: the rate as a sum over all faults, with the probabilities of the results from the state vector. `Circuit.ler_eq_quantum`: it is `Circuit.ler`, if all runs without noise give the same detectors |
| `Fixed.lean` | `Circuit.fixedOk`: one pass through the circuit that decides this condition in the kernel. `Circuit.born`: if it accepts a circuit, the rate is that of quantum mechanics |

The results are compared with those of any run without noise, as Stim does. The proofs use the three usual axioms (`propext`,
`Classical.choice`, `Quot.sound`). `Circuit.quantum` and the state vectors of `verified/core/ScalerCore/CircuitQuantum.lean` are definitions
that people have to read.

Not proved: that the reader of Stim files gives the circuit in the file. It leaves out Pauli gates and signs.

Lean checks all of this with `lake build`.
