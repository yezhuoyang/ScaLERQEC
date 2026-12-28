# Proved error rates

A simulation estimates a logical error rate. Here it is a theorem: Lean 4 has checked both ends, for the circuit, the noise and the decoder.

```python
from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import error_rate

circuit = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(rounds=3, common_readout=True))
rate = error_rate(circuit, "matching on one basis", at_least="1/1000", at_most="1/700")
print(rate.claim)
print(rate)
```

```text
proved
ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≥ 1.029e-3   proved, for every decoder that reads only the checks of one basis
ℙ[c ≠ ⊥ ∧ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 1.306e-3   proved, for matching that gets the checks of one basis
m[i] is the last result of qubit i, measured in Z; c is the answer of the decoder, and ⊥ if it has none
```

You need no Lean for this: the package has a record of each theorem in the table.

## Memory of Z̄ in the rotated surface code

| Each row is about | |
|---|---|
| code | one block `q : Surface(d)`, and its only logical qubit |
| input | \|0̄⟩, prepared by a reset of all data qubits; nothing is proved here for \|1̄⟩ |
| program | d rounds of all checks, then every data qubit is measured in Z, with the results m[i] |
| noise | `SD6(1/1000)`: every gate, preparation, measurement and waiting step has an error with probability 1/1000, also the first reset and the last measurement |
| event E | (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0, where c is the answer of the decoder, and ⊥ if it has none |

<!-- rates: SD6 -->
| d | L, any decoder that reads one basis | L, any decoder | *sampled* | U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|---|
| 3 | 1.029e-3 | 6.659e-4 | *1.18e-3* | 1.306e-3 | 1.27 | 5 s |
| 5 | 1.430e-4 |  | *1.89e-4* | 2.396e-4 | 1.68 | 15 s |
| 7 | 1.556e-5 |  | *2.46e-5* | 3.599e-5 | 2.31 | 37 s |
<!-- end -->

- **L, any decoder that reads one basis**: ℙ[ c = ⊥ ∨ E ] ≥ L if c is a function of the checks that see Z̄. `"matching on one basis"` is such a decoder.
- **L, any decoder**: ℙ[ c = ⊥ ∨ E ] ≥ L if c is any function of all checks.
- **U**: ℙ[ c ≠ ⊥ ∧ E ] ≤ U for `"matching"`, for `"matching on one basis"`, and for each decoder that always finds a lightest correction.
- **Assumed** in all three: errors move through H, S, CX, CZ, reset and measurement as Pauli frames.
- *Sampled* is no part of a proof. It shows how close the ends are.

The same for [the X basis](certify_reference.md#memory-in-the-x-basis), [a measurement of Z̄⊗Z̄ by lattice surgery](certify_reference.md#lattice-surgery) and [other noise](certify_reference.md#other-noise).

| Which decoder? | Upper end | Lower end |
|---|---|---|
| `"matching"`, `"matching on one basis"` | yes | yes |
| any that always finds a lightest correction | yes, and here c = ⊥ never happens | yes |
| PyMatching | tested only: its corrections are the lightest ones | yes |
| union-find, BP+OSD, correlated matching | no: they do not promise a lightest correction | yes, the one for every decoder |

`matching` runs a proved program that checks each correction, and c = ⊥ if the check does not hold. That ℙ[c = ⊥] = 0 is not proved. It did not happen in 1.1 million shots.

`"matching on one basis"` is the same program, which gets only the checks that see the observable. So the closer lower end holds for it. In these shots, both gave the same answers.

## What you have to trust

| | |
|---|---|
| **proved** | both numbers, for the operations, the error probabilities and the decoder in the theorem |
| **tested** | the theorem has the circuit that Stim reads from your file |
| **decided by a function** | without errors, every detector has a fixed value |
| **assumed** | the rule for Pauli frames above, and that the noise model describes your device |

[Other circuits, a check on your computer, and how the proof goes](certify_reference.md)
