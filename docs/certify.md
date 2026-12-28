# Proved error rates

A simulation estimates a logical error rate. Here both ends are theorems about the circuit, the noise and the decoder. Each is the last line of a derivation in Hoare logic, and Lean 4 has checked it.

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
ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≥ 1.029e-3   proved, for every decoder that gets the detectors of one basis
ℙ[c ≠ ⊥ ∧ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 1.306e-3   proved, for matching on one basis
m[i] is the last result of qubit i, measured in Z; c is the answer of the decoder, and ⊥ if it has none
```

You need no Lean for this: the package has a record of each theorem in the table. `print(rate.derivation())` shows [every step of both](certify_reference.md#the-derivations).

## Memory of Z̄ in the rotated surface code

| Each row is about | |
|---|---|
| code | one block `q : Surface(d)`, and its only logical qubit |
| input | \|0̄⟩, prepared by a reset of all data qubits; the table has no row for \|1̄⟩ |
| program | d rounds of all checks, then every data qubit is measured in Z, with the results m[i] |
| noise | `SD6(1/1000)`: every gate, preparation, measurement and waiting step has an error with probability 1/1000, also the first reset and the last measurement |
| event E | (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0, where c is the answer of the decoder, and ⊥ if it has none |

<!-- rates: SD6 -->
| d | L ≤ ℙ[ c = ⊥ ∨ E ], any decoder that reads one basis | L, any decoder | ℙ[ c ≠ ⊥ ∧ E ] ≤ U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|
| 3 | 1.029e-3 | 6.659e-4 | 1.306e-3 | 1.27 | 5 s |
| 5 | 1.430e-4 | not proved | 2.396e-4 | 1.68 | 19 s |
| 7 | 1.556e-5 | not proved | 3.599e-5 | 2.31 | 60 s |
<!-- end -->

- **L, any decoder that reads one basis**: ℙ[ c = ⊥ ∨ E ] ≥ L for every function c of the detectors that see Z̄, so for every program, too. `"matching on one basis"` is such a program.
- **L, any decoder**: ℙ[ c = ⊥ ∨ E ] ≥ L for every function c of all detectors.
- **U**: ℙ[ c ≠ ⊥ ∧ E ] ≤ U for `"matching"` and for `"matching on one basis"`.
- **The two ends name two events**: no answer, c = ⊥, counts for L and not for U. In [the cross-check](certify_reference.md#cross-check-by-measurement) c = ⊥ never happened, but that is measured, and not proved.
- **Born's rule**: all three are probabilities of the results of this circuit, from its state vector, with all gates and signs.

The same for [the X basis](certify_reference.md#memory-in-the-x-basis), [a measurement of Z̄⊗Z̄ by lattice surgery](certify_reference.md#lattice-surgery) and [other noise](certify_reference.md#other-noise).

## How it is derived

| | Rules | What the decoder has to do with it |
|---|---|---|
| **U** | H-decoder, H-sum, H-weaken, H-promise, H-born | its program has a proof: c = ⊥, or c is what a lightest correction C with ∂C = s does to Z̄ |
| **L** | H-twins, H-weaken, H-noise, H-born | nothing: two sets of errors look the same to every decoder, and do different things to Z̄ |

| Which decoder? | Upper end | Lower end |
|---|---|---|
| `"matching"`, `"matching on one basis"` | yes | yes |
| PyMatching, union-find, BP+OSD, correlated matching and all others | no: about the program of PyMatching nothing is proved, and no derivation starts from the proofs of the others yet | yes, the one for any decoder |

`"matching on one basis"` is the program of `matching`, and it gets only the detectors that see the observable. So the closer lower end holds for it.

## What you have to trust

| | |
|---|---|
| **proved** | both numbers, for the circuit, its noise and the decoder in the theorem. Without errors, every detector and the logical value are 0 |
| **tested** | the theorem has the circuit that Stim reads from your file: Lean prints the source it has stored, and Python compares it line by line with what Stim reads. The gates have the matrices of Stim |
| **assumed** | the noise model describes your device |

[Other circuits, a check on your computer, and how the proof goes](certify_reference.md)
