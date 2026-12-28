# Proved error rates: reference

The short page is [Proved error rates](certify.md).

## The answer

`error_rate(circuit, decoder, at_most=…, at_least=…, observable=…, check=False)` returns

| Field | |
|---|---|
| `differs`, `names` | the event, with nothing implicit: which results make the logical value, on which qubits and in which basis, and its value without errors |
| `claim` | `"proved"`, `"refuted"` (by a theorem) or `"open"`; `why` says why it is open |
| `upper`, `lower` | the best end that holds for this decoder: an exact fraction, its class of decoders, how long Lean needed |
| `ends` | all known ends for this circuit, also those for other decoders |
| `steps` | the derivation: noise, promise of the decoder, twins, sum |
| `assumed`, `tested` | what the theorems do not prove |
| `sampled` | the rate of PyMatching, measured with samples, and its 95 % interval: a cross-check, not a bound |
| `rows` | the noise in the theorem: for each noisy operation its errors, of which at most one occurs, with exact probabilities |

A bound is rounded outwards when it is printed, so the printed line is true. If a lower end is above an upper end, or if the measured interval lies outside of the ends, the program stops with `Contradiction`.

## Why it is true

The rules have the names that `steps` shows. *H-noise* reads the noise from the circuit: it is `rows`.

**Upper end.** *H-promise*: `matching ⊨ lightest`, each answer belongs to a lightest correction. So if c is not what the errors did to Z̄, the errors contain at least half of a chain from one side of the code to the other. The rate is at most the sum over these chains. *H-sum*: nobody can list them, but a function on the graph is above the sum if one inequality holds at each detector, and the kernel checks these. If several chains are there, only the one with the fewest errors has to count.

**Lower end.** *H-twins*: two sets of errors look the same to the decoder, but do different things to Z̄, so the answer c of any decoder does not fit to one of them. Each set of errors gives away shares of its probability, at most all of it, and the rate is at least the sum of the shares. A decoder that reads all checks sees more than one that reads a single basis, so there are fewer twins, and the lower end is smaller. A value that is a product of many results, such as the outcome of a surgery, is asked for together with checks that the decoder reads. It knows these, so this changes nothing.

The library has a Hoare logic for programs with noise (`LerProof/Logic.lean`), with a proof that its rules are sound and complete. The certificate of an upper end fills the obligations of this logic (`Circuit.Obligations`): which errors must be there if the event happens, and how likely these are. Its conclusion is the triple `matching_triple`: {no error} the circuit with noise, then the decoder {c = what the errors did to Z̄}, except with this probability. The lower ends are Lean theorems about the same circuit, and not yet derivations of this logic.

## Other circuits

`check=True` looks for what the records do not have, and Lean checks it:

```py
rate = error_rate("my_circuit.stim", "matching", at_most="1/500", check=True)
```

| | |
|---|---|
| Needed | [Lean 4](https://lean-lang.org/install), and `pip install "scalerqec[proofs]"` |
| The first time | the theorems are compiled. This took 8 minutes on a busy desktop computer, and 340 MB. A message says so, and `scalerqec lean --build rates` does it at once |
| Upper end | one observable at a time, and each error flips at most two detectors of a basis: surface codes, repetition codes, lattice surgery |
| Lower end | the same. It is close if parts of the matching graph have the form of a rotated surface code with coordinates, such as a memory, a block, or the rounds in which two blocks are joined. The decoder is told all other errors, which can only help it |
| Time and memory | see the tables; a proof that was interrupted goes on |

`certify(circuit, decoder)` gives the whole certificate as files for Lean. It has more routes: the exact rate for a decoder of a small circuit, bounds for quantum LDPC codes, and limits from samples. Its docstring explains them, and so does `python -m scalerqec.certify --help`.

## More proved cases

A case has its own theorem. No row is "the same by symmetry".

### Memory in the X basis

As [in the short page](certify.md#memory-of-z-in-the-rotated-surface-code), but with the input |+̄⟩, prepared by a reset to |+⟩, and every data qubit is measured in X. The event is (⊕ i ∈ X̄, m[i]) ⊕ c ≠ 0.

<!-- rates: SD6-X -->
| d | L, any decoder that reads one basis | L, any decoder | U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|
| 3 | 1.049e-3 | 6.816e-4 | 1.401e-3 | 1.33 | 5 s |
| 5 |  |  | 2.393e-4 |  | 11 s |
| 7 |  |  | 3.629e-5 |  | 36 s |
<!-- end -->

### Lattice surgery

| Each row is about | |
|---|---|
| code | two blocks `a, b : Surface(d)`, each with its only logical qubit |
| input | \|0̄⟩ ⊗ \|0̄⟩ |
| program | one round; Z̄ ⊗ Z̄ is measured by joining the blocks for d rounds; one round; all data qubits are measured in Z |
| noise | `SD6(1/1000)` in every operation |
| outcome of the surgery | (⊕ r[k]) ⊕ c ≠ 0, over the checks of the first joined round whose product is Z̄ ⊗ Z̄ |
| Z̄ of a, Z̄ of b | (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0, over the last results of this block |

<!-- rates: surgery -->
| question | d | L, any decoder that reads one basis | L, any decoder | U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|---|
| outcome of the surgery | 3 | 1.772e-3 | 1.126e-3 | 3.201e-3 | 1.81 | 7 s |
| outcome of the surgery | 5 |  |  | 3.419e-4 |  | 33 s |
| outcome of the surgery | 7 |  |  | 3.455e-5 |  | 2 min |
| Z̄ of a | 3 | 1.283e-3 | 8.530e-4 | 2.058e-3 | 1.60 | 9 s |
| Z̄ of a | 5 |  |  | 2.305e-4 |  | 40 s |
| Z̄ of a | 7 |  |  | 2.436e-5 |  | 98 s |
| Z̄ of b | 3 | 1.268e-3 | 8.465e-4 | 2.021e-3 | 1.59 | 8 s |
| Z̄ of b | 5 |  |  | 2.268e-4 |  | 37 s |
| Z̄ of b | 7 |  |  | 2.365e-5 |  | 97 s |
<!-- end -->

The probability that at least one of the three events happens is at most the sum of the three U.

```python
from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import error_rate
from scalerqec.logical import Program

program, code = Program(common_readout=True), codes.surface_code(3)
a, b = program.block(code, "0", "a"), program.block(code, "0", "b")
program.idle(1)
program.surgery("ZZ", a, b, rounds=3)
program.idle(1)
program.measure(a, "Z")
program.measure(b, "Z")
circuit = SD6NoiseModel(0.001).apply(program.circuit())
print(error_rate(circuit, "matching on one basis", observable=0))
```

### Other noise

Memory of Z̄, as in the short page. `SD6(1/10000)`:

<!-- rates: SD6-1e-4 -->
| d | L, any decoder that reads one basis | L, any decoder | U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|
| 3 | 1.128e-5 | 7.316e-6 | 1.267e-5 | 1.12 | 4 s |
| 5 |  |  | 2.092e-7 |  | 14 s |
| 7 |  |  | 2.643e-9 |  | 46 s |
<!-- end -->

`SI1000(1/1000)`, the noise of superconducting qubits:

<!-- rates: SI1000 -->
| d | L, any decoder that reads one basis | L, any decoder | U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|
| 3 | 1.863e-3 | 1.315e-3 | 2.607e-3 | 1.40 | 4 s |
| 5 |  |  | 6.817e-4 |  | 11 s |
| 7 |  |  | 1.531e-4 |  | 39 s |
<!-- end -->

`stim.Circuit.generated("surface_code:rotated_memory_z")` with all of its four kinds of noise at 1/1000:

<!-- rates: stim -->
| d | L, any decoder that reads one basis | L, any decoder | U, `matching` | U / L | Lean, for U |
|---|---|---|---|---|---|
| 3 | 6.707e-4 | 4.396e-4 | 8.421e-4 | 1.26 | 5 s |
| 5 |  |  | 1.662e-4 |  | 12 s |
| 7 |  |  | 2.577e-5 |  | 48 s |
<!-- end -->

## The theorems

For `SD6(1/1000)` and d = 3, without the proofs:

```lean
theorem matching_bound {D : Nat → Nat} (h : MinWeight run.graph D) : run.circuit.ler D ≤ (13051 : Rat) / 10000000

theorem program_bound {G : Graph} (order : G.Perm run.graph) (propose : Nat → List Nat) :
    run.circuit.otherAnswer (matching G 24 16777216 propose) ≤ (13051 : Rat) / 10000000

theorem one_basis_bound {G : Graph} (order : G.Perm run.graph) (propose : Nat → List Nat) :
    run.circuit.otherAnswer (fun s => matching G 24 16777216 propose (s &&& 16715535)) ≤ (13051 : Rat) / 10000000

theorem walks_strip_bound (D : Nat → Nat) (reads : ∀ s, D s = D (s &&& 16715535)) :
    ((51464283 : Nat) : Rat) / ((50000000000 : Nat) : Rat) ≤ run.circuit.ler D
```

16715535 is the set of the 16 checks in one basis, as a bit mask. `matching` is the program that checks each correction, and `propose` is the fast search that suggests them: the theorem holds for any search. `otherAnswer` is the probability of the event with c ≠ ⊥. If c = ⊥, ScaLERQEC stops with an error. `run.circuit` and `run.graph` are read from the circuit file. The theorems use only the axioms `propext`, `Classical.choice` and `Quot.sound`.

To judge them, read these definitions: `Circuit.ler` with the operations before it (`LerProof/Circuit.lean`), `Circuit.otherAnswer` (`LerProof/Answers.lean`), and `Graph`, `MinWeight` (`DecoderProof/Graph.lean`).

## The records

`verified/rates/records.py` in the repository has made them. Each one stands for one circuit, with its noise, and for the Lean files that its proof uses. If one of these files changes, a test fails until Lean has checked the theorem again.

The certificates are not in the package: for a memory with d = 7 they are 31 MB for the upper end and 1.3 GB for the lower one. `error_rate(circuit, "matching on one basis", check=True, directory="proof")` makes both in this folder, and Lean checks them, also for a circuit that has a record.

## Cross-check by measurement

A bound is the last line of a proof. Samples give no bound, whatever their number. So these rates of PyMatching stand in a table of their own. Each of them should lie between the proved ends, and it does:

<!-- rates: measured -->
| block, logical qubit | operator | rounds | noise | *measured* | *95 % interval* | proved ends |
| --- | --- | --- | --- | --- | --- | --- |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `SD6(1/1000)` | *1.18e-3* | *1.18e-3 to 1.19e-3* | 1.029e-3 to 1.306e-3 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `SD6(1/1000)` | *1.89e-4* | *1.82e-4 to 1.97e-4* | 1.430e-4 to 2.396e-4 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `SD6(1/1000)` | *2.46e-5* | *2.38e-5 to 2.56e-5* | 1.556e-5 to 3.599e-5 |
| `q : Surface(3)`, qubit 0 of 1 | X̄(q) | 3 | `SD6(1/1000)` | *1.23e-3* | *1.22e-3 to 1.23e-3* | 1.049e-3 to 1.401e-3 |
| `q : Surface(5)`, qubit 0 of 1 | X̄(q) | 5 | `SD6(1/1000)` | *1.91e-4* | *1.83e-4 to 1.99e-4* | at most 2.393e-4 |
| `q : Surface(7)`, qubit 0 of 1 | X̄(q) | 7 | `SD6(1/1000)` | *2.44e-5* | *2.35e-5 to 2.54e-5* | at most 3.629e-5 |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `SD6(1/10000)` | *1.22e-5* | *1.22e-5 to 1.23e-5* | 1.128e-5 to 1.267e-5 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `SD6(1/10000)` | *1.94e-7* | *1.91e-7 to 1.97e-7* | at most 2.092e-7 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `SD6(1/10000)` | *2.42e-9* | *2.33e-9 to 2.52e-9* | at most 2.643e-9 |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `SI1000(1/1000)` | *2.31e-3* | *2.31e-3 to 2.31e-3* | 1.863e-3 to 2.607e-3 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `SI1000(1/1000)` | *4.89e-4* | *4.70e-4 to 5.09e-4* | at most 6.817e-4 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `SI1000(1/1000)` | *8.46e-5* | *8.15e-5 to 8.78e-5* | at most 1.531e-4 |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `stim.Circuit.generated`, 1/1000 | *7.70e-4* | *7.69e-4 to 7.70e-4* | 6.707e-4 to 8.421e-4 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `stim.Circuit.generated`, 1/1000 | *1.35e-4* | *1.30e-4 to 1.41e-4* | at most 1.662e-4 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `stim.Circuit.generated`, 1/1000 | *1.85e-5* | *1.78e-5 to 1.92e-5* | at most 2.577e-5 |
| `a, b : Surface(3)`, qubit 0 of 1 in each | Z̄(a) ⊗ Z̄(b) | 1, then 3 joined, then 1 | `SD6(1/1000)` | *2.80e-3* | *2.69e-3 to 2.92e-3* | 1.772e-3 to 3.201e-3 |
| `a, b : Surface(5)`, qubit 0 of 1 in each | Z̄(a) ⊗ Z̄(b) | 1, then 5 joined, then 1 | `SD6(1/1000)` | *2.63e-4* | *2.54e-4 to 2.74e-4* | at most 3.419e-4 |
| `a, b : Surface(7)`, qubit 0 of 1 in each | Z̄(a) ⊗ Z̄(b) | 1, then 7 joined, then 1 | `SD6(1/1000)` | *2.31e-5* | *2.23e-5 to 2.40e-5* | at most 3.455e-5 |
| `a, b : Surface(3)`, qubit 0 of 1 in a | Z̄(a) | 1, then 3 joined, then 1 | `SD6(1/1000)` | *1.85e-3* | *1.77e-3 to 1.93e-3* | 1.283e-3 to 2.058e-3 |
| `a, b : Surface(5)`, qubit 0 of 1 in a | Z̄(a) | 1, then 5 joined, then 1 | `SD6(1/1000)` | *1.79e-4* | *1.72e-4 to 1.86e-4* | at most 2.305e-4 |
| `a, b : Surface(7)`, qubit 0 of 1 in a | Z̄(a) | 1, then 7 joined, then 1 | `SD6(1/1000)` | *1.65e-5* | *1.59e-5 to 1.71e-5* | at most 2.436e-5 |
| `a, b : Surface(3)`, qubit 0 of 1 in b | Z̄(b) | 1, then 3 joined, then 1 | `SD6(1/1000)` | *1.87e-3* | *1.79e-3 to 1.95e-3* | 1.268e-3 to 2.021e-3 |
| `a, b : Surface(5)`, qubit 0 of 1 in b | Z̄(b) | 1, then 5 joined, then 1 | `SD6(1/1000)` | *1.76e-4* | *1.69e-4 to 1.82e-4* | at most 2.268e-4 |
| `a, b : Surface(7)`, qubit 0 of 1 in b | Z̄(b) | 1, then 7 joined, then 1 | `SD6(1/1000)` | *1.60e-5* | *1.54e-5 to 1.66e-5* | at most 2.365e-5 |
<!-- end -->
