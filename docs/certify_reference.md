# Proved error rates: reference

The short page is [Proved error rates](certify.md).

## The answer

`error_rate(circuit, decoder, at_most=…, at_least=…, check=False)` returns

| Field | |
|---|---|
| `differs`, `names` | the event, with nothing implicit: which results make the logical value, on which qubits and in which basis, and its value without errors |
| `claim` | `"proved"`, `"refuted"` (by a theorem) or `"open"`; `why` says why it is open |
| `upper`, `lower` | the best end that holds for this decoder: an exact fraction, its class of decoders, how long Lean needed |
| `ends` | all known ends for this circuit, also those for other decoders |
| `steps` | the derivation: noise, promise of the decoder, twins, sum |
| `assumed`, `tested` | what the theorems do not prove |
| `rows` | the noise in the theorem: for each noisy operation its errors, of which at most one occurs, with exact probabilities |

A bound is rounded outwards when it is printed, so the printed line is true.

## Why it is true

The rules have the names that `steps` shows. *H-noise* reads the noise from the circuit: it is `rows`.

**Upper end.** *H-promise*: `matching ⊨ lightest`, each answer belongs to a lightest correction. So if c is not what the errors did to Z̄, the errors contain at least half of a chain from one side of the code to the other. The rate is at most the sum over these chains. *H-sum*: nobody can list them, but a function on the graph is above the sum if one inequality holds at each detector, and the kernel checks these. If several chains are there, only the one with the fewest errors has to count.

**Lower end.** *H-twins*: two sets of errors look the same to the decoder, but do different things to Z̄, so the answer c of any decoder does not fit to one of them. Each set of errors gives away shares of its probability, at most all of it, and the rate is at least the sum of the shares. A decoder that reads all checks sees more than one that reads a single basis, so there are fewer twins, and the lower end is smaller.

The library has a Hoare logic for programs with noise (`LerProof/Logic.lean`), with a proof that its rules are sound and complete. The certificate of an upper end fills the obligations of this logic (`Circuit.Obligations`): which errors must be there if the event happens, and how likely these are. Its conclusion is the triple `matching_triple`: {no error} the circuit with noise, then the decoder {c = what the errors did to Z̄}, except with this probability. The lower ends are Lean theorems about the same circuit, and not yet derivations of this logic.

## Other circuits

`check=True` looks for what the records do not have, and Lean checks it:

```python
rate = error_rate("my_circuit.stim", "matching", at_most="1/500", check=True)
```

| | |
|---|---|
| Needed | [Lean 4](https://lean-lang.org/install), and `pip install "scalerqec[proofs]"` |
| The first time | the theorems are compiled: BUILD. A message says so, and `scalerqec lean --build rates` does it at once |
| Upper end | circuits with one observable, whose errors flip at most two detectors of a basis: surface codes and repetition codes |
| Lower end | memory experiments of rotated surface codes, with coordinates of the qubits |
| Time and memory | see the tables; a proof that was interrupted goes on |

`certify(circuit, decoder)` gives the whole certificate as files for Lean. It has more routes: the exact rate for a decoder of a small circuit, bounds for quantum LDPC codes, and limits from samples. Its docstring explains them, and so does `python -m scalerqec.certify --help`.

## More records

The same code, input and program as [in the short page](certify.md#memory-of-z-in-the-rotated-surface-code), with other noise.

`SD6(1/10000)`:

<!-- rates: SD6-1e-4 -->
| d | any decoder that reads one basis: ℙ ≥ | any decoder: ℙ ≥ | *sampled* | `matching`: ℙ ≤ | U / L | Lean, upper end |
|---|---|---|---|---|---|---|
<!-- end -->

`SI1000(1/1000)`, the noise of superconducting qubits:

<!-- rates: SI1000 -->
| d | any decoder that reads one basis: ℙ ≥ | any decoder: ℙ ≥ | *sampled* | `matching`: ℙ ≤ | U / L | Lean, upper end |
|---|---|---|---|---|---|---|
<!-- end -->

`stim.Circuit.generated("surface_code:rotated_memory_z")` with all of its four kinds of noise at 1/1000:

<!-- rates: stim -->
| d | any decoder that reads one basis: ℙ ≥ | any decoder: ℙ ≥ | *sampled* | `matching`: ℙ ≤ | U / L | Lean, upper end |
|---|---|---|---|---|---|---|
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
