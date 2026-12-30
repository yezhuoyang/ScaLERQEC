# Proved error rates: reference

The short page is [Proved error rates](certify.md).

## The derivations

```python
from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import error_rate

circuit = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(rounds=3, common_readout=True))
print(error_rate(circuit, "blossom on one basis").derivation())
```

```text
The letters (written by ScaLERQEC, and not part of what Lean has checked):
  circuit   one block q of the rotated surface code with distance 3: 3 rounds, and all data qubits measured in
            Z. 382 operations, 216 of them noisy, 24 detectors
  input     |0̄⟩
  noise     SD6(1/1000)
  T         the errors: which fault of each noisy operation happens. ∂T are the detectors that they flip
  L(T)      1 if the errors flip Z̄(q), and 0 if not
  Z̄(q)     the sum m[0] ⊕ m[3] ⊕ m[6]. m[i] is the last result of qubit i, measured in Z
  s         what the decoder gets of ∂T. On one basis it gets 16 of the 24 detectors, the detectors of the Z
            checks: 0-3, 8-11, 16-23 (the mask 16715535)
  o         a value of L(T)
  e         an edge of the matching graph for SD6(1/1000): one or two detectors that some faults flip, and
            whether these faults flip the logical value
  C, E, E'  sets of edges, and so is F. ∂C are the detectors that C flips, and L(C) is 1 if C flips the
            logical value
  share     share(E, E') is what E and E' give of ℙ[E] and ℙ[E'] for this pair, a number of the table. No E
            gives more than ℙ[E]
  lightest  no set of edges with the same ∂C weighs less than C. An edge weighs round(k·ln((1 − p)/p)), with k
            = 64 for `blossom` or the scale in its name, where p is the probability for SD6(1/1000) that its
            faults flip it

The lower end, as Lean has checked it:
     program   T ← noise ; s := ∂T &&& 16715535 ; c ← D(s)   for every function D : s ↦ c, so for every program
   1 kernel    ∂E = ∂E' ∧ L(E) ≠ L(E')
   2 H-twins   ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ Σ {E, E'}, share(E, E')
                 because: line 1
   3 kernel    Σ {E, E'}, share(E, E') ≥ 51464283/50000000000
                 because: from the inequalities of the table, whose walks lead through 107 doors at 16 places,
                          55 edges
   4 H-weaken  ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ 51464283/50000000000
                 because: lines 2 and 3
   5 H-noise   ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ 51464283/50000000000
                 because: line 4; only the law of (s, L(T)) matters
   6 H-born    ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≥ 51464283/50000000000
                 because: line 5; Born's rule for the circuit in the file, on 17 qubits; all detectors and the
                          observable are 0 without noise

The upper end, as Lean has checked it:
     program   T ← noise ; s := ∂T &&& 16715535 ; c ← blossom(s)
   1 H-decoder { any s } blossom { ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C) }
                 because: one derivation about its program, for all s at once, with invariants for its loops
   2 kernel    C is lightest ∧ ∂E = ∂C ∧ L(E) ≠ L(C) → ∃ F, F ⊆ E
                 because: from the inequalities of the table
   3 H-union   ℙ[∀ E, ∂E = s ∧ L(E) = L(T) → ∃ F, F ⊆ E] ≤ Σ F, ∏ e ∈ F, p(e)
                 because: p(e) is at least the probability of the faults that flip e
   4 kernel    Σ F, ∏ e ∈ F, p(e) ≤ 13049/10000000
                 because: from the inequalities of the table, one row of numbers for each of 18 places, 55
                          edges
   5 H-weaken  ℙ[∃ C, ∂C = s ∧ C is lightest ∧ L(C) ≠ L(T)] ≤ 13049/10000000
                 because: lines 2, 3 and 4
   6 H-promise ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ 13049/10000000
                 because: lines 1 and 5
   7 H-born    ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 13049/10000000
                 because: line 6; Born's rule for the circuit in the file, on 17 qubits; all detectors and the
                          observable are 0 without noise
```

Lean writes these lines from the proof that it has checked, and the last one is the bound. The numbers after "because" are read from the proof, and the words belong to the theorem that is used at this step. A line `kernel` is no rule: the kernel of Lean has computed it.

| Rule | |
|---|---|
| H-decoder | the triple about the program of the decoder: one for all s, from invariants for its loops. The program is not run |
| H-union | an event for which one of some sets F of edges must be flipped is at most as likely as all of them together: Σ F, ∏ e ∈ F, p(e). And ℙ[A ∨ B] ≤ ℙ[A] + ℙ[B] |
| H-weaken | a larger event, or a larger number, for an upper end; the other way round for a lower end |
| H-promise | if the errors do not have the property A, then the triple says that c is not such an answer. So the event is at most as likely as A |
| H-differ | the other way round: if the errors have the property A, then the triple says that c is such an answer. So the event is at least as likely as A |
| H-twins | T and T' give the same s, and L(T) ≠ L(T'), so each function c differs from one of them. Each T gives away shares of its probability, at most all of it |
| H-groups | all errors with the same s get the same c, and the triple says which values c can have. So for each s the event happens for all of these errors except those of one value |
| H-minus | from ℙ[c = L(T)] ≥ v to ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ 1 − v |
| H-noise | two descriptions of the noise with the same law of (s, L(T)) give each event the same probability |
| H-unit | from ℙ[E] to [the formula of a paper](#in-the-unit-of-a-paper) for one of several rounds or copies |
| H-born | from the errors T to the results m[i] of the circuit, by Born's rule: a state vector, the matrix of each gate, and all signs. The kernel checks that the errors move through this circuit as the lines before say, and that all detectors and the logical value are 0 without noise |

A search finds the table of chains and the table of walks. Nothing is taken from it on trust: the kernel checks both tables.

## The answer

`error_rate(circuit, decoder, at_most=…, at_least=…, observable=…, check=False)` returns

| Field | |
|---|---|
| `differs`, `names` | the event, with nothing implicit: which results make the logical value, on which qubits and in which basis, and its value without errors |
| `claim` | `"proved"`, `"refuted"` or `"open"`; `why` says why it is open. The two ends of `blossom` are about one event, so each of them can refute a claim. Those of `matching` are about two events, so neither refutes a claim about the other: `why` then says how often c = ⊥ would have to be |
| `upper`, `lower` | the best end that holds for this decoder: an exact fraction, its class of decoders, the theorem as one formula (`statement`), its derivation (`steps`), how long Lean needed |
| `ends` | all known ends for this circuit, also those for other decoders |
| `about` | what the letters in the derivations stand for |
| `assumed`, `tested` | what the theorems do not prove |
| `measured` | the rate of PyMatching by another method: a cross-check, not a bound |
| `rows` | the noise in the theorem: for each noisy operation its errors, of which at most one occurs, with exact probabilities |

A bound is rounded outwards when it is printed, so the printed line is true. If a lower end is above an upper end, or if the measured interval lies outside of the ends, the program stops with `Contradiction`.

## Other circuits

`check=True` looks for what the records do not have, and Lean checks it:

```py
rate = error_rate("my_circuit.stim", "matching", at_most="1/500", check=True)
```

`python -m scalerqec.certify my_circuit.stim --at-most 1/500 --check --derivation` does the same in a shell.

A theorem is about the errors of a circuit. If yours differs from a recorded one only in Pauli gates or inverted results, such as an X̄ that prepares \|1̄⟩, it has the same numbers, with the event for your circuit, and without H-born and the names of the record. `assumed` then says that errors move as Pauli frames.

| | |
|---|---|
| Needed | [Lean 4](https://lean-lang.org/install), and `pip install "scalerqec[proofs]"` |
| The first time | the theorems are compiled. This took 6 minutes on a busy desktop computer, and 203 MB. A message says so, and `scalerqec lean --build rates` does it at once |
| Upper end | for `matching` and `blossom`: one observable at a time, and each error flips at most two detectors of a basis: surface codes, repetition codes, lattice surgery |
| Lower end | the same. It is close if parts of the matching graph have the form of a rotated surface code, such as a memory, a block, or the rounds in which two blocks are joined. The decoder is told all other errors, which can only help it |
| H-born | the results have the names m[i] or r[k] if the circuit has only R, RX, M, MX, MR, MRX, H and CX, and no inverted target. Otherwise the last line is about x, the logical value compared with a run without noise, and one row says which instruction is the reason |
| Time and memory | see the tables; a proof that was interrupted goes on |

## The rate itself, for few detectors

If at most 18 detectors are connected with the logical value, both ends come from one sum and are almost equal. [The circuit above](#the-derivations), distance 3 with three rounds, has 16:

```py
print(error_rate(circuit, "blossom", check=True))
```

```text
the sum over all syndromes gives 0.00118333, and now Lean checks it
ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≥ 1.18333e-3   proved, for blossom
ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 1.18334e-3   proved, for blossom
```

The kernel finds two weights for each of the 65,536 values of s: of the lightest C with L(C) = 0 and with L(C) = 1. The smaller one says what c is, because the program of `blossom` promises that c belongs to a lightest C. The decoder is not run. Then the kernel adds up the probabilities of the values with c ≠ L(T).

If both weights are equal, the promise does not say what c is. Here this happens for 6 values of s. They count for the upper end only, and the derivation says how many there are.

On a torus, or if the distance is even, this happens for many s. Then rule H-groups gives better ends. All errors with the same s get the same c, and the promise says which values c can have. At least all errors of the group fail except those of the most likely value, and at most all except those of the least likely one. The event is about all observables together: `c ≠ L(T)` if one of them differs. For X errors with p = 0.02 on a torus of 3 × 3, with perfect checks:

```text
8.884e-3 ≤ ℙ[c = ⊥ ∨ m[0] ⊕ m[6] ⊕ m[12] ⊕ c[0] ≠ 0 ∨ m[1] ⊕ m[3] ⊕ m[5] ⊕ c[1] ≠ 0] ≤ 8.890e-3   proved, for blossom
```

`matching` has this sum, too, but it may have no answer. So its lower end is about c = ⊥ ∨ E, and its upper end about c ≠ ⊥ ∧ E.

`error_rate(circuit, decoder, check=True)` takes this way by itself where it can. It needs Lean, and not the extra `proofs`. Lean needs 1.6 GB for 16 detectors and 4.5 GB for 18.

### In the unit of a paper

Many papers print the rate for one of several rounds, or for one of several patches, and compute it from ℙ[E]. With `rounds` and `copies`, Lean proves both ends of this formula, as one more line:

```py
error_rate(circuit, "matching", rounds=3, copies=9, check=True)
```

```text
H-unit    1 − ((1 + (1 − 2·ℙ[E])^(1/3))/2)^9 ≤ …
            because: line 6; the formula for 3 rounds and 9 copies. It assumes that they fail
                     independently and equally often, which is not proved
```

So the theorem is about the formula, and not about nine patches.

## More proved cases

A case has its own theorem. No row is "the same by symmetry".

### Memory in the X basis

As [in the short page](certify.md#memory-of-z-in-the-rotated-surface-code), but with the input |+̄⟩, prepared by a reset to |+⟩, and every data qubit is measured in X. The event is (⊕ i ∈ X̄, m[i]) ⊕ c ≠ 0.

<!-- rates: SD6-X -->
| d | c reads | L ≤ ℙ[E], any decoder | ℙ[E] ≤ U, `blossom` | U / L | ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching` | Lean, for `blossom` |
|---|---|---|---|---|---|---|
| 3 | X checks | 1.049e-3 | 1.359e-3 | 1.29 | 1.401e-3 | 33 s |
| 3 | all checks | 6.816e-4 | 1.359e-3 | 1.99 | 1.401e-3 | 33 s |
| 5 | X checks | 1.444e-4 | 2.373e-4 | 1.64 | 2.393e-4 | 57 s |
| 7 | X checks | not proved | 3.541e-5 |  | 3.628e-5 | 4 min |
| 9 | X checks | not proved | not proved |  | 4.967e-6 |  |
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
| question | d | c reads | L ≤ ℙ[E], any decoder | ℙ[E] ≤ U, `blossom` | U / L | ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching` | Lean, for `blossom` |
|---|---|---|---|---|---|---|---|
| outcome of the surgery | 3 | Z checks | 1.772e-3 | 3.200e-3 | 1.81 | 3.201e-3 | 69 s |
| outcome of the surgery | 3 | all checks | 1.126e-3 | not proved |  | 3.201e-3 |  |
| outcome of the surgery | 5 | Z checks | 1.455e-4 | 3.373e-4 | 2.32 | 3.419e-4 | 3 min |
| outcome of the surgery | 7 | Z checks | not proved | not proved |  | 3.455e-5 |  |
| Z̄ of a | 3 | Z checks | 1.283e-3 | 2.035e-3 | 1.59 | 2.058e-3 | 72 s |
| Z̄ of a | 3 | all checks | 8.530e-4 | not proved |  | 2.058e-3 |  |
| Z̄ of a | 5 | Z checks | 1.134e-4 | 2.274e-4 | 2.00 | 2.305e-4 | 4 min |
| Z̄ of a | 7 | Z checks | not proved | not proved |  | 2.436e-5 |  |
| Z̄ of b | 3 | Z checks | 1.268e-3 | 2.019e-3 | 1.59 | 2.020e-3 | 64 s |
| Z̄ of b | 3 | all checks | 8.465e-4 | not proved |  | 2.020e-3 |  |
| Z̄ of b | 5 | Z checks | 1.111e-4 | 2.236e-4 | 2.01 | 2.267e-4 | 3 min |
| Z̄ of b | 7 | Z checks | not proved | not proved |  | 2.365e-5 |  |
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
print(error_rate(circuit, "blossom on one basis", observable=0))
```

### Other noise

Memory of Z̄, as in the short page. `SD6(1/10000)`:

<!-- rates: SD6-1e-4 -->
| d | c reads | L ≤ ℙ[E], any decoder | ℙ[E] ≤ U, `blossom` | U / L | ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching` | Lean, for `blossom` |
|---|---|---|---|---|---|---|
| 3 | Z checks | 1.128e-5 | 1.266e-5 | 1.12 | 1.267e-5 | 35 s |
| 3 | all checks | 7.316e-6 | 1.266e-5 | 1.73 | 1.267e-5 | 35 s |
| 5 | Z checks | 1.738e-7 | 2.067e-7 | 1.19 | 2.092e-7 | 64 s |
| 7 | Z checks | not proved | 2.623e-9 |  | 2.643e-9 | 3 min |
| 9 | Z checks | not proved | not proved |  | 2.881e-11 |  |
| 13 | Z checks | not proved | not proved |  | 2.938e-15 |  |
| 17 | Z checks | not proved | not proved |  | 2.411e-19 |  |
<!-- end -->

`SI1000(1/1000)`, the noise of superconducting qubits:

<!-- rates: SI1000 -->
| d | c reads | L ≤ ℙ[E], any decoder | ℙ[E] ≤ U, `blossom` | U / L | ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching` | Lean, for `blossom` |
|---|---|---|---|---|---|---|
| 3 | Z checks | 1.863e-3 | 2.635e-3 | 1.41 | 2.607e-3 | 34 s |
| 3 | all checks | 1.315e-3 | 2.635e-3 | 2.00 | 2.607e-3 | 34 s |
| 5 | Z checks | 3.018e-4 | 6.759e-4 | 2.24 | 6.817e-4 | 52 s |
| 7 | Z checks | not proved | 1.504e-4 |  | 1.531e-4 | 4 min |
| 9 | Z checks | not proved | not proved |  | 3.220e-5 |  |
<!-- end -->

`stim.Circuit.generated("surface_code:rotated_memory_z")` with all of its four kinds of noise at 1/1000:

<!-- rates: stim -->
| d | c reads | L ≤ ℙ[E], any decoder | ℙ[E] ≤ U, `blossom` | U / L | ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching` | Lean, for `blossom` |
|---|---|---|---|---|---|---|
| 3 | Z checks | 6.707e-4 | 8.418e-4 | 1.25 | 8.420e-4 | 31 s |
| 3 | all checks | 4.396e-4 | 8.418e-4 | 1.91 | 8.420e-4 | 31 s |
| 5 | Z checks | 1.010e-4 | 1.646e-4 | 1.63 | 1.662e-4 | 57 s |
| 7 | Z checks | not proved | 2.513e-5 |  | 2.577e-5 | 4 min |
| 9 | Z checks | not proved | not proved |  | 3.626e-6 |  |
<!-- end -->

## The theorems

For `SD6(1/1000)` and d = 3, without the proofs:

```lean
theorem upper_one_basis :
    run.source.Rate run.qubits (fun d => blossom plan board 79541447042 source (d &&& 16715535))
      (fun r c => ∀ a, c = some a → run.source.m r 0 ^^^ run.source.m r 3 ^^^ run.source.m r 6 ^^^ a ≠ 0) .le (13049 / 10000000)

theorem lower (D : Nat → Option Nat) :
    run.source.Rate run.qubits (fun d => D (d &&& 16715535))
      (fun r c => ∀ a, c = some a → run.source.m r 0 ^^^ run.source.m r 3 ^^^ run.source.m r 6 ^^^ a ≠ 0) .ge (51464283 / 50000000000)
```

`r` are the results, `run.source.m r 3` is the last one of qubit 3, and `c` is the answer to the detectors `d`. 16715535 is the set of the 16 detectors in one basis, as a bit mask; without `&&&` the decoder gets all of them. `source` is the program of `blossom`, compiled to machine code, `plan` its places in the memory, `board` the graph, and the number is how many turns its loops may take. `none` is c = ⊥; then ScaLERQEC stops with an error. `run.source` and `run.graph` are read from the circuit file. The theorems use only the axioms `propext`, `Classical.choice` and `Quot.sound`.

| To judge them, read | |
|---|---|
| the statement: `Source.Rate` | `LerProof/DerivesQuantum.lean` |
| the circuit with its noise, and Born's rule: `Source`, `Source.probability` | `LerProof/Source.lean` |
| the state vector and the matrices of the gates | `ScalerCore/CircuitQuantum.lean`, `ScalerCore/Gates.lean` |
| the graph and its lightest corrections: `Graph`, `Best` | `DecoderProof/Graph.lean` |

The number is an end for the probability of this event. The rules before H-born are in `LerProof/Derives.lean`, and `Derives.sound` proves them. These theorems are for the number of rounds in the circuit, and not for all numbers of rounds.

## The records

`verified/rates/records.py` in the repository has made them. Each one stands for one circuit, with its noise, and for the Lean files that its proof uses. If one of these files changes, a test fails until Lean has checked the theorem again.

The certificates are not in the package. `error_rate(circuit, "blossom on one basis", check=True, directory="proof")` makes both in this folder, and Lean checks them, also for a circuit that has a record. For d = 7 its lower end comes out about 0.6 % smaller than the recorded one, because the record was made with a finer search.

A certificate is a small file. Lean computes the large tables from it, and nothing has to be trusted for that: the tables are data, and the kernel compares every number in them with those that it follows from. A memory with d = 7 and `SD6(1/1000)`:

| end | file | what the kernel reads (`.olean`) | time of Lean |
|---|---|---|---|
| upper | 0.2 MB, `certificate.txt` | 120 MB | 1 minute |
| lower | 2.0 MB, `ways.txt` | 664 MB | 26 minutes |

## Cross-check by measurement

Another method for the same rates, with PyMatching. It is no premise of a theorem, and samples give no bound, whatever their number. For d = 3 and one block, every pattern of the 16 detectors was decoded, so nothing is left to chance there. The column c = ⊥ counts how often the program of `matching` had no answer. Each rate should lie between the proved ends, and it does:

<!-- rates: measured -->
| block, logical qubit | operator | rounds | noise | *measured* | *95 % interval, or all decoded* | *c = ⊥* | proved ends |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `SD6(1/1000)` | *1.18e-3* | *every one of the 65,536 patterns* | *0 of 65,536* | 1.029e-3 to 1.305e-3 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `SD6(1/1000)` | *1.89e-4* | *1.82e-4 to 1.97e-4* | *0 of 1,000,000* | 1.430e-4 to 2.396e-4 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `SD6(1/1000)` | *2.46e-5* | *2.38e-5 to 2.56e-5* | *0 of 1,000,000* | 1.556e-5 to 3.599e-5 |
| `q : Surface(9)`, qubit 0 of 1 | Z̄(q) | 9 | `SD6(1/1000)` | *2.89e-6* | *2.80e-6 to 3.00e-6* | *0 of 1,000,000* | at most 4.949e-6 |
| `q : Surface(13)`, qubit 0 of 1 | Z̄(q) | 13 | `SD6(1/1000)` | *3.05e-8* | *2.95e-8 to 3.17e-8* | *0 of 1,000,000* | at most 8.368e-8 |
| `q : Surface(17)`, qubit 0 of 1 | Z̄(q) | 17 | `SD6(1/1000)` | *2.93e-10* | *2.83e-10 to 3.05e-10* | *0 of 1,000,000* | at most 1.256e-9 |
| `q : Surface(21)`, qubit 0 of 1 | Z̄(q) | 21 | `SD6(1/1000)` | *2.58e-12* | *2.48e-12 to 2.68e-12* | *0 of 1,000,000* | at most 1.642e-11 |
| `q : Surface(3)`, qubit 0 of 1 | X̄(q) | 3 | `SD6(1/1000)` | *1.23e-3* | *every one of the 65,536 patterns* | *0 of 65,536* | 1.049e-3 to 1.401e-3 |
| `q : Surface(5)`, qubit 0 of 1 | X̄(q) | 5 | `SD6(1/1000)` | *1.91e-4* | *1.83e-4 to 1.99e-4* | *0 of 1,000,000* | 1.444e-4 to 2.393e-4 |
| `q : Surface(7)`, qubit 0 of 1 | X̄(q) | 7 | `SD6(1/1000)` | *2.44e-5* | *2.35e-5 to 2.54e-5* | *0 of 1,000,000* | at most 3.628e-5 |
| `q : Surface(9)`, qubit 0 of 1 | X̄(q) | 9 | `SD6(1/1000)` | *2.83e-6* | *2.73e-6 to 2.93e-6* | *0 of 1,000,000* | at most 4.967e-6 |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `SD6(1/10000)` | *1.22e-5* | *every one of the 65,536 patterns* | *0 of 65,536* | 1.128e-5 to 1.267e-5 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `SD6(1/10000)` | *1.94e-7* | *1.91e-7 to 1.97e-7* | *0 of 1,000,000* | 1.738e-7 to 2.092e-7 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `SD6(1/10000)` | *2.42e-9* | *2.33e-9 to 2.52e-9* | *0 of 1,000,000* | at most 2.643e-9 |
| `q : Surface(9)`, qubit 0 of 1 | Z̄(q) | 9 | `SD6(1/10000)` | *2.49e-11* | *2.40e-11 to 2.59e-11* | *0 of 1,000,000* | at most 2.881e-11 |
| `q : Surface(13)`, qubit 0 of 1 | Z̄(q) | 13 | `SD6(1/10000)` | *2.30e-15* | *2.21e-15 to 2.39e-15* | *0 of 1,000,000* | at most 2.938e-15 |
| `q : Surface(17)`, qubit 0 of 1 | Z̄(q) | 17 | `SD6(1/10000)` | *1.71e-19* | *1.64e-19 to 1.78e-19* | *0 of 1,000,000* | at most 2.411e-19 |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `SI1000(1/1000)` | *2.31e-3* | *every one of the 65,536 patterns* | *0 of 65,536* | 1.863e-3 to 2.607e-3 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `SI1000(1/1000)` | *4.89e-4* | *4.70e-4 to 5.09e-4* | *0 of 1,000,000* | 3.018e-4 to 6.817e-4 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `SI1000(1/1000)` | *8.46e-5* | *8.15e-5 to 8.78e-5* | *0 of 1,000,000* | at most 1.531e-4 |
| `q : Surface(9)`, qubit 0 of 1 | Z̄(q) | 9 | `SI1000(1/1000)` | *1.38e-5* | *1.32e-5 to 1.44e-5* | *0 of 1,000,000* | at most 3.220e-5 |
| `q : Surface(3)`, qubit 0 of 1 | Z̄(q) | 3 | `stim.Circuit.generated`, 1/1000 | *7.70e-4* | *every one of the 65,536 patterns* | *0 of 65,536* | 6.707e-4 to 8.420e-4 |
| `q : Surface(5)`, qubit 0 of 1 | Z̄(q) | 5 | `stim.Circuit.generated`, 1/1000 | *1.35e-4* | *1.30e-4 to 1.41e-4* | *0 of 1,000,000* | 1.010e-4 to 1.662e-4 |
| `q : Surface(7)`, qubit 0 of 1 | Z̄(q) | 7 | `stim.Circuit.generated`, 1/1000 | *1.85e-5* | *1.78e-5 to 1.92e-5* | *0 of 1,000,000* | at most 2.577e-5 |
| `q : Surface(9)`, qubit 0 of 1 | Z̄(q) | 9 | `stim.Circuit.generated`, 1/1000 | *2.07e-6* | *1.99e-6 to 2.15e-6* | *0 of 1,000,000* | at most 3.626e-6 |
| `a, b : Surface(3)`, qubit 0 of 1 in each | Z̄(a) ⊗ Z̄(b) | 1, then 3 joined, then 1 | `SD6(1/1000)` | *2.80e-3* | *2.69e-3 to 2.92e-3* | *0 of 1,000,000* | 1.772e-3 to 3.201e-3 |
| `a, b : Surface(5)`, qubit 0 of 1 in each | Z̄(a) ⊗ Z̄(b) | 1, then 5 joined, then 1 | `SD6(1/1000)` | *2.63e-4* | *2.54e-4 to 2.74e-4* | *0 of 1,000,000* | 1.455e-4 to 3.419e-4 |
| `a, b : Surface(7)`, qubit 0 of 1 in each | Z̄(a) ⊗ Z̄(b) | 1, then 7 joined, then 1 | `SD6(1/1000)` | *2.31e-5* | *2.23e-5 to 2.40e-5* | *0 of 1,000,000* | at most 3.455e-5 |
| `a, b : Surface(3)`, qubit 0 of 1 in a | Z̄(a) | 1, then 3 joined, then 1 | `SD6(1/1000)` | *1.85e-3* | *1.77e-3 to 1.93e-3* | *0 of 1,000,000* | 1.283e-3 to 2.058e-3 |
| `a, b : Surface(5)`, qubit 0 of 1 in a | Z̄(a) | 1, then 5 joined, then 1 | `SD6(1/1000)` | *1.79e-4* | *1.72e-4 to 1.86e-4* | *0 of 1,000,000* | 1.134e-4 to 2.305e-4 |
| `a, b : Surface(7)`, qubit 0 of 1 in a | Z̄(a) | 1, then 7 joined, then 1 | `SD6(1/1000)` | *1.65e-5* | *1.59e-5 to 1.71e-5* | *0 of 1,000,000* | at most 2.436e-5 |
| `a, b : Surface(3)`, qubit 0 of 1 in b | Z̄(b) | 1, then 3 joined, then 1 | `SD6(1/1000)` | *1.87e-3* | *1.79e-3 to 1.95e-3* | *0 of 1,000,000* | 1.268e-3 to 2.020e-3 |
| `a, b : Surface(5)`, qubit 0 of 1 in b | Z̄(b) | 1, then 5 joined, then 1 | `SD6(1/1000)` | *1.76e-4* | *1.69e-4 to 1.82e-4* | *0 of 1,000,000* | 1.111e-4 to 2.267e-4 |
| `a, b : Surface(7)`, qubit 0 of 1 in b | Z̄(b) | 1, then 7 joined, then 1 | `SD6(1/1000)` | *1.60e-5* | *1.54e-5 to 1.66e-5* | *0 of 1,000,000* | at most 2.365e-5 |
<!-- end -->
