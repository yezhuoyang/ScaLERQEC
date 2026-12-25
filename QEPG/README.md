# QEPG: the C++ code of ScaLERQEC

| Files | Python module | What it is |
|---|---|---|
| `engine/` | `scalerqec._engine` | The sampler behind `scalerqec.sampling`, `scalerqec.rare` and `scalerqec.leakage`. It has its own [README](engine/README.md). |
| `src/`, `bindings.cpp` | `scalerqec.qepg` | The first core of ScaLERQEC, described below. |
| `tests/` | | C++ tests of both, for runs under sanitizers. |

## The first core, `scalerqec.qepg`

A *quantum error propagation graph* (QEPG) says for every place where a fault can happen which detectors and observables
an X, a Y or a Z error there flips. `compile_QEPG(text)` finds it for a circuit in Stim's language.

This module has two jobs today. It keeps the functions that earlier versions of ScaLERQEC documented. And it is a second
opinion on fault propagation: it shares no code with the engine, not even the parser, and the tests compare what every
single fault flips according to this module, to the engine and to Stim. For new programs use `scalerqec.sampling` and
`scalerqec.rare`: they are faster and take any noise and any number of observables.

```python
from scalerqec import qepg

graph = qepg.compile_QEPG(open("stimprograms/small/repetition3r3").read())
graph.get_total_noise()            # the number of fault sites, 33
faults = graph.faults(error_rate=0.001)
faults["bits"][faults["start"][6]:faults["start"][7]]        # what fault number 6 flips: detectors 0 and 1
det, obs = qepg.return_samples_Monte_separate_obs_with_QEPG(graph, error_rate=0.001, shot=100_000, seed=1)
det, obs = qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, weight=[1, 2, 3], shots=[1000] * 3, seed=1)
```

`help(qepg)` and `src/scalerqec/qepg.pyi` describe all functions.

### Fault sites

* **The text has noise.** Then its fault sites are the targets of the noise instructions, in their order. A target of a
  noisy measurement such as `M(0.01)` is a site, too: the flip of its result.
* **The text has no noise.** Then there is one site in front of every qubit of every gate and of every measurement, as the
  circuit is written: `CX 0 1` has two sites, `MPP X0*X1*X2` has three, `R 0` has none. Depolarizing noise with one rate
  at these sites is the noise model of the ScaLER paper (`SIDNoiseModel`).

Noise in the text is never dropped. The functions that give all sites the same noise refuse a text with any other noise
than `DEPOLARIZE1` with one rate. `return_samples_nonuniform_to_numpy` takes the probabilities from the caller, who then
answers for all noise, and `QEPGGraph.faults()` lists the noise of the text, whatever it is.

### What it reads

All Clifford gates, measurements, resets, Pauli noise channels and annotations of Stim 1.15, `REPEAT` blocks, tags,
comments, and Paulis that are controlled by measurement results or sweep bits. Everything else raises `ValueError` with
the number of the line. So does a detector or observable that is random even without noise, because "flipped" has no
meaning for it. The functions that return samples have one column for the observable, so they refuse circuits with several;
`compile_QEPG` and `faults` accept them. Two limits: qubits and observables have numbers below 2^24, and the circuit has
at most 100 million targets after `REPEAT` blocks are unrolled.

### How it works

`clifford.cpp` turns the text into a list of six kinds of operations: rotations by 90 degrees about a Pauli product,
measurements of a Pauli product, resets, Paulis controlled by a result, detectors and observables, and fault sites. Every
Clifford gate is a sequence of rotations, up to Pauli gates, which change no error. `CX` is a rotation about ZX followed
by rotations about Z on the control and X on the target.

`QEPG.cpp` walks once backwards through this list. At every point it knows the set of outputs s(E) that an X or a Z error
E on each qubit would flip from there on, and the set that a flip of each measurement result flips.

| Step back over | Change |
|---|---|
| a rotation about P | s(E) ^= s(P) for every E that anticommutes with P |
| a measurement of P with the result r | s(E) ^= s(flip of r) for every E that anticommutes with P |
| a reset of a qubit | s(E) = nothing for the errors on it |
| P controlled by a result r | s(flip of r) ^= s(P) |
| a detector | is added to the set of each of its results |
| a fault site | the sets of X and Z on its qubit are written down |

If P itself would flip an output at its measurement or at the start of the circuit, this output is random without noise.
The sets are sorted lists, because a fault flips few outputs: `surface25` in `stimprograms/`, with 454,225 fault sites and
46,800 detectors, takes 0.6 s and 46 MB.

`sampler.cpp` draws faults and `LERcalculator.hpp` XORs what they flip into the shot. A shot has its own random stream,
which depends only on the seed and on the number of the shot. `hotspot.cpp` labels the fault sites as data, ghost, hook and
measurement errors for `scalerqec.Analysis.hotspot`.

### Tests

* `tests/test_qepg/test_three_implementations.py` compares the flips of every single fault with the engine and with Stim:
  for 200 random circuits with all gates, noise channels and annotations, and for the 50 smaller circuits in
  `stimprograms/`. With `SCALERQEC_PROGRAM_BYTES=100000000` in the environment it takes all 92 of them, up to `hexagon25`
  with 1,282,897 fault sites, in about 23 minutes and 3 GB of memory.
* `tests/test_qepg` also has the tests of the parser, of the fault sites, of the labels, and of the samplers: these are
  compared with exact probabilities of all output patterns.
* `QEPG/tests/core_tests.cpp` runs without Python:

```bash
cmake -S QEPG -B build/native -DSCALERQEC_SANITIZE=address,undefined
cmake --build build/native --parallel
ctest --test-dir build/native --output-on-failure
```
