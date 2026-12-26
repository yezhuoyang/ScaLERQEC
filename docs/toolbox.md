# Smaller tools

`logical_error_rate` answers most questions. The tools on this page do one thing each. They are useful to check a result in another
way, to teach, and to look inside a circuit.

| Tool | Gives |
|---|---|
| [`MonteLERcalc`](#count-failures-montelercalc) | the plain count of failures, and nothing else |
| [`SymbolicLERcalc`](#exact-values-and-polynomials-symboliclercalc) | the exact logical error rate of a small circuit, also as a polynomial in p |
| [`HotspotAnalyzer`](#which-kinds-of-faults-cause-the-failures-hotspotanalyzer) | how often data, hook and measurement errors take part in the failures |
| [`qepg`](#the-error-propagation-graph-qepg) | what every single fault flips |

The examples use one circuit, a repetition code with three qubits:

```python
from scalerqec import SD6NoiseModel, StabCode

code = StabCode(n=3, k=1, d=3)
code.add_stab("ZZI")
code.add_stab("IZZ")
code.set_logical_Z(0, "ZZZ")
code.rounds = 2
code.construct_circuit()
noisy = SD6NoiseModel(0.001).apply(code.stimcirc)
```

## Count failures: `MonteLERcalc`

`MonteLERcalc` counts failures until it has seen `MIN_NUM_LE_EVENT` of them, or until a budget is used up:

```python
from scalerqec.Monte import MonteLERcalc

mc = MonteLERcalc(time_budget=30, samplebudget=500_000)

# A circuit file without noise, with uniform depolarizing noise (SIDNoiseModel)
mc.calculate_LER_from_file(None, "stimprograms/surface/surface5", pvalue=0.001)

# A circuit with the noise that is written in it, any noise that Stim knows
mc.calculate_LER_from_stim_circuit(noisy)  # the repetition code from above

# A StabCode with any noise model
mc.calculate_LER_from_StabCode(code, SD6NoiseModel(0.001))

print(mc.estimate)  # the last result with its 95 % interval
```

Each call prints a summary such as

```
Monte Carlo of SIDNoiseModel, p = 0.001, decoder PyMatching: one run up to 20 logical errors or 500000 shots or 30 s
  LER = 7.243e-04, 95 % interval [4.66e-04, 1.13e-03]: 20 logical errors in 26235 shots, 0.1 s
```

For a code that matching cannot decode, use `MonteLDPC` (BP+OSD), or pass any decoder with
`decoder=...`: `"bposd"`, a sinter decoder, a function that builds one from a detector error model, or an object with a
`decode_batch` method.

## Exact values and polynomials: `SymbolicLERcalc`

For small circuits, ScaLERQEC computes the logical error rate **exactly**, for any noise. If every noise channel has the same error
probability p, it is also available as a polynomial in p:

```python
from scalerqec.Symbolic import SymbolicLERcalc

sym = SymbolicLERcalc()
print(sym.calculate_LER_from_file("stimprograms/small/simple", pvalue=0.001))  # 0.00133244...
print(sym.polynomial())  # -8*p**2/9 + 4*p/3
print(sym.evaluate_LER(0.01))
```

The limit is 22 output bits: observables, and detectors that the decoder uses. A distance-3 surface code with 2 rounds fits. The
number of faults is not limited.

## Which kinds of faults cause the failures: `HotspotAnalyzer`

`HotspotAnalyzer` samples shots, decodes them with your decoder, and looks at the faults in the shots that failed. It reports how
often each fault site, and each kind of fault, was involved. The kinds are the four error types of QStab IR:

| Type | Name | Description |
|------|------|-------------|
| 0 | `data_qubit_error` | on a data qubit before the first CX gate of the circuit, or after the last CX gate of this qubit |
| I | `ghost_error` | on a data qubit in between. The CX gates that it has ahead, in this round or a later one, see the error, and it stays on the qubit |
| II | `hook_error` | on an ancilla with CX gates ahead: it can spread to data qubits |
| III | `measurement_error` | on an ancilla after its last CX gate |

```python
import pymatching
from scalerqec import SIDNoiseModel, qepg
from scalerqec.Analysis.hotspot import HotspotAnalyzer

noisy = SIDNoiseModel(0.01).apply(code.stimcirc)  # the repetition code from above
matcher = pymatching.Matching.from_detector_error_model(
    noisy.detector_error_model(decompose_errors=True)
)

graph = qepg.compile_QEPG(str(noisy))
circuit = qepg.CliffordCircuit()
circuit.compile_from_rewrited_stim_string(str(noisy))
labels = qepg.auto_label(circuit, 3)  # qubits 0, 1 and 2 hold the data

analyzer = HotspotAnalyzer(graph, labels, decoder=matcher)
result = analyzer.analyze(num_shots=1_000_000)
analyzer.print_report(result)
```

The first part of the report:

```
==================================================================================================
  Hotspot Analysis  (1357 logical errors, LER = 0.001357, 1000000 shots)
==================================================================================================
  Category                  Count   P(fire)  P(fire|err)  P(err|fire)     Lift  95 % for P(fire|err)
  ------------------------- -----  --------  -----------  -----------  -------  --------------------
  ghost_error                   6    0.0585       0.8430       0.0195    14.41  0.8226 ... 0.8620
  data_qubit_error              5    0.0490       0.7038       0.0195    14.36  0.6787 ... 0.7280
  hook_error                    8    0.0773       0.0803       0.0014     1.04  0.0664 ... 0.0961
  measurement_error             4    0.0394       0.0354       0.0012     0.90  0.0262 ... 0.0466
```

The *lift* says how much more often a kind of fault occurs in the failing shots than in all shots. Here the errors on data qubits decide.

## The error propagation graph: `qepg`

The QEPG (Quantum Error Propagation Graph) is a binary model of how errors propagate to flip detector outcomes.

<p align="center">
  <img src="../Figures/prop.png" alt="QEPG" width="350"/>
</p>
<p align="center">
  <em>Figure 4: How ScaLERQEC compiles a circuit into a QEPG.</em>
</p>

The first C++ core, `scalerqec.qepg`, shows it directly. It shares no code with the sampling engine, and the tests compare the two.
It is exact but slower: use `scalerqec.sampling` to sample.

```python
from scalerqec import qepg

graph = qepg.compile_QEPG(open("stimprograms/surface/surface3").read())
faults = graph.faults(error_rate=0.001)  # every single fault: place, probability, flipped outputs
print(len(faults["probability"]), "faults at", graph.get_total_noise(), "places")

# Shots with exactly 3 and exactly 5 faults, and shots with random faults
detectors, observable = qepg.return_samples_many_weights_separate_obs_with_QEPG(
    graph, weight=[3, 5], shots=[1000, 1000]
)
detectors, observable = qepg.return_samples_Monte_separate_obs_with_QEPG(
    graph, error_rate=0.001, shot=1000
)
```
