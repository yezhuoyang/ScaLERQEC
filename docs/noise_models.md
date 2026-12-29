# Noise models

A noise model turns a noiseless Stim circuit into a noisy one. It works on every Stim circuit: your
own, one that Stim generates, or one that `StabCode` compiles.

This page is about the models that are ready for use. Each of them is a name for a text with a proved specification: `print(SI1000NoiseModel(0.001).written)`
shows it. How to write and prove your own is in [noise.md](noise.md).

```python
import stim
from scalerqec import SD6NoiseModel, SurfaceCode

# A circuit of your own
ideal = stim.Circuit("""
    R 0 1 2
    TICK
    H 0
    TICK
    CX 0 1
    TICK
    CX 1 2
    TICK
    M 0 1 2
""")
print(SD6NoiseModel(0.001).apply(ideal))

# A code of this package
code = SurfaceCode(distance=3)
code.noisemodel = SD6NoiseModel(0.001)
code.construct_circuit()
print(code.stimcirc)
```

The first `print` shows

```text
R 0 1 2
X_ERROR(0.001) 0 1 2
TICK
H 0
DEPOLARIZE1(0.001) 0 1 2
TICK
CX 0 1
DEPOLARIZE2(0.001) 0 1
DEPOLARIZE1(0.001) 2
TICK
CX 1 2
DEPOLARIZE2(0.001) 1 2
DEPOLARIZE1(0.001) 0
TICK
X_ERROR(0.001) 0 1 2
M 0 1 2
```

`apply` returns a new circuit and keeps all noise that is already there. So apply a model once, to a
circuit without noise (`circuit.without_noise()` removes it).

Circuits with T gates are fine, too. A `stim.Circuit` cannot have the instruction `T`, but it can have the tags `S[T]` and `S_DAG[T]`. `logical_error_rate`, `Scaler`, [`scalerqec.leakage`](leakage.md), `cost`, `with_cz` and the noise models read them as T gates.
All other functions need a Clifford circuit and refuse these tags. In a text or a file for `logical_error_rate(text, noise=...)`, write `T 0 1` and `T_DAG 2` if you like. An operation with the tag `ideal`, such as `MPP[ideal] X0*X1` or `S[T ideal] 0`, gets no noise, and nothing is idle while it happens. This is for the perfect measurement at the end of a test.

| Class | Purpose | Source |
|---|---|---|
| `SD6NoiseModel(p)` | "standard circuit-level depolarizing noise" | arXiv:2108.10457 |
| `SI1000NoiseModel(p)` | superconducting qubits: slow and noisy readout | arXiv:2108.10457 |
| `EM3NoiseModel(p)` | hardware that measures pairs of qubits | arXiv:2108.10457 |
| `SIDNoiseModel(p)` | uniform: the same depolarizing noise for every qubit of every operation | |
| `NoiseModel(p, ...)` | your own rates | |
| `CustomNoiseModel(...)` | your own channels, for every kind of operation | |
| `scalerqec.logicalq.noise("...")` | your own rules as a text, with promises that are proved ([noise.md](noise.md)) | |

## The tables

*Depolarizing with p* means: with probability p one of the 3 (one qubit) or 15 (two qubits) Pauli
errors happens, all equally likely. *Flip* means the Pauli error that the operation notices: Z for
`RX` and `MX`, X for the other bases. A *time step* is what lies between two TICKs.

### SD6, standard depolarizing

| Operation | Error | Probability |
|---|---|---|
| two-qubit gate | depolarizing, after the gate | p |
| one-qubit gate | depolarizing, after the gate | p |
| reset | flip, after the reset | p |
| measurement | flip, before the measurement | p |
| qubit without an operation in a time step | depolarizing | p |

The 6 is the number of time steps in the cycle of the paper's honeycomb code. It does not count kinds
of errors. The paper uses the same name for the surface code, where a cycle has 8 steps.

### SI1000, superconducting-inspired

| Operation | Error | Probability |
|---|---|---|
| two-qubit gate | depolarizing, after the gate | p |
| one-qubit gate | depolarizing, after the gate | p/10 |
| reset | flip, after the reset | 2p |
| measurement | flip, before the measurement | 5p |
| qubit without an operation in a time step | depolarizing | p/10 |
| qubit that is not measured or reset in a time step in which others are | depolarizing, on top of the other noise | 2p |

The two-qubit gate of the paper is CZ. Every two-qubit gate gets the noise of one CZ here; your circuit
is not rewritten. Write it with `CZ` and `H` if you want to count the H gates that a CX needs.

You can replace single rates: `SI1000NoiseModel(p, p_meas=2 * p)`. The names are those of `NoiseModel`
below.

### EM3, entangling measurements

| Operation | Error | Probability |
|---|---|---|
| measurement of a pair (`MPP X0*X1`, `MXX`, `MYY`, `MZZ`) | one of the 32 combinations of {I, X, Y, Z} on both qubits with {right, wrong} result, all equally likely | p |
| `MPP` with one qubit | the same with 8 combinations | p |
| one-qubit gate | depolarizing, after the gate | p |
| reset | flip, after the reset | p |
| other measurement | flip, before the measurement | p |
| qubit without an operation in a time step | depolarizing | p |

Stim cannot correlate a Pauli error with a flipped result. The noisy circuit therefore has one more qubit,
the first unused index, which carries the flips of the results. Apply the model to the complete circuit, not to
pieces of it. The version of arXiv:2202.11845 is `EM3NoiseModel(p, p_reset=p/2, p_meas=p/2)`.

### SID, uniform depolarizing noise

| Operation | Error | Probability |
|---|---|---|
| gate or measurement | depolarizing on each of its qubits, before the operation | p |

A two-qubit gate gets two independent one-qubit errors, and idle qubits get none. Resets get none either: an
error in front of a reset would change nothing. This is not a published standard: do not compare its numbers
with SD6 numbers.

`logical_error_rate(circuit, p=0.001)` means this model, and so does every `pvalue` of the older classes. The
noise "uniform" in the tables of [scale.md](scale.md) is another one, see the end of the next section.

### NoiseModel, your own rates

`NoiseModel(p, p_2q=..., ...)` has one parameter per kind of operation. What you leave out has the default.

| Operation | Error | Parameter | Default |
|---|---|---|---|
| two-qubit gate | depolarizing, after the gate | `p_2q` | p |
| one-qubit gate | depolarizing, after the gate | `p_1q` | p |
| reset | flip, after the reset | `p_reset` | p |
| measurement | flip, before the measurement | `p_meas` | p |
| parity measurement (`MPP`, `MXX`, `MYY`, `MZZ`) | the reported result is flipped | `p_meas` | p |
| qubit without an operation in a time step | depolarizing | `p_idle` | 0 |
| qubit that waits while others are measured or reset | depolarizing, on top | `p_resonator_idle` | 0 |

`NoiseModel(p)` is the noise that `stim.Circuit.generated` adds with `after_clifford_depolarization`,
`after_reset_flip_probability` and `before_measure_flip_probability` all equal to p. With the fourth rate of
Stim, `before_round_data_depolarization`, also equal to p it is the noise "uniform" in the tables of
[scale.md](scale.md): the data qubits are depolarized once more at the beginning of every round. The function
`uniform` in `benchmark/scale.py` writes this noise into other circuits, such as those of qLDPC codes.

With `p_after_meas` the measurement becomes that of arXiv:2302.02192: the reported result is flipped with `p_meas`,
and the measured qubits are depolarized with `p_after_meas` afterwards. This gives two more published models:

| Model of arXiv:2302.02192 | Here |
|---|---|
| UniformDepolarizing | `NoiseModel(p, p_idle=p, p_after_meas=p)` |
| SI1000 with `MZZ` | `SI1000NoiseModel(p, p_after_meas=p)` |

### CustomNoiseModel, your own channels

Here every kind of operation gets the channels that you write, in the words of Stim. The keys are the names of gates, or the classes
"one-qubit gate", "two-qubit gate", "reset", "measurement" and "parity measurement". A name goes before its class.

```python
from scalerqec import CustomNoiseModel

noise = CustomNoiseModel(
    after={"two-qubit gate": "DEPOLARIZE2(0.003)", "one-qubit gate": "DEPOLARIZE1(0.0003)", "reset": "FLIP(0.002)"},
    before={"M": "X_ERROR(0.005)"},
    wrong={"M": 0.01},                                             # the reported result is flipped
    idle={"measurement": "Z_ERROR(0.02)", "any": "Z_ERROR(0.001)"},   # longer while others are measured
)
print(noise.apply(ideal))
```

`FLIP(p)` is the Pauli error that a reset or a measurement in one basis notices. Gates and `MPP` have no such error, so name the Pauli there. A channel for one qubit hits
every qubit of an operation. An operation without a rule is an error, so that none is forgotten: write `""` if it has no noise. `MR` is a measurement and a reset, and needs a
rule for both, or one for its name. Heralded errors cannot be here, because they add results to the circuit. Write them as [a text](noise.md#errors-that-report-themselves).

## What TICKs mean

Idle noise depends on which operations happen at the same time. Only the TICKs say that, so put one after
every layer of simultaneous operations.

* A qubit that has no operation in a time step gets idle noise, in front of the TICK that ends the step.
  All qubits that have an operation anywhere in the circuit count.
* **A circuit without TICKs gets no idle noise**, only a warning. The model does not guess the layers.
* Two TICKs in a row enclose a time step in which all qubits wait.
* The step after the last TICK gets none, because nothing is measured after it. So apply a model to the
  complete circuit, not to a piece that you want to continue.
* `apply(circuit, idle_qubits=range(code.n))` gives idle noise to these qubits only, for example if a paper lets only the data qubits
  wait with noise, or if a reference qubit is perfect.
* If a qubit has two operations in one time step, there is too little idle noise, and you get the same warning. A measurement and a
  reset after it count as two operations, because a TICK between them is often forgotten. `MR` is one, and so are both in a program
  of LogicalQ, where `tick` says what a time step is.
* A time step may cross the border of a `REPEAT` block. Loops stay loops, however long they are.

`StabCode` and Stim's generated circuits have TICKs in the right places.

**Compare equal cycles.** How many steps a round has changes the idle noise. By default `StabCode` measures
and resets an ancilla in one step (`MR`), as Stim's generated circuits do. A round of the surface code then
has 7 steps. The paper measures and resets in separate steps, which makes 8. For that, set

```python
code.separate_reset = True
code.construct_circuit()
```

In your own circuit, replace `MR a` by `M a`, `TICK`, `R a`. The difference is large for SI1000, because
the data qubits then wait twice in each round. Logical error rates of `SurfaceCode(d)` with d rounds at
p = 0.001 (PyMatching, 24 million shots each, relative standard error at most 1 %):

| | SD6, 7 steps | SD6, 8 steps | SI1000, 7 steps | SI1000, 8 steps |
|---|---|---|---|---|
| d = 3 | 2.27e-3 | 2.70e-3 | 2.48e-3 | 3.49e-3 |
| d = 5 | 5.27e-4 | 7.19e-4 | 5.24e-4 | 9.72e-4 |

## qLDPC and other CSS codes

`scalerqec.QEC` writes the noiseless memory experiment for every CSS code, from its check matrices or by name. The models work on
it as on every other circuit:

```python
from scalerqec import NoiseModel, SD6NoiseModel, SI1000NoiseModel
from scalerqec.QEC import bicycle_code, css_memory

circuit = bicycle_code("[[72,12,6]]").memory(rounds=6)
sd6 = SD6NoiseModel(0.001).apply(circuit)

steane = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
circuit = css_memory(steane, steane, rounds=3, common_readout=True)
si1000 = SI1000NoiseModel(0.001).apply(circuit)
```

These circuits have a TICK after every time step. By default every ancilla is reset just before its first gate and measured just after its
last one, while other checks still have their gates. This is good for models without a long readout, such as SD6. With
`common_readout=True` all ancillas are measured and reset in one step of their own, in which the data qubits wait. Take this for SI1000 and
everything else with `p_resonator_idle`; otherwise a readout disturbs the qubits whose gates go on, in nearly every step. `apply` warns you
then, because this matters: with SI1000 at p = 0.001 and 6 rounds, [[72,12,6]] fails in 2.4e-3 of the shots with the default readout, and in
4.7e-4 with the common one (memory in the basis X, checks of this basis only). [scale.md](scale.md) has more about these circuits and about
the decoders for them.

[codes.md](codes.md) is about more families of codes, and about `code.code_capacity` and `code.phenomenological`, which have no gates.

## Noise that is no table of rates

The methods of this package work with every circuit that Stim can read, so any noise will do that you can write into a circuit. Two
common kinds need only a small step.

**Phenomenological noise.** All gates are perfect. Between two rounds every data qubit has an error with probability p, and every result
is flipped with probability p:

```python
circuit = bicycle_code("[[72,12,6]]").memory(rounds=6, common_readout=True)
phenomenological = NoiseModel(0, p_resonator_idle=0.01, p_meas=0.01).apply(circuit)
```

**Code capacity.** The data qubits have errors once, and nothing else goes wrong. The first instruction resets the data qubits, so the
errors come second:

```python
import stim

circuit = bicycle_code("[[72,12,6]]").memory(rounds=1)
circuit.insert(1, stim.CircuitInstruction("DEPOLARIZE1", range(72), [0.02]))
```

**All other kinds.** Go through the circuit and write the noise next to the operations. Here every pair of qubits has a rate of its own:

```python
import numpy as np

rng = np.random.default_rng(1)
rate = 0.001 * np.exp(0.5 * rng.normal(size=(144, 144)))  # your measured rates

noisy = stim.Circuit()
for operation in bicycle_code("[[72,12,6]]").memory(rounds=6).flattened():
    if operation.name in ("M", "MX"):  # a flipped result
        noisy.append("X_ERROR" if operation.name == "M" else "Z_ERROR", operation.targets_copy(), 0.002)
    noisy.append(operation)
    if operation.name == "CX":
        for control, target in operation.target_groups():
            noisy.append("DEPOLARIZE2", [control, target], rate[control.value, target.value])
```

| Noise | What to write | Example in `benchmark/scale.py` |
|---|---|---|
| biased: phase flips are more frequent | `PAULI_CHANNEL_1(px, py, pz) 0 1 2`, and `PAULI_CHANNEL_2` with 15 probabilities | `biased` |
| a rate of its own for every place, for instance from a calibration | one instruction for every qubit or pair | `own_rates` |
| correlated errors, for instance crosstalk between gates | `E(p) X1 X2 X5 X6`, and `ELSE_CORRELATED_ERROR` for errors that exclude each other | `crosstalk` |
| erasure: a qubit is lost, and this is noticed | `erase(p)` in [a noise model as a text](noise.md#errors-that-report-themselves). By hand: `HERALDED_ERASE(p) 3`, then `DETECTOR[herald] rec[-1]`, so that the decoder sees it | `erasure` |
| leakage: a qubit leaves the states 0 and 1, and gates fail until it is reset | `LEAKAGE(p) 3` and more, in a text that Stim cannot read | `leakage`, and [leakage.md](leakage.md) |

The functions in `benchmark/scale.py` write these kinds of noise into any memory experiment and return it as text. They must be told which
qubits are the data qubits, because the noise of the data comes once in every round. In the main folder of the repository:

```python
from benchmark import scale

circuit = bicycle_code("[[72,12,6]]").memory(rounds=6)
with_losses = scale.erasure(circuit, 0.02, range(72))
```

Two things to know:

* The herald of an erasure is a new measurement result. So the `rec[-5]` of all detectors that come later and look further back must
  be counted again. A noise model with `erase(p)` does this, and so does `scale.with_noise`, which all these functions use.
* **The decoder must be able to use what it is told.** It always gets the error model of your noisy circuit, with all rates, biases and
  correlations. BP+OSD uses all of it. PyMatching treats the parts of an error as independent errors: heralds tell it nothing, and it does
  not know that a Y error is an X and a Z error at the same time. With `decoder="correlated"` it decodes twice, and the second time it uses
  what it has found before. This is the default for circuits with heralds. It matters: a surface code of distance 5 with the noise
  `erasure` of `benchmark/scale.py` at p = 0.02 fails in 1.2 % of the shots without it, and in 0.18 % with it. If your noise has many
  single errors that PyMatching cannot correct and BP+OSD can, then BP+OSD is the default ([scale.md](scale.md#decoders)).

## Exact rules for special instructions

* `MR`, `MRX`, `MRY` are one operation with the error of the measurement before it and that of the reset
  after it. In SID it gets one error.
* `CX 0 1 1 2` is two gates, one after the other. The error of the first comes before the second.
* `CX rec[-1] 3` and other Paulis with a classical control only change the Pauli frame in software. They
  have no noise and take no time: qubit 3 idles.
* `SPP` and `SPP_DAG` on one or two qubits count as one gate. On more qubits, the gates into which Stim
  decomposes them are charged.
* `MPAD`, annotations and noise take no time.
* SD6 and SI1000 have no rule for parity measurements, and EM3 has none for two-qubit gates. They refuse
  such circuits instead of guessing. (SI1000 accepts them with `p_after_meas`.)
* `disable_error("MEASUREMENT")` switches off one kind of noise; also `"RESET"`, `"CNOT"`, `"CZ"`, `"H"`,
  `"P"` (S and S_DAG), `"X"`, `"Y"` and `"Z"`.

## Changing p

All rates that you did not give by hand follow `error_rate`:

```python
from scalerqec import SI1000NoiseModel

model = SI1000NoiseModel(0.001, p_meas=0.01)
model.error_rate = 0.002
print(model.rates)
# {'p_1q': 0.0002, 'p_2q': 0.002, 'p_meas': 0.01, 'p_reset': 0.004, 'p_idle': 0.0002, 'p_resonator_idle': 0.004}
```

To see many values of p from one simulation, use a method that scales all rates together, such as
`LinearNoiseModel` or `rare.ladder`.

## Reference numbers

To compare your own noise injection with ours: Stim's `surface_code:rotated_memory_z` (7 steps per round)
with d rounds at p = 0.003, decoded by PyMatching, 1 million shots each. The noise was added by a separate
program that does not use this package, and the tests compare the package with these numbers.

| | d = 3 | d = 5 |
|---|---|---|
| SD6 | 1.835e-2 ± 1.3e-4 | 1.219e-2 ± 1.1e-4 |
| SI1000 | 2.035e-2 ± 1.4e-4 | 1.321e-2 ± 1.1e-4 |

## Numbers from version 1.1.0 and earlier

They are not comparable. SD6 had no idle noise. SI1000 had the reset error p instead of 2p and no noise on
qubits that wait for others. And the circuit of `SurfaceCode(d)` had circuit distance ⌈d/2⌉ instead of d. The
first two make the logical error rate too small and the last makes it too large, so they partly cancel. At
p = 0.001, with d rounds:

| | SD6, d = 3 | SD6, d = 5 | SI1000, d = 3 | SI1000, d = 5 |
|---|---|---|---|---|
| 1.1.0 | 5.9e-3 | 8.6e-4 | 6.9e-3 | 1.3e-3 |
| now (7 steps) | 2.3e-3 | 5.3e-4 | 2.5e-3 | 5.2e-4 |
