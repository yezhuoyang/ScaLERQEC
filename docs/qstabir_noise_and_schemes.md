# Codes and circuits: StabCode, QStabIR and the four extraction schemes

`StabCode` turns the checks and logical operators of a stabilizer code into a Stim circuit: a memory
experiment with detectors and observables. This guide says which circuit you get and how well it protects
the code. The noise has [its own guide](noise_models.md).

## Define a code

```python
from scalerqec import SD6NoiseModel, StabCode
from scalerqec.QEC import circuit_distance

code = StabCode(n=7, k=1, d=3)  # Steane's code
for check in ["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"]:
    code.add_stab(check)
code.set_logical_Z(0, "ZZZZZZZ")
code.scheme = "Flag"
code.rounds = 3
code.noisemodel = SD6NoiseModel(0.001)
code.construct_circuit()

print(code.stimcirc)                    # a stim.Circuit, for any tool that reads one
print(circuit_distance(code.stimcirc))  # 3
```

Ready-made are `RepetitionCode(d)`, `SurfaceCode(d)`, `steaneCode()`, `ShorCode()` and, for a CSS code from
two binary matrices, `cssCode(n, k, d)`.

| Setting | Meaning | Default |
|---|---|---|
| `scheme` | `"Standard"`, `"Flag"`, `"Shor"` or `"Knill"`, see below | `"Standard"` |
| `rounds` | rounds of syndrome extraction | 3d, for the two families d |
| `basis` | `"Z"` or `"X"`: preparation and readout of the data qubits | `"Z"` |
| `noisemodel` | noise that `construct_circuit()` adds | none |
| `separate_reset` | reset the ancillas in a time step of their own instead of `MR` | `False` |

Every change of a setting or of the code discards the circuit. Call `construct_circuit()` again. Call it also
after a change inside the noise model (`code.noisemodel.error_rate = 0.002`): the code does not notice that one.
The distance `d` that you declare is not checked there; `IRAnalyzer` below does that.

## The experiment

1. All data qubits are prepared in the state 0 of the basis.
2. All checks are measured, `rounds` times.
3. All data qubits are measured in the same basis. The outcomes give the logical operators of this basis.

`code.show_IR()` prints it in QStabIR. For the three-qubit repetition code with two rounds:

```text
c0 = Prop[r=0, s=0] ZZI        check 0 in round 0
d0 = Parity c0                 a detector: 0 without faults
c1 = Prop[r=0, s=1] IZZ
d1 = Parity c1
c2 = Prop[r=1, s=0] ZZI
d2 = Parity c0 c2              the same check in two rounds
c3 = Prop[r=1, s=1] IZZ
d3 = Parity c1 c3
DataMeasure Z                  outcomes m0, m1, m2
d4 = Parity c2 m0 m1           the check from the data qubits
d5 = Parity c3 m1 m2
o0 = Parity m0 m1 m2           observable 0: logical Z of logical qubit 0
```

What the logical error rate of this circuit means:

* It is the probability that at least one logical outcome differs from the answer of the decoder **at the end of all rounds**, not per round.
* `basis = "Z"` only sees errors that flip logical Z. A code that must keep every state needs the runs with
  `basis = "Z"` and `basis = "X"`. For a CSS code, logical X follows from logical Z; for others, use
  `set_logical_X`.

**Some codes are refused.** The preparation and the readout protect logical Z only through checks of pure Z
type. If logical Z acts on a qubit without such a check, one flipped readout flips the outcome unnoticed, and
the experiment says nothing about the code. This is so for the five-qubit code and for the repetition code
with `basis = "X"`. `construct_circuit()` raises `ValueError` then. If you want the circuit anyway, declare
`d = 1`.

## The four schemes

(These are the schemes of `StabCode`, for any stabilizer code. Every CSS code of `scalerqec.codes` and every `Program` have more of them, also schemes that you write yourself: [schemes.md](schemes.md).)

In Standard, Flag and Shor all checks run in parallel. A round prepares the ancillas, couples them to the
data in layers, undoes the preparation and measures them. Every layer is one time step with a TICK behind it,
and no qubit is used twice in a time step.

| Scheme | For a check of weight w |
|---|---|
| Standard | one bare ancilla |
| Flag | an ancilla and a flag qubit; the flag sees X faults on the ancilla |
| Shor | w ancillas in a cat state, one per data qubit |
| Knill | no check of the data: they are teleported into a fresh block in every round, through n Bell pairs that were encoded by measuring all checks on one half of them. 3n qubits, and an ancilla per check |

Time steps per round (one more with `separate_reset`) and number of qubits:

| Code | Standard | Flag | Shor | Knill |
|---|---|---|---|---|
| `RepetitionCode(5)` | 3 steps, 9 qubits | 7, 13 | 7, 13 | 8, 19 |
| `SurfaceCode(3)` | 7 steps, 17 qubits | 9, 25 | 11, 33 | 12, 35 |
| `SurfaceCode(5)` | 7 steps, 49 qubits | 9, 73 | 11, 105 | 12, 99 |
| `steaneCode()` | 10 steps, 13 qubits | 12, 19 | 14, 31 | 15, 27 |
| `ShorCode()` | 12 steps, 17 qubits | 14, 25 | 18, 33 | 17, 35 |

Nothing is post-selected. The outcomes of flags and cat states are detectors, so the decoder has to use them.
Many of these errors flip more than two detectors. Matching cannot use all of that; belief propagation with
ordered statistics decoding (`decoder="bposd"`) can.

**Circuit distance** is the smallest number of faults that flips a logical outcome without any detector
noticing it. If it is D, the logical error rate falls at best like p^⌈D/2⌉ for small p. So D counts, not the
distance of the code, and D = 2 is no better than D = 1. All values below are exact, with idle noise, and the
same in both bases:

| Code | Standard | Flag | Shor | Knill |
|---|---|---|---|---|
| `RepetitionCode(d)`, d = 2 … 7 (Z basis) | d | d | d | d |
| `SurfaceCode(d)`, d = 2 … 7 | d | d | d | d |
| `steaneCode()` | **2** | 3 | 3 | **2** |
| `ShorCode()` | 3 | 3 | 3 | 3 |

**How Knill gets its distance.** For every Pauli operator P, P* on one half of the Bell pairs times P on the
other half is 1. So it is enough to measure the checks on one half, with the circuit of Standard. The outcomes
are random. Each of them is compared with the Bell measurements of its own round and of the next one, so a wrong
one is noticed like any wrong check. Nothing is post-selected here either. The data wait while the pairs are made,
which costs: with SD6 noise at p = 0.001, `SurfaceCode(5)` with 5 rounds fails with probability 0.026, and with
Standard 5.0e-4. (Up to version 1.1.0 the pairs came from an encoding circuit that nothing checked. The circuit
distance was 1 for every code, and larger codes were worse.)

## The order of the gates

A fault on an ancilla in the middle of its gates spreads to the data qubits that come later (a hook error).
If these lie along a logical operator, the circuit distance is smaller than the code distance.

* `SurfaceCode` has an order for X checks and another one for Z checks, so that it keeps the full distance in
  both bases. With the same order for all checks, d = 3, 5, 7 fall to 2, 3, 4.
* For your own code, give the order in which the ancilla meets the data qubits:
  `code.add_stab("XXXXXXIII", order=[0, 3, 1, 4, 2, 5])`.
* Without an order, a scheduler packs the gates into few layers. The outcomes are right, but nobody looked at
  the hook errors. For example, the checks of `SurfaceCode(5)` without orders give circuit distance 4 in the
  Z basis and 3 in the X basis.
* To plan the layers yourself, override `_build_cx_schedule` in a subclass and fill `self._cx_schedule`, a
  list of layers of `(control, target)`. A schedule that mixes up two checks is refused.

So measure the circuit distance of your own codes:

```python
from scalerqec.QEC import distance_bounds

code.scheme = "Standard"
code.construct_circuit()
print(circuit_distance(code.stimcirc))  # 2: hook errors of the bare ancillas
print(distance_bounds(code.stimcirc))   # (2, 2): proven from both sides
```

`circuit_distance` works on every noisy Stim circuit. The result is exact for circuits that matching can
decode, and for distances up to 4 if there are at most 4000 different faults (for typical qLDPC codes up to 6).
If it is only an upper bound, you get a warning, and `distance_bounds` gives the range.

## Check a code

```python
from scalerqec.QEC import IRAnalyzer

ok, lines = IRAnalyzer(code).validate()
print(ok)     # True
print(lines)  # ['[PASS] Commutation', '[PASS] Logical operators', '[PASS] Rounds', '[PASS] Distance']
```

The distance is found by trying all Pauli operators. That is done up to n = 15; for larger codes the line
says `[SKIP]`. `LogicalOperatorAnalyzer` finds logical X operators and tells you whether H or S on every
qubit is a logical gate, with signs.

## One simulation, a whole curve

`LinearNoiseModel` scales all noise rates together and gives the logical error rate for many p at once, with measured intervals that hold together with the confidence that you name
([guide](general_noise_usage.md)). One decoder is used for all p, so make it for the smallest one.

```python
from scalerqec import LinearNoiseModel
from scalerqec.decoding import Decoder

code.scheme = "Flag"
code.noisemodel = SD6NoiseModel(0.01)
model = LinearNoiseModel.from_stabcode(code)
decoder = Decoder(model.circuit_at(0.002), "bposd")
result = model.sample_until_accuracy(
    decoder, [0.002, 0.005, 0.01],
    relative_error=0.25, confidence=0.99, max_seconds=60, seed=260927,
)
print(result.status, "after", result.shots, "random shots")
for e in result.estimates:
    print(f"p = {e.p:g}: {e.ler:.3e}, between {e.lower:.3e} and {e.upper:.3e}")
```

`python -m examples.qstabir_noise --scheme Flag --output myresults_flag` runs it for each scheme and can
compare with direct simulation.

## More that a compiled code can do

* `code.label_noise()` says for every noise location whether it is a data, ghost, hook or measurement error,
  and to which round and check it belongs. (Standard, Flag and Shor.)
* `code.to_qiskit()` gives the noiseless circuit for Qiskit, with the registers `data`, `anc` and `c`. A TICK
  becomes a barrier. Needs `pip install scalerqec[qiskit]`.
* `code.circuit` is the circuit in the form of the first C++ core, which knows one observable only. It is None
  if there is no such form, and `code.legacy_backend_error` says why. `code.stimcirc` always works.

## How the circuits are tested

* On random stabilizer codes, Stim's flow checker shows that a round measures exactly the given checks and
  changes nothing else. For Knill this means: everything that commutes with the checks arrives in the new block
  (false positive probability at most 2⁻²⁵⁶).
* All detectors and observables are deterministic, on 25 random codes per scheme.
* The circuits of `RepetitionCode` and `SurfaceCode` are those of Stim's generator, step by step. (The surface
  code is mirrored at the diagonal.)
* The circuit distances are compared with trying all subsets, on 600 random sets of faults.
* What every single fault flips is compared with an independent replay, for each scheme (repetition code).
