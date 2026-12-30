# Magic state cultivation

A quantum computer needs T gates, and codes give Clifford gates only. The missing piece is a magic state, T|+⟩, of very low error. Cultivation (Gidney, Shutty and Jones,
[arXiv:2409.17595](https://arxiv.org/abs/2409.17595)) grows one: a single physical qubit brings the state into a small color code, the logical operator whose value the state has is measured
several times, the code grows, and so on. Whenever a detector fires, everything begins again.

Such a protocol fails once in a million or a billion kept shots, and it is no Clifford circuit. ScaLERQEC writes it in a few lines, and calculates its error rate **with the true T gates**, in seconds:

```python
from scalerqec import Program, SD6NoiseModel, cultivate, logical_error_rate

p = Program()
cultivate(p, distances=(3, 5))            # T|+> in the color code with d = 3, then in the one with d = 5
answer = logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=60, workers=8)
print(answer)                             # the logical error rate of the kept shots
print(answer.kept)                        # and their share
print(p.cost())                           # qubits and time steps
```

`diagram(p)` draws the protocol and the code at each stage: [an example](https://yezhuoyang.github.io/ScaLERQEC/diagrams/cultivation.html).

## Your own protocol

`cultivate` consists of four commands of `Program`. This is the same by hand, and every line can be changed:

```python
from scalerqec import codes

p = Program()
a = p.block(codes.color_code(3), "T")     # one physical T gate, and the rest of the block around it
p.idle(2, scheme="superdense")            # two rounds of all checks
p.check("T", a, times=2)                  # measure the logical operator (X + Y) / sqrt(2) twice
p.grow(a, codes.color_code(5))            # go on with a larger code
p.idle(2, scheme="superdense")
p.check("T", a, times=2, scheme="shor(3)")
p.postselect("detectors", "end")          # any detection event discards the shot
```

| Command | What it does |
|---|---|
| `p.block(code, "T")` | brings T\|+⟩ into a code whose X checks are its Z checks, such as `codes.color_code(d)`. `"S"` brings in S\|+⟩, for a Clifford circuit |
| `p.check("T", a, times=2, scheme=...)` | measures the logical operator whose value the state has: T gates on all data qubits, a check of weight n, and the inverse gates. `"shor"` uses a cat state that is verified, `"shor(3)"` verifies three pairs of its qubits, `"flag"` one ancilla with flags, and you can write your own [scheme](schemes.md). `p.check("Y", a)` does the same for S\|+⟩, and `p.check("ZZ", a, b)` for any product of logical operators |
| `p.grow(a, code)` | goes on with a larger code around the old one. The new qubits begin in Bell pairs, or in 0 and + for codes such as the surface code, so that many of the new checks are certain in the first round |
| `p.postselect("detectors", "end")` | discards a shot if a detector of the program so far fires, or one of the perfect measurement of all checks that ends the test |

`p.circuit()` has the whole circuit with tags `S[T]` and `S_DAG[T]` for the T gates, so Stim can draw it.

**What is proved.** `grow` is refused unless every logical operator of the old code continues in the new one, for the states that the new qubits have. All detectors come from following each known operator through the
circuit, with S in the place of T.

**What is tested.** Before a program with T gates is used, its true circuit is simulated 256 times without noise, with random outcomes of the first checks: no detector and no observable may change.

**Signs.** With T gates, it matters whether a check has the value +1 or −1. So before the first check of the state, Pauli gates that depend on the outcomes set all of them to +1, as `CX rec[-3] 7`. They need no time and have no noise.

## Which protocol is best?

At a noise of 0.001 (SD6), with true T gates. Each number takes less than a minute, and those for d = 3 a few seconds. The error rate and the share of kept shots belong together: a protocol that discards more is often better in what it keeps.

| `cultivate(p, ...)` | d = 3: error rate | kept | d = 3, then 5: error rate | kept |
|---|---|---|---|---|
| **default**: two rounds, two checks with a cat state | **1.82e-6** | 72.2 % | **6.2e-9** | 22.5 % |
| `rounds=1` | 1.35e-5 | 79.4 % | 1.39e-7 | 33.4 % |
| `rounds=3` | 1.79e-6 | 65.7 % | 1.31e-8 | 15.6 % |
| `times=1` | 8.24e-5 | 76.5 % | 2.15e-6 | 30.9 % |
| `times=3` | 1.20e-6 | 68.1 % | 1.85e-8 | 16.8 % |
| `scheme="standard"`: one ancilla for a check of the code | 2.18e-6 | 75.3 % | 1.74e-8 | 24.1 % |
| `scheme="flag"` | 1.85e-6 | 68.4 % | 1.46e-8 | 16.0 % |
| `check="shor"`: one pair of the cat state is verified | 1.82e-6 | 72.2 % | 1.41e-8 | 22.8 % |
| `check="shor(3)"`: three pairs | 1.82e-6 | 70.6 % | 6.3e-9 | 22.0 % |
| `check="flag"` | 2.82e-6 | 69.4 % | 1.02e-7 | 15.5 % |
| `check="standard"`: one ancilla for the logical operator | 2.00e-5 | 72.7 % | 4.99e-6 | 18.3 % |

The default takes `"shor"` for d = 3 and `"shor(3)"` from d = 5 on. The rows for d = 3, then 5 change this one thing: those above `check=` have `check="shor"`, so compare them with 1.41e-8.

This is what such a table is good for:

- **One round of checks is not enough.** Its first outcomes are random after an injection or a growth, so a flipped readout stays unnoticed.
- **One check of the state is not enough** either: a flipped outcome of it is one fault, and the injected state differs from the intended one with a probability of the order of p.
- **The cat state must be verified better for d = 5.** With one compared pair, two faults can spread to more errors than the code sees. Three pairs halve the error rate and cost nothing here, because the ancillas are free at this time.
- **Checking three times** does not pay for d = 5: more shots are lost, and the last check adds faults of its own.
- **S gates do not show everything.** With one ancilla for the logical operator, the test with S in the place of T gives 1.59e-6 for d = 3, as good as the default. The true value is 13 times as high: a fault on the ancilla spreads to half of the
  logical operator, which does nothing to S|+⟩ but spoils T|+⟩. A direct simulation of the T gates confirms it (1.15e-4 at p = 0.003, both ways).

At other strengths of the noise:

| Noise | d = 3: error rate | kept | d = 3, then 5: error rate | kept |
|---|---|---|---|---|
| SD6, p = 0.002 | 1.5e-5 | 52.1 % | 1.80e-7 | 5.1 % |
| SD6, p = 0.001 | 1.82e-6 | 72.2 % | 6.2e-9 | 22.5 % |
| SD6, p = 0.0005 | 2.24e-7 | 85.0 % | 2.95e-10 | 47.4 % |
| SD6, p = 0.0002 | 1.42e-8 | 93.7 % | 1.00e-11 | 74.2 % |
| SD6, p = 0.0001 | 1.75e-9 | 96.8 % | 1.02e-12 | 86.1 % |
| SI1000, p = 0.001 | 4.9e-5 | 54.4 % | 1.51e-6 | 6.1 % |
| SI1000, p = 0.0005 | 5.8e-6 | 73.7 % | 4.8e-8 | 24.5 % |

The rows for SI1000 have `common_readout=True`: all ancillas are measured together, because waiting for a measurement costs much there.

## Published circuits

[stimprograms/cultivation](../stimprograms/cultivation/README.md) has the circuits of the paper, and two with T gates. For the twelve circuits of the authors, with S gates in the place of T gates, all sampled error rates agree
with ours. The authors needed between 182 and 1.2 million core seconds for each of them. The exact sums take 0.1 s for d = 3, and half a minute for d = 5.

With true T gates, an independent calculation with exact values exists ([arXiv:2609.18922](https://arxiv.org/abs/2609.18922)):

| Circuit | ScaLERQEC | time | published |
|---|---|---|---|
| d = 3, p = 0.001 | 8.990e-7 [8.981e-7, 9.004e-7] | 2.6 s | 8.98279e-7 |
| d = 5, p = 0.001 | 3.35e-9 [3.31e-9, 3.72e-9] | 38 s, 8 processes | 3.32843e-9 |

**S gates are a poor stand-in for T gates.** For this circuit with d = 5, the error rate with S gates is 3.08e-10, and with T gates 10.8 times as high. A fault that turns S into something else is noticed more often. Many publications give numbers for S.
Both values are exact, so the ratio is, too, and it grows quickly as the noise gets weaker:

| p | 0.002 | 0.001 | 0.0005 | 0.0002 | 0.0001 |
|---|---|---|---|---|---|
| T / S for d = 3 | 1.9 | 2.6 | 4.0 | 8.0 | 14.7 |
| T / S for d = 5 | 4.9 | 10.8 | 30.2 | 144 | 495 |

Any noise model can be put on such a circuit. In a file, mark the operations that belong to the test and not to the protocol with the tag `ideal`: `MPP[ideal] X0*X1`, `S_DAG[T ideal] 0 1 2`.

**How a circuit of your own should end.** The state has to be tested in a way that is right for T|+⟩. Measuring the logical Y at the end is right for S|+⟩ only. The best end is a second copy of the last check, with all its gates and measurements
marked `ideal`, and then the checks of the code. For the published circuit with d = 3 it is

```text
S_DAG[T ideal] 0 3 7 9 10 12 13
MPP[ideal] X0*X3*X7*X9*X10*X12*X13
S[T ideal] 0 3 7 9 10 12 13
OBSERVABLE_INCLUDE(0) rec[-1]
MPP[ideal] X0*X3*X7*X10 X3*X7*X9*X12 X7*X10*X12*X13 Z0*Z3*Z7*Z10 Z3*Z7*Z9*Z12 Z7*Z10*Z12*Z13
DETECTOR rec[-6]
DETECTOR rec[-5]
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
```

So the outcome of the logical operator is the observable, and each check of the code is a detector. The call is `logical_error_rate(file, postselect="detectors")`. Use T and T_DAG on the same qubits as the last check of your circuit does.
A single T gate on the logical operator followed by a measurement is right as well, but it splits errors up in so many ways that for d = 5 the interval stays very wide.

## The way out

A color code with d = 5 cannot keep the state for long, so the last stage moves it to a large code, and does so fast. No detector discards a shot there: too many would fire. Instead the decoder decides whether it is sure.
`gap_below(dB)` discards a shot if another logical outcome is less than so many decibels less likely than the predicted one:

```python
from scalerqec import gap_below

p = Program()
a = cultivate(p, (3,), "S", postselect=False)
p.postselect("detectors")                 # everything so far: any detection event discards
p.grow(a, codes.color_code(7))
p.idle(3, scheme="superdense")            # three rounds in the large code
p.postselect(gap_below(20))               # and here the decoder must be sure: 20 dB are a factor of 100
answer = logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=30, workers=3)
```

This gives an error rate of about 1.2e-3 within 10 %. The more sure the decoder must be, the fewer shots fail: the rows from 40 dB on need several minutes.

Instead of growing, the state can also be moved by lattice surgery into a surface code: `b = p.block(codes.surface_code(5), "+")`, `p.surgery("ZZ", a, b, rounds=3)`, `p.measure(a, "X")`. Both work with BP+OSD, the default for
these circuits. With S gates only, because the decoder needs a Clifford circuit.

For SD6 at p = 0.001, the whole way from the physical S gate through the color code with d = 3 to the large code:

| Shots are discarded below | grown to a color code, d = 7: error rate | kept | surgery to a surface code, d = 5: error rate | kept |
|---|---|---|---|---|
| nothing after d = 3 | 5.0e-3 | 76.6 % | 1.0e-2 | 76 % |
| 10 dB | 1.9e-3 | 75.8 % | | |
| 20 dB | 1.2e-3 | 74.5 % | 1.7e-3 | 71 % |
| 30 dB | 1.1e-4 [0.9e-4, 1.4e-4] | 68.4 % | | |
| 40 dB | 2.6e-5 [1.7e-5, 4.1e-5] | 62.4 % | 2.1e-5 [0.7e-5, 4.9e-5] | 52 % |
| 50 dB | 1.3e-5 [0.6e-5, 2.5e-5] | 57.7 % | | |

Where no interval is given, the error is below 10 %. The way out spoils the state far more often than the stage with d = 3 does (1.6e-6 with S gates), and this is why the decoder must be so sure. Growing keeps more shots than
surgery at the same confidence, and needs no second code: 73 qubits against 79.

Two chapters of the [course](../tutorials/README.md) measure the published curves again, step by step: [Magic state cultivation](../tutorials/papers/06_magic_state_cultivation.ipynb) and
[Exact cultivation](../tutorials/papers/19_exact_cultivation.ipynb).

## How it is calculated

- **S gates, `method="exact"`**: all faults that no detector sees are added up with a sum over the patterns of the open detectors, at most 30 at a time (28 if the method is chosen for you). The order of the detectors, and products of them in place of single ones, keep this number small.
- **T gates, `method="sectors"`**: a T gate splits an X error up into two, and nobody can add up all courses of a shot. But only faults that act like X errors do this. They are drawn or enumerated, while
  everything else is an exact sum again, and a simulation of the true circuit gives the probabilities for every set of them. Before the first result, the method compares random sets of faults with a direct simulation. If one
  differs, it goes on without products of faults that seem to do nothing, and if one still differs, it refuses the circuit. See [rare_events.md](rare_events.md#the-methods).

`logical_error_rate` chooses them by itself. For d = 3 it checks the result with ordinary shots. For the distances (3, 5) this would take 15 minutes or more, so the answer says that no check was possible.
