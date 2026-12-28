# ScaLERQEC in Python, for a notebook

One step per cell. All blocks here run one after the other, and every one takes less than half a minute. The last line of a cell is shown: an answer as text, and a diagnosis, a comparison, a sweep or a
threshold as an interactive page. So write `result` there, not `print(result)`.

```python
from scalerqec import Program, SD6NoiseModel, SI1000NoiseModel, codes, compare, diagnose, logical_error_rate, sweep, threshold
```

## A circuit and its noise

A code makes its circuits. `memory(rounds)` prepares logical states, measures all checks `rounds` times, and measures the data. There is no noise in it: `noise=` adds it.

```python
code = codes.surface_code(3)                          # also color_code(3), toric_code(4), bicycle_code("[[72,12,6]]"), planar_code(3)
circuit = code.memory(3)                              # at least as many rounds as the distance; basis="X" tests logical X
together = code.memory(3, common_readout=True)        # all ancillas are measured at the same time: use it with SI1000
print(code, circuit.num_qubits, circuit.num_detectors)
```

| Noise | What it is |
|---|---|
| `SD6NoiseModel(p)` | the usual circuit-level noise: p after every gate, reset, before every measurement, and on every idle qubit |
| `SI1000NoiseModel(p)` | superconducting qubits: noisy readout (5p), long waits during the readout (2p), good single-qubit gates (p/10) |
| `p=0.001` without `noise=` | a weaker one without idle noise (SID). Do not compare it with the two above |

Noise of your own, schedules and codes are in the topic "design".

## How often does it fail?

```python
answer = logical_error_rate(circuit, noise=SD6NoiseModel(0.001), seconds=20)
answer
```

It chooses the decoder and the method, stops at 5 % relative error or after `seconds`, and checks itself. Rates of 1e-9 and below are no problem. Use `answer.ler`, `answer.low` and `answer.high` (the 95 % interval),
`answer.kept` (the part of the shots after post-selection, with its interval), `answer.warnings`, `answer.decoder`, `answer.method`. `answer.at(0.5)` is the answer for half the noise from the same run.
Quote the interval, never `ler` alone. If no failure was seen, `ler` is 0 and only `high` means something.

## Why does it fail?

```python
why = diagnose(together, noise=SI1000NoiseModel(0.002), seconds=15)
why
```

The sentences at its top are the summary. A **share** is the part of a kind of noise in the error budget. **power** says how the rate follows the noise: p^power. What would better hardware give? From the same shots:

```python
print(why.what_if({"CX": 0.5}))                       # half the noise of the CNOTs. The names are those in the table
print(why.what_if({"readout": 0.5, "idle": 0.5}))
```

The most important noise is the one whose halving lowers the rate most (column "LER if halved"). The topic "diagnosis" explains the rest.

## Which one is better?

```python
better = compare(
    {"d = 3": codes.surface_code(3).memory(3), "d = 5": codes.surface_code(5).memory(5)},
    noise=SD6NoiseModel(0.002), per={"d = 3": 3, "d = 5": 5}, seconds=20,
)
better
```

`per` divides the rates, here by the number of rounds, because the circuits have different lengths. Leave it out if they do the same job. The first sentence is the verdict. If it says that the difference can be chance,
then say so, whatever the numbers look like. A value can also be `{"source": circuit, "decoder": "bposd"}`, to compare decoders, noise (`"noise"`) or post-selection (`"postselect"`).
Two different programs can get different decoders by themselves: PyMatching for waiting, BP+OSD for a transversal CNOT. Then the comparison is one of decoders, too. Give `decoder="bposd"` to both, or say so.
`better.ranking`, `better.ler("d = 3")` (rate, low, high) and `better.what_if({"CX": 0.5})` give numbers.

## How large must the code be, and where is the threshold?

```python
def memory(d, p):
    return codes.surface_code(d).memory(d)

sizes = sweep(memory, [3, 5], [0.001, 0.002], noise=SD6NoiseModel, target=1e-9, seconds=20)
sizes
```

```python
crossing = threshold(memory, [3, 5, 7], [0.004, 0.005, 0.006, 0.007, 0.008], noise=SD6NoiseModel, shots=20000)
crossing
```

Here `noise` is the model without a number, because p changes. `sizes.suppression(0.001)` is Lambda with its standard error, `sizes.needed(1e-9, 0.001)` the size for a target. If it is far beyond the measured sizes, say
that it is extrapolated. `crossing.p` and `crossing.error` are the threshold; pass on its warning about small sizes. `sizes.plot()` draws with matplotlib, if the person wants a picture for a paper.

## Logical operations

A `Program` is made of blocks of codes, gates, lattice surgery and measurements. Detectors and observables are found for you. Everything above takes a program in the place of a circuit.

```python
def pair(surgery):
    p = Program()
    a = p.block(codes.surface_code(3), name="a")      # without a state: an input, and all states are tested. "0", "+" are prepared
    b = p.block(codes.surface_code(3), name="b")
    p.idle(1)
    if surgery:
        p.surgery("ZZ", a, b, rounds=3)               # measures Z_a Z_b. Rounds: at least the distance
    else:
        p.idle(3)
    p.idle(1)
    return p

print(pair(True).flows())                             # what is tested: Z_a*Z_b -> 1 is the outcome of the surgery
compare({"surgery": pair(True), "waiting": pair(False)}, noise=SD6NoiseModel(0.001), seconds=20)
```

Other steps: `p.cx(a, b)`, `p.cz(a, b)`, `p.h(a)`, `p.s(a)` (transversal), `p.check("ZZ", a, b)` (one gadget), `p.grow(a, larger_code)`, `p.measure(b, "X")`, `p.postselect("detectors")`. `p.cost()` counts qubits
and time steps. Compare programs per shot: what counts is the whole operation.

## Magic states

```python
from scalerqec import cultivate, distill

p = Program()
cultivate(p, (3,))                                    # a T state in a color code of distance 3, checked twice
answer = logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=20)
print(answer)
print("kept:", answer.kept)
```

Always report the rate together with the part that is kept. `distill(p, "15-to-1", codes.surface_code(3), rounds=3)` is a factory by lattice surgery; it needs about a minute.
A program with T gates has a rate but no diagnosis: `cultivate(p, (3,), "S")` has one.

## Decisions in the circuit

A function with `@dynamic` runs pieces of a circuit and uses the results in `if` and `while`. `logical_error_rate` and `diagnose` take it. The topic "dynamic" has the rules and more examples.

```python
from scalerqec import dynamic

@dynamic(most=20)
def bell(c):
    while c("R 0 1 2\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2"):   # again until the check gives 0
        c.count("again")
    c.fail(when=c("MPP[ideal] Z0*Z1"))

print(logical_error_rate(bell, noise=SD6NoiseModel(0.001), seconds=5))
```

## How the checks are measured

```python
compare(
    {name: codes.color_code(3).memory(3, scheme=name) for name in ("standard", "superdense", "flag")},
    noise=SD6NoiseModel(0.001), seconds=20,
)
```

Also "shor", "steane" and "knill". `Program(scheme="flag")` sets it for a program, `p.idle(3, scheme="steane")` for these rounds.

## Is it right?

```python
from scalerqec import protects

print(protects(circuit, code))                        # do the detectors watch all checks, and the observables the logical operators?
```

Do this for every circuit that did not come from `memory` or `Program`.

## What a proof says

`x.proof.view()` shows the proof of a theorem, a program or a decoder in at most 12 lines. To explain a line, to shorten what is shown, or to update a proof after a change, read the topic "views" first:
your words go into a cell with `@view`, and ScaLERQEC keeps them apart from what is proved.

## Reading and saying it

* Say with every number: the 95 % interval, the noise model and p, the rounds, per shot or per round, the decoder if it was not chosen by itself, and what is kept after post-selection.
* `warnings` and `notes` are about this circuit. Pass on those that touch the answer. "the relative error is 15 %, not 5 %" means: more seconds, or say that the number is rough.
* Do not rank by two runs of `logical_error_rate`. Use `compare`, and quote its verdict.
* A warning that qubits wait during the readout of others: use `common_readout=True`, and `Program(common_readout=True)`.
* Two circuits with other rounds or other numbers of logical qubits have no comparable rates per shot: use `per`.

## Mistakes in the code

* `noise=SD6NoiseModel(p)` for a rate, a diagnosis or a comparison; `noise=SD6NoiseModel` for `sweep` and `threshold`.
* `noise=` replaces the noise in a circuit. `SD6NoiseModel(p).apply(circuit)` adds to it: use it once, on a circuit without noise, only to save the circuit.
* `workers=4` starts processes. In a notebook leave it out for short runs.
* Give no decoder. `decoder="pymatching"` is wrong for color codes and bicycle codes.
* Everything is imported from `scalerqec`. Codes are in `scalerqec.codes`. There is no `scalerqec.surface_code`.

## How long it takes

| Circuit | rate | diagnosis |
|---|---|---|
| surface code, d = 3 | 1 s, often exact | 1 to 5 s |
| surface code, d = 5 to 7 | 1 to 10 s | 5 to 20 s |
| surface code, d = 9 and 11 | 10 to 30 s | 60 s |
| color code, d = 5 | 15 s | 60 s |
| [[72,12,6]], p = 0.003 | 15 % error after 20 s, 5 % after 3 minutes | minutes |

`seconds` is a limit. Sort out designs with `seconds=20`, and give more time only to the last two. A cell that runs for more than two minutes should be announced in a text cell.
