# Measurement schemes and post-selection

The checks of a code can be measured in many ways: with one ancilla for each, with flag qubits, with cat states, or with whole blocks of the
code as ancillas. This page shows how to choose a scheme, how to write one, and how to discard shots in which something looks wrong.

```python
from scalerqec import SD6NoiseModel, codes, logical_error_rate

circuit = codes.color_code(3).memory(rounds=3, scheme="flag")
answer = logical_error_rate(circuit, noise=SD6NoiseModel(0.001), postselect="flag", seconds=10)
print(answer)
print(answer.kept)  # the share of the shots that are kept, with its 95 % interval
```

`diagram(schemes.flag())` draws how a scheme measures a check: [flag](https://yezhuoyang.github.io/ScaLERQEC/diagrams/scheme_flag.html), [Shor](https://yezhuoyang.github.io/ScaLERQEC/diagrams/scheme_shor.html), [superdense](https://yezhuoyang.github.io/ScaLERQEC/diagrams/scheme_superdense.html), [Steane](https://yezhuoyang.github.io/ScaLERQEC/diagrams/scheme_steane.html), [Knill](https://yezhuoyang.github.io/ScaLERQEC/diagrams/scheme_knill.html). It works for your own scheme, too.

## Schemes

`scheme=` works for every CSS code, in `code.memory(...)`, `code.stability(...)`, `css_memory(...)` and `Program(scheme=...)`. It is a name, or an object of
`scalerqec.schemes` if you want other settings:

| Name | Object | Every check is measured by | Post-selection on |
|---|---|---|---|
| `"standard"` | | one ancilla, with one gate for each qubit of the check | |
| `"flag"` | `flag(flags=1)` | one ancilla, and a flag qubit that notices errors of the ancilla that spread to several qubits | `"flag"` |
| `"shor"` | `shor(verify=1)` | a cat state with one ancilla for each qubit of the check, so that no ancilla touches two of them. Its first and last ancilla are compared before it is used | `"flag"` |
| `"superdense"` | `superdense()` | a pair of ancillas for an X and a Z check on the same qubits, as in color codes. Each of the two notices errors of the other one | |
| `"steane"` | `steane(verify=1)` | two encoded blocks in the states + and 0, each with one gate for every data qubit, and a readout of the whole blocks | `"verify"` |
| `"knill"` | `knill(verify=1)` | teleportation through an encoded Bell pair: the data end up in a new block after every round | `"verify"` |

The number can also be in the name: `scheme="shor(3)"` is `schemes.shor(verify=3)`.

`flags=2` adds a second flag for checks with six or more qubits. `verify=0` leaves out the verification of cat states and blocks, and `verify=2` does it twice. For
Steane and Knill, `prepare=` is the scheme that makes the ancilla blocks.

What they cost and how many faults they survive, for a memory experiment: qubits in use at the same time (`scalerqec.logical.cost(circuit).qubits`), time steps per round, and the
circuit distance, the smallest number of faults that cause a logical error that no detector sees.

| Scheme | Steane code: qubits, steps, distance | color code d = 5 | surface code d = 3 |
|---|---|---|---|
| standard | 13, 8, **2** | 31, 12, **3** | 17, 6, 3 |
| flag | 19, 10, 3 | 49, 14, 5 | 21, 8, 3 |
| shor | 36, 8, 3 | 111, 10, 5 | 37, 8, 3 |
| superdense | 13, 10, 3 | 37, 11, 5 | not possible |
| steane | 47, 11, 3 | 131, 13, 5 | 61, 11, 3 |
| knill | 47, 11, 3 | 131, 13, 5 | 61, 11, 3 |

One ancilla for each check is enough for the surface code, whose gates are ordered such that no error of an ancilla hurts. For the color code it is not: one fault of an
ancilla becomes two errors along a logical operator. The steps of Steane and Knill contain the preparation of the ancilla blocks, during which the data wait. A machine that prepares
them beforehand on other qubits has less idle noise than these circuits.

### Extra outcomes are detectors

A flag, the verification of a cat state, or that of a block has an outcome that is certain without noise, so it is a detector, and the decoder
uses it. No outcome changes what is done later: nothing is prepared again if a verification fails. If you post-select on it, the whole shot is discarded. So the share of kept shots
is smaller than for a machine that only repeats the preparation.

These detectors have a tag, which Stim shows as `DETECTOR[flag]` or `DETECTOR[verify]`. `postselection.detectors_with(circuit, "flag")` gives their numbers. Those of flags also have
four coordinates (row of the check, round, 0 for X or 1 for Z, number of the flag), while the detector of a check has the first three.

### In programs

`Program(scheme="flag")` uses the scheme for all rounds, also for those of lattice surgery, and `idle(rounds, *blocks, scheme=...)` for some of them:

```python
from scalerqec import Program

p = Program(scheme="superdense")
a, b = p.block(codes.color_code(3), "0"), p.block(codes.color_code(3), "+")
p.idle(2)
p.cx(b, a)                       # a transversal gate
p.idle(1, a, scheme="steane")    # one block, in another way
p.idle(1)
p.measure(a, "Z")
p.measure(b, "Z")
p.postselect("verify")           # the blocks that were prepared for "steane"
print(logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=10))
```

Steane and Knill error correction are such programs themselves: `scheme=OnBlocks(round)` takes a function that writes one round for all blocks with the commands of `Program`. This is
Steane's method without any verification:

```python
from scalerqec import schemes

def steane_round(p, blocks):
    for block in blocks:
        plus, zero = p.block(block.code, "+"), p.block(block.code, "0")
        p.idle(1, plus, zero)    # one round of checks projects them into the code
        p.cx(block, plus)        # copies the X errors of the data to `plus`
        p.cx(zero, block)        # and the Z errors to `zero`
        p.measure(plus, "Z")
        p.measure(zero, "X")

mine = schemes.OnBlocks(steane_round, name="my Steane")
circuit = codes.color_code(3).memory(rounds=3, scheme=mine)
print(circuit.num_detectors)
```

You do not say which outcomes form a detector. The package follows all operators that have a known value (the method of Gottesman and Knill), and finds all of them.
Only one kind is left out: if the checks of a code depend on each other, as on a torus, a sum of outcomes over the whole code is certain in the first round, and it becomes a detector only if the
qubits are read next, as in the ancilla blocks of Steane and Knill.

### A gadget of your own

A scheme can be a function of the weight w of a check. It returns the circuit that measures X0\*X1\*... on the data qubits 0 to w - 1, and the qubits from w on are ancillas. This one has a flag
that is coupled to the ancilla before the first and after the last data qubit. For Z checks the package takes its mirror image:

```python
def with_flag(w):  # w is the ancilla, and w + 1 its flag
    data = " ".join(f"{w} {q}" for q in range(w))
    return f"RX {w}\nR {w + 1}\nCX {w} {w + 1} {data} {w} {w + 1}\nMX {w}\nM {w + 1}"

circuit = codes.surface_code(3).memory(rounds=3, scheme=with_flag)
```

The package does not trust a gadget. Before it is used, the stabilizer flows of Stim prove that it measures exactly this product and leaves everything else
alone. The proof also finds the outcomes that are certain, such as that of the flag, and they become detectors. If the circuit does something else, one sentence says what:

```python
def forgets_the_last(w):
    data = " ".join(f"{w} {q}" for q in range(w - 1))
    return f"RX {w}\nCX {data}\nMX {w}"

try:
    codes.surface_code(3).memory(rounds=3, scheme=forgets_the_last)
except ValueError as error:
    print(error)  # this is no gadget for X0*X1: it does not measure X0*X1
```

If a measurement in the gadget has hit the data qubits with a Pauli operator, nobody needs to undo it: the outcome goes into the detectors and observables that it
concerns. So gadgets that consist of measurements of pairs (`MXX`, `MZZ`) or that prepare a cat state by measurements work, too. `schemes.Gadgets(x=..., z=..., both=...)` takes separate functions for X checks,
for Z checks, and for both kinds at once.

## Post-selection

`postselect=` says which shots are discarded. The logical error rate is that of the other shots, and `answer.kept` is their share. Give one of these, or a list:

| `postselect=` | A shot is discarded if |
|---|---|
| `[3, 4]` | one of the detectors 3 and 4 fires |
| `"flag"` | any detector with this tag fires |
| `"detectors"` | any detector fires |
| `["L2"]` | the decoder predicts the observable 2 wrongly. This is for logical outcomes that are known beforehand, as in a distillation |
| `more_than(1, "flag")` | more than one of the detectors with this tag fires; without a tag: of all detectors |
| `gap_below(10)` | the decoder is not sure enough: the best explanation with another logical outcome is less than 10 dB, or 10 times, less likely than the best one |
| a function | the function says so. It gets the detection events of many shots, a bool array with a row for each shot and a column for each detector, and returns one bool for each shot |
| `Discard(function, "flag")` | the same for a function that needs only some detectors: a tag, or a list of numbers |

```python
from scalerqec.postselection import Discard, gap_below, more_than

circuit = codes.surface_code(3).memory(rounds=3, basis="Z", scheme="flag")
noise = SD6NoiseModel(0.001)

def two_at_once(events):
    return events.sum(axis=1) >= 2

for condition in ("flag", more_than(1, "flag"), Discard(two_at_once, "flag"), gap_below(15), [more_than(1, "flag"), gap_below(15)]):
    answer = logical_error_rate(circuit, noise=noise, decoder="pymatching", postselect=condition, scales=(1, 0.1), seconds=5)
    print(answer.ler, answer.kept, answer.at(0.1).ler, answer.at(0.1).kept)
```

`kept` is a number that also has `low` and `high`, the limits of its 95 % interval, at the noise of the circuit and at every other scale of the noise. If the method is `exact`, all three are equal.

**What a condition must do.** It judges every shot by itself, and always alike. The package tries it before the first shot and again during the run, and says so if it does not. With `workers=2` or more
it must be defined at the top level of a module. If it needs only some detectors, name them: detectors that neither the decoder nor a condition looks at are left out of the simulation, and the exact method
can treat larger circuits.

**The gap** is known to matching with one pass (`decoder="pymatching"`), for any number of observables, if only the boundary of the matching graph tells the logical outcomes apart. This is so for surface codes, but not
on a torus. It is exact for this graph, which takes the X and Z parts of a Y error for two errors, so the decoder is wrong more often than the gap says. A decoder of your own takes part if it has a method `gap(shots)` that returns one number in dB
for each shot. BP+OSD, the default where matching cannot work, knows the gap for up to six observables: it decodes once more for every other logical
outcome, and compares the weights of what it finds. That takes 5 to 20 times as long as decoding alone, and it is an estimate, because BP+OSD does not always find the best explanation.

**All methods** of [rare_events.md](rare_events.md) work with all of these, with one exception: `ansatz` refuses post-selection, because its curve is made for all shots. What changes is how well they do. If a condition discards nearly every shot with strong noise, such as `more_than(1)`, then
`importance` finds no place to start, and it says so.
