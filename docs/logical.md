# Logical operations

A memory experiment asks how long a code keeps a state. A computer also has to do something with it. `Program` puts logical operations together: transversal gates, lattice surgery, state preparation, measurement,
factories. The result goes into `logical_error_rate`, `diagnose` and `compare` like any other circuit, with every noise model and every decoder.

```python
from scalerqec import Program, SD6NoiseModel, codes, logical_error_rate

p = Program()
a, b = p.block(codes.surface_code(5)), p.block(codes.surface_code(5))
p.idle(5)                                 # five rounds of all checks
p.cx(a, b)                                # a transversal CNOT
p.idle(5)

answer = logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=30)
print(p.flows())                          # what is tested: ['X_q0 -> X_q0*X_q1', 'X_q1 -> X_q1', 'Z_q0 -> Z_q0', 'Z_q1 -> Z_q0*Z_q1']
print(answer.ler, p.cost().qubits)
```

You write no detector and no observable. The package finds them, and proves that the circuit does what the program says.

`diagram(p)` draws the program, one wire for each block. A click on a surgery shows the joined code. Examples: [lattice surgery](https://yezhuoyang.github.io/ScaLERQEC/diagrams/surgery.html), [a transversal CNOT](https://yezhuoyang.github.io/ScaLERQEC/diagrams/transversal.html), [distillation](https://yezhuoyang.github.io/ScaLERQEC/diagrams/distillation.html). See [Diagrams](diagrams.md#logical-operations).

## The commands

| Command | What it does |
|---|---|
| `p.block(code, state)` | new logical qubits in any CSS code. `"0"` and `"+"` are prepared. `"S"` and `"T"` come from one physical qubit, with all its errors. Without a state the block is an input, and every input state is tested |
| `p.idle(rounds, *blocks)` | rounds of all checks, on all blocks or on these |
| `p.cx(a, b)`, `p.cz(a, b)` | transversal gates between two blocks with the same code |
| `p.h(a)`, `p.s(a)` | Hadamard on all data qubits; S on all of them for color codes, or folded along the diagonal for `planar_code` |
| `p.apply("CZ 0 7", a, b)` | gates of your own on data qubits. The package finds out which logical gate they are |
| `p.surgery("ZZ", a, b, rounds=5)` | lattice surgery: measures a product of logical operators, all X or all Z, such as `"ZZZ"` on three blocks. `a[1]` is the second logical qubit of a block |
| `p.check("ZZ", a, b)` | measures a product with one gadget, without joining the blocks. It may also be mixed, such as `"XZ"` |
| `p.grow(a, code)` | goes on with a larger code |
| `p.measure(a, "X")` | measures all data qubits. The block is gone |
| `p.turn(a)`, `p.swap(a, b)` | new names for qubits, for machines that can move them |
| `p.postselect(...)` | what discards a shot, see [schemes.md](schemes.md) |
| `distill(p, "15-to-1", code, rounds=3)` | a whole factory |
| `cultivate(p, (3, 5))` | magic state cultivation, see [cultivation.md](cultivation.md) |
| `p.cost()`, `p.flows()`, `p.circuit()` | qubits and time steps, what is tested, and the circuit for Stim |

`Program(scheme="flag")` or `p.idle(3, scheme="steane")` chooses how checks are measured, and `Program(common_readout=True)` measures all ancillas at the same time.

## Lattice surgery

```python
p = Program()
a, b = p.block(codes.surface_code(3)), p.block(codes.surface_code(3))
p.idle(1)
p.surgery("ZZ", a, b, rounds=3)           # only a fault in every one of these rounds flips the outcome unnoticed
p.idle(1)
print(p.flows())                          # Z_q0*Z_q1 -> 1 is the outcome of the surgery
print(logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=20).ler)
```

A surgery measures X operators or Z operators. For a mixed product such as XZ, turn a block before and after: `p.h(a)`, `p.surgery("ZZ", a, b, rounds=3)`, `p.h(a)`. This keeps the distance. Or measure it with `p.check("XZ", a, b)`.

There is one number for the whole operation: a shot fails if the answer of the decoder differs from the measured value for any of its observables. The outcome of the surgery is one of them. This also works between different codes, and inside of one block:
`p.surgery("ZZ", a[0], a[1], rounds=5)`.

The package finds a small region between the blocks. If yours has another form, for example a bridge around other patches, give the joined code: `p.surgery("XX", a, b, rounds=5, region=code)`. Its first data qubits are those of
the blocks, or `places` says which ones are. The region is refused unless its checks measure the product and nothing else about the blocks. How far apart it keeps errors is your responsibility: `scalerqec check` finds the distance.

For three or more surface codes, `width=` is the number of columns of new qubits between them. The default, 2d - 1, keeps the distance d. A smaller strip needs fewer qubits, but the distance is only about half of its width, because
one fault on an ancilla can be two links of a chain of errors across it.

## A factory

```python
from scalerqec import distill

p = Program()
states = distill(p, "15-to-1", codes.surface_code(3), rounds=3)
answer = logical_error_rate(p, noise=SD6NoiseModel(0.0002), seconds=60)
print(answer.ler, answer.kept)            # the error of the state that comes out, and how often the factory succeeds
print(p.cost())                           # qubits, time steps, and their product
```

The states that go in are S\|+⟩ in the place of T\|+⟩, because a decoder needs a Clifford circuit. `scalerqec.factories` says what this changes.
A factory out of factories is the same call, with `magic=lambda: distill(p, "15-to-1", small, rounds=3)[0]`.

## What it finds

Every operation has d rounds before and after it, the surgery has d rounds itself and one before and after. The number is the probability that the answer differs from the measured value for any of the tested observables, for all input states, with SD6 noise:

| Operation, surface code | p | d = 3 | d = 5 | d = 7 | d = 9 |
|---|---|---|---|---|---|
| wait for 2d rounds | 0.001 | 6.6e-3 | 1.3e-3 | 1.9e-4 | 2.9e-5 |
| Hadamard | 0.001 | 6.7e-3 | 1.4e-3 | 2.2e-4 | 3.2e-5 |
| ZZ surgery | 0.001 | 1.1e-2 | 1.7e-3 | 2.2e-4 | 2.7e-5 |
| CNOT | 0.001 | 8.6e-3 | 9.2e-4 | 8.6e-5 [7.2e-5, 1.1e-4] | |
| S, on `planar_code(d)` | 0.001 | 3.2e-3 | 1.8e-4 | 7.4e-6 [4.9e-6, 1.3e-5] | |
| wait for 2d rounds | 0.0001 | 6.4e-5 | 1.4e-6 | 2.1e-8 | 2.6e-10 |
| ZZ surgery | 0.0001 | 1.1e-4 | 1.6e-6 | 2.1e-8 | 2.5e-10 |
| CNOT | 0.0001 | 8.2e-5 | 8.7e-7 [7.5e-7, 1.1e-6] | | |
| S, on `planar_code(d)` | 0.0001 | 3.3e-5 | 1.2e-7 [1.1e-7, 1.4e-7] | | |

Where no interval is given, the standard error is at most 5 %. The intervals of the CNOT and S rows at p = 0.0001 hold if BP+OSD corrects all pairs of faults. This is not proved, and the answers warn how much such pairs could add. **Compare only rows with the same decoder.** After a CNOT or an S gate one fault can be seen by checks of both blocks, or of both kinds. Matching cannot use this, so the package takes BP+OSD for these rows. It also knows
which X and Z errors come together as a Y error, and this alone makes its numbers smaller: with BP+OSD, waiting for 10 rounds with d = 5 at p = 0.001 has 4.5e-4 in place of 1.3e-3, and the surgery 5.8e-4 in place of 1.7e-3. The rows with matching took 3 to 20 s each, with three processes. BP+OSD is slower: the CNOT with d = 7 took 2.5 minutes with six.

## Where does it fail?

`diagnose(p, noise=...)` knows the parts of a program. It says how much of the failures comes from each block and from the region between two blocks, and the page draws them side by side:

```python
from scalerqec import diagnose

p = Program()
a, b = p.block(codes.surface_code(3), name="left"), p.block(codes.surface_code(3), name="right")
p.idle(1)
p.surgery("ZZ", a, b, rounds=3)
p.idle(1)
print(diagnose(p, noise=SD6NoiseModel(0.002), seconds=20))
```

The observables L0, L1, ... of a diagnosis are the entries of `p.flows()`, in this order. The entry `1 -> 1` of a factory is a check that discards shots. See [diagnosis.md](diagnosis.md).

## Why you can trust the circuit

A wrong detector or a gate in a wrong place gives a number, too, and nobody sees that it is wrong. So every layer between your program and the number is checked in its own way:

| Layer | What is known | How |
|---|---|---|
| a code | the checks commute, and the logical operators commute with them and anticommute in pairs | linear algebra over GF(2), when it is made |
| a round of checks | the gates measure exactly these checks, change no other operator, and leave the ancillas alone | With one ancilla for each check: a condition on the order of the gates is tested for every code, and Lean proves that it is enough. With any other scheme: the stabilizer flows of the round are compared, when it is first used |
| a gate | maps every check to a product of checks, and the logical operators as its name says, up to signs | proved for this block, when it is called. Otherwise it is refused |
| surgery, growth | every logical operator that is not measured goes on in the new code | linear algebra, when it is called. Otherwise it is refused |
| detectors, observables | each is certain without noise | they come from following known operators through the circuit; then Stim, which shares no code with this, must agree |
| the whole program | has the same stabilizer flows, up to signs, as the same program on perfect logical qubits. So for every input state it does the same up to Pauli operators on the logical qubits. Such an operator, or the flip of an outcome, is known: it follows from the outcomes of surgeries, or a gate brings it (`p.s` can be S or its inverse, which differ by Z) | proved for this circuit each time that it is built, by comparing the flows. With T states, this is proved for the same circuit with S in the place of T. [In Lean](../verified/README.md): what flows say, and that they compose |
| T gates | no detector and no observable changes without noise | tested, with 256 runs of a simulator for T gates with random outcomes. This is no proof |
| the noise | the fault table has the same probabilities as the circuit | The formula for the rates and the sampler are proved in Lean. That the compiler makes the right table is tested against Stim and density matrices, and `certify.py` checks it for your circuit: [verified/README.md](../verified/README.md) |
| the logical error rate | nothing for certain: it is **measured** | its interval contains the true value in about 95 % of all runs. A second method checks the result, and `answer.checks` says what it found |

What the package does **not** know: whether your device can do these gates at the same time, and whether the decoder is fast enough. It also does not say that a protocol is fault tolerant. `scalerqec check` and `diagnose` tell you how many faults a failure needs.

## Limits

- The codes are CSS codes.
- Gates and surgeries on a T state need corrections by S gates that depend on outcomes. They are refused. A T state can be kept, checked and grown. The signs of its checks must be known for this, so begin with a round of all checks, `p.idle(1)`. A measurement of a T state is random, so it tests nothing.
- A block that nothing measures is an output, and is compared with perfect measurements. These have no noise, so put rounds of `idle` before the end if you want to include them.
