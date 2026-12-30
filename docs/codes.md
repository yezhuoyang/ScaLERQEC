# Codes, noise models and thresholds

A logical error rate belongs to four things together: a code, a circuit that measures its checks, a noise model, and a decoder.
This page shows how to write each of them, how to put them together, and how to know that the result is the experiment you had
in mind.

All four fit into a few lines:

```python
from scalerqec import SD6NoiseModel, codes, logical_error_rate

circuit = codes.bicycle_code("[[72,12,6]]").memory(rounds=6)
print(logical_error_rate(circuit, noise=SD6NoiseModel(0.005), seconds=20))
```

`diagram(codes.surface_code(5))` draws the checks and the logical operators of any code, also of your own: [examples](diagrams.md#codes).

## Codes

Everything is in `scalerqec.codes`.

| Family | Function |
|---|---|
| rotated surface code, also rectangular | `surface_code(d)`, `surface_code(d, width)` |
| unrotated surface code, toric code | `planar_code(d)`, `toric_code(d)` |
| triangular color code 6.6.6 | `color_code(d)` |
| bivariate bicycle codes | `bicycle_code("[[144,12,12]]")`, `bicycle_code(l, m, "x^3 + y + y^2", "y^3 + x + x^2")` |
| lifted products over cyclic groups | `quasi_cyclic_code("[[544,80,12]]")` |
| mitten codes, over groups that are not abelian | `mitten_code("[[150,30,10]]")` |
| hypergraph products | `hypergraph_product(h1, h2)`, with `regular_checks(n, column, row, seed)` for random matrices |
| lifted products over any finite group | `lifted_product(a, b)` |
| two-block group algebra codes | `two_block_code(a, b)` |
| any CSS code | `CheckMatrices(hx, hz)` |
| Floquet codes | `honeycomb_code(width, height)`, `planar_honeycomb_code(width, height)`, `floquet_code(faces, colours)` |
| any sequence of parity measurements, such as subsystem codes | `MeasurementCode(layers)` |

`print(code)` shows n and k, and `code.distance_bounds()` looks for the distance: a lower bound that is proved, and the weight of the
lightest logical operator that was found.

Codes that are not CSS, such as the five-qubit code or the XZZX surface code, have no memory experiment here. Write their circuit in Stim and give it to `logical_error_rate`:
[reproductions/s2009_07851.py](../reproductions/s2009_07851.py) does this for the XZZX code.

### A code of your own

A code over a group is written with the elements of the group. This is a lifted product over the cyclic group of order 16, with
the matrix of arXiv:2308.08648:

```python
x, = codes.cyclic(16).generators
powers = [[0, 0, 0, 0, 0], [0, 2, 4, 7, 11], [0, 3, 10, 14, 15]]
a = [[x**i for i in row] for row in powers]
b = [[x**-i for i in row] for row in powers]  # the inverse elements
print(codes.lifted_product(a, b))             # n = 544, k = 80
```

The group need not be abelian. `semidirect`, `direct_product`, `dihedral`, `symmetric`, `alternating`, `permutation_group` and `Group`, which
takes a multiplication table, make groups, of at most 6000 elements. This is a [[42,4,6]] code over the group of order 21 in which y c y^-1 = c^2:

```python
c, y = codes.semidirect(codes.cyclic(7, "c"), codes.cyclic(3, "y"), 2).generators
code = codes.two_block_code(1 + c**2 * y + c**5 * y**2, 1 + c**3 * y + c**6 * y**2)
print(code, code.distance_bounds())           # (6, 6): the distance is 6
```

### Circuits

`code.memory(rounds, basis)` is a memory experiment without noise. Its options follow the variants that papers use: `ideal="end"` for a
perfect last round, `common_readout` if all ancillas are measured together, `detectors="Z"` to decode one type of errors alone, and
`schedule` for the order of the gates: two matrices of the shapes of `hx` and `hz`, with the time step 1, 2, ... of every gate ([scale.md](scale.md#the-circuits)). `codes.with_cz(circuit)` writes the same circuit with CZ and H gates.
`code.stability(rounds)` is a stability experiment (arXiv:2204.13834).
`scheme="flag"`, `"shor"`, `"superdense"`, `"steane"` or `"knill"` measures the checks with flags, cat states, pairs of ancillas or encoded blocks instead of
one ancilla for each: [schemes.md](schemes.md) compares them, and shows how to write your own and how to discard shots.

**Which circuit do papers use?** These circuits prepare the ancillas of X checks in + and need no H gates, and every ancilla waits as little as possible. Most papers on
the surface code have H gates, and so one more time step in every round: take `SurfaceCode(d, rounds=r)` from `scalerqec`, or `stim.Circuit.generated`. With SD6 at p = 0.001 and d rounds they fail 1.5 (d = 3)
to 2.1 (d = 7) times as often as `codes.surface_code(d)`. Without errors of waiting qubits, the two differ by a few percent.

A memory in the basis `"Z"` shows the errors that flip logical Z, one in the basis `"X"` those that flip logical X. Many papers on qLDPC
codes give the rate at which a block of all k logical qubits fails in either way. That is the basis `"XZ"`: every logical qubit is entangled
with a perfect reference qubit, the first and the last round are perfect, and there are 2k observables, first those of X:

```python
from scalerqec import decoding

circuit = codes.bicycle_code("[[72,12,6]]").memory(rounds=6, basis="XZ")
answer = logical_error_rate(circuit, noise=SD6NoiseModel(0.004), decoder=decoding.SeparateXZ, seconds=10)
print(answer.ler, answer.ler / 6)             # per shot, and about per round
```

`decoding.SeparateXZ` is the usual decoder of these papers: it decodes the X checks and the Z checks apart. Without `decoder=`, all
checks are decoded together, which finds more Y errors.

Two simpler models have no gates:

```python
code = codes.toric_code(5)
capacity = code.code_capacity("X_ERROR(0.08)", basis="Z")                       # perfect measurements
phenomenological = code.phenomenological(rounds=5, data="DEPOLARIZE1(0.02)", readout=0.02)
for circuit in (capacity, phenomenological):
    print(logical_error_rate(circuit, seconds=5))
```

### Codes made of parity measurements

A Floquet code has no fixed checks. It is a sequence of layers of measurements, usually of pairs of qubits, that need not commute. For
these you write the layers, and `MeasurementCode` finds the stabilizers, the logical operators and the detectors:

```python
from scalerqec import EM3NoiseModel

patch = codes.planar_honeycomb_code(6, 9)                    # arXiv:2202.11845
print(patch)
print(logical_error_rate(patch.memory(steps=30), noise=EM3NoiseModel(0.002), seconds=10))

# The Bacon-Shor code on 3 x 3 qubits. The two layers of XX, and then of ZZ, are its gauge operators.
layers = [["X0*X3", "X1*X4", "X2*X5"], ["X3*X6", "X4*X7", "X5*X8"], ["Z0*Z1", "Z3*Z4", "Z6*Z7"], ["Z1*Z2", "Z4*Z5", "Z7*Z8"]]
shor = codes.MeasurementCode(layers)
print(shor.k, shor.stabilizers)
```

Detectors compare measurements in small cells, which are found from the layers. If these miss a detector, as here, the whole code is one
more cell. Stim counts how many outcomes of the circuit are certain, and there is a warning if some are neither detectors nor observables.
For such a code, `cells=` with the qubits of every stabilizer is faster, and can give detectors that suit matching better.

## Noise models

`SD6NoiseModel`, `SI1000NoiseModel` and `EM3NoiseModel` are the usual ones. `CustomNoiseModel` is a list of rules: what happens after, before
and during each kind of operation, and to qubits that wait. This is noise in which Z errors are 100 times as likely as others, in
gates that keep this bias. As in most papers, p is the probability of any error, and eta = p_Z / (p_X + p_Y):

```python
from scalerqec import CustomNoiseModel

def biased(p, eta=100):
    z, other = p * eta / (1 + eta), p / (2 * (1 + eta))
    channel = f"PAULI_CHANNEL_1({other}, {other}, {z})"
    return CustomNoiseModel(
        after={"two-qubit gate": channel,     # on each of the two qubits
               "one-qubit gate": channel,
               "reset": f"FLIP({p})"},
        before={"measurement": f"FLIP({p})"},
        idle=channel,
    )

print(biased(0.001).apply(codes.surface_code(3).memory(rounds=1, basis="X"))[17:25])  # after the coordinates
```

```text
RX 0 1 2 3 4 5 6 7 8 9 10 11
Z_ERROR(0.001) 0 1 2 3 4 5 6 7 8 9 10 11
R 13 14 15
X_ERROR(0.001) 13 14 15
PAULI_CHANNEL_1(4.9505e-06, 4.9505e-06, 0.000990099) 12 16
TICK
CX 9 3 10 5 11 7 2 13 4 14 8 15
PAULI_CHANNEL_1(4.9505e-06, 4.9505e-06, 0.000990099) 9 3 10 5 11 7 2 13 4 14 8 15 0 1 6 12 16
```

An operation without a rule is an error, not silently perfect. [docs/noise_models.md](noise_models.md) has the tables of all models.

## Thresholds

A family is a function of a size and of the strength of the noise. `threshold` finds the crossing, measures seven points around it for
every size, and fits the usual scaling law, with an error and a measure of how well the law fits:

```python
from scalerqec import threshold

def toric(d, p):
    return codes.toric_code(d).code_capacity(f"X_ERROR({p})", basis="Z")

result = threshold(toric, sizes=(5, 7, 9), ps=(0.05, 0.2), shots=20_000)
print(result)                  # near 0.103, the value of matching for this noise
result.save("toric.json")      # Threshold.load reads it; result.plot() draws it
```

The function may return anything that `logical_error_rate` accepts, and `decoder=` takes the same decoders. So one can compare
decoders or noise models by their thresholds. It may also return a circuit without noise, or a [`Program`](logical.md): then give the
noise model as a function of its strength, as in `threshold(family, sizes, ps, noise=SD6NoiseModel)`. A program needs this,
because its circuit does not contain what discards a shot.

**How to read the result.** chi^2 should be about as large as the number of degrees of freedom. If it is much larger, the points do not
follow the law, and the error of the threshold is enlarged; the summary warns about this. Small codes can follow the law well and still cross
at another place. So the summary also has the threshold without the smallest size: the difference of the two tells how far to trust
the last digits. Take sizes of one kind. For the toric code, for example, even and odd sizes have curves of their own.

**When there is none.** Instead of a threshold, the result can have a reason: the curves do not cross between the limits; they do not
differ by more than chance explains, because the size makes no difference or there are too few shots; or they are too far from the law. Then `result.p`
is not a number.

**Files.** With `file="points.json"` a long run goes on where it was interrupted. Use a new file for every family, noise and decoder. Each point
has a checksum of its circuit, the decoder, the post-selection and the number of rounds, and a file with points of something else is refused.

**Per round.** With `rounds=lambda d: d`, all logical error rates are per round: the rate e at which an observable flips in one of r rounds, if it is flipped at the
end with probability (1 − (1 − 2e)^r) / 2. For K observables that can fail, P per shot is 1 − (1 − q)^K, and the rate per round 1 − (1 − e)^K.

## Is it the right experiment?

Mistakes in a circuit seldom look like mistakes: the logical error rate is only somewhat too high. These are the safeguards.

**What is always checked.** Checks that do not commute are refused, with the numbers of two of them. A schedule is used only if it
measures the checks: for every X and Z check, the X check must come first on an even number of the qubits that they share.
A group is checked for associativity, inverses and generators. That all detectors have a certain value without noise is checked by
Stim for every circuit.

**What is proved.** The checks of a lifted product commute for all matrices over every finite group. An ancilla measures its check and
nothing else exactly if the condition on the schedule holds. Both are theorems in Lean, in
[Families.lean](../verified/prob/ScalerProb/Families.lean), and Lean's own evaluation of these definitions is compared with the
matrices of this package. How the noise of a circuit is sampled is proved as well: [verified/README.md](../verified/README.md).

**Your circuit and your code.** `protects` looks at the operators that the detectors and observables of a circuit watch between two rounds,
which Stim derives from the gates alone. It compares them with the checks and logical operators of the code. The circuit may come from
anywhere:

```python
from scalerqec import protects

code = codes.surface_code(3)
print(protects(codes.with_cz(code.memory(rounds=3)), code))
from_the_right = [2, 1, 0, 5, 4, 3, 8, 7, 6]          # the same code, but the qubits of each row have other numbers
print(protects(code.memory(rounds=3), codes.CheckMatrices(code.hx[:, from_the_right], code.hz[:, from_the_right])))
```

```text
right: the detectors watch all 4 X checks and all 4 Z checks, and the observables 1 logical Z operator
wrong: detector 2 watches an operator that is no product of checks (at TICK 2)
```

**Your circuit and a published one.** `same_experiment` compares two noisy circuits as a decoder sees them. If it says yes, it has found a
numbering of the detectors for which all faults have the same probability and the same effect:

```python
import stim
from scalerqec import same_experiment

mine = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(rounds=3))
other = SD6NoiseModel(0.001).apply(codes.with_cz(codes.surface_code(3).memory(rounds=3)))
print(same_experiment(mine, mine.copy()))
print(same_experiment(mine, other))          # other gates, other noise
```

The observables may be chosen in another way: a logical operator may differ by checks, and the observables of a code with several logical qubits
may have another order or be products of each other. All this does not change how often a decoder fails, so the answer is still yes, and it says
that it holds "up to products" of the observables.

**The distance of a circuit.** `circuit_distance` and `distance_bounds` in `scalerqec.QEC` count the faults that a noisy circuit survives. A bad order of the
gates can halve the distance of a good code:

```python
from scalerqec.QEC import circuit_distance

print(circuit_distance(mine))
```
