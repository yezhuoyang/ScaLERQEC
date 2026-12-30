# Claims about a logical error rate

A number can be **proved**, without a single sample, or **measured** and compared with a claim. Only a proof gives a bound. Both say what the number is about: which program, which noise, which decoder, and which event.

## A theorem

```py
@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)
```

`print` shows it in mathematical notation, with the status of its proof:

```text
theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
  ○ proof for every x and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-29), not checked here
```

| It names | |
|---|---|
| the input | one block `q` of the code `Rep3`, and Z̄(q) has the sign (−1)^x: both values of x are meant |
| the run | the circuit `Wait` with the noise `Flip(p)`, then `Majority`, which gets only d |
| the event | at the end, the sign of Z̄(q) is not (−1)^(x ⊕ c), where c is the answer of the decoder |
| how often | with the probability 3p² − 2p³, for every p up to 1/2 |

- [One example, from paper to proof](one_example.md) has all parts of it, the derivation, and a theorem about five qubits and both bases with a lower and an upper end.
- [What a theorem can say, and what you have to trust](claims_reference.md#theorems)
- [Proved error rates of surface codes and lattice surgery](certify.md)

## The error rate of a memory

`memory_rate` takes a memory and a noise model, and finds both ends. You write no proof. This is the noise SD6 on distance 3 with three rounds:

```python
from scalerqec.claims import memory_rate
from scalerqec.logicalq.noises import SD6
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

Memory = memory_program(SurfaceRound)  # a round of all checks, again and again
rate = memory_rate(Memory(3, 3), SD6, p="1/1000")  # distance 3, three rounds
print(rate.spec)
```

```text
theorem Memory_3_3 (p : ℝ)
p = 1/1000
{ any state }
{ 0.001517578 ≤ ℙ[ c ≠ L ] ≤ 0.001517718 }
L, s, e ← Memory(3, 3)(0)
  q : Surface(3), one logical qubit, prepared with Z̄(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..2}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[2, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
SD6(p)
d ≔ s[0, i] | i ∈ {4..7}, s[r, i] ⊕ s[r + 1, i] | r ∈ {0..1}, i ∈ {0..7}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/20 heavier than a lightest such set of edges
  an edge with the probability P under SD6(p) weighs ln((1 − P)/P)
```

- **`rate.proof.check()`** asks the Lean of your computer. Until then `print(rate)` says that nothing is proved. The file has everything: the code, the program, the noise, the decoder and the rate. Lean needed 131 seconds for the theorem about every p below.
- **Your own case** is another round, [another noise model](noise.md#models-that-many-papers-share), or other numbers. The steps of the round and the model are proved in the same file, so a mistake in them stops it.
- **One theorem for every p**: `memory_rate(Memory(3, 3), SD6, up_to="1/200", at=["1/1000", "1/10000"])` has both ends as formulas, and a line for each p of `at`. With more than 18 detectors the formulas are simpler, for example `(1 − 244.7·p)·2840.4·p² ≤ ℙ[ c ≠ L ] ≤ 2897.1·p² + 2441031·p³` for `Memory(3, 5)` and p ≤ 1/500. The noise can have several rates, such as 5·p, 2·p and p/10 in `SI1000`. If the ends are far apart for small p, take a smaller `up_to`.
- **Only the quiet shots**: `keep="rounds"` is post-selection. A shot counts if no detector of the rounds fires, and the decoder gets those of the last measurements. `rate.often(p)` has both ends of how often this is, and `rate.at(p)` those of the error rate of these shots. `keep=12` says how many of the detectors have to be 0, and then the decoder gets the others. With more than 18 detectors that count for L, Lean counts one and two errors exactly and the others only as shots that count: for `Memory(3, 5)` and p = 1/1000 the ends are 5.48e-5 and 6.57e-5.
- **How it counts** stands below the theorem. With at most 18 detectors that count for L, all their patterns are added up, and the ends are nearly the same. Above that it counts all cases with two errors, or chains of errors. For chains, `d` has only the checks of the same kind as L:

| | detectors for L | p | both ends | found in |
|---|---|---|---|---|
| `Memory(3, 3)` | 16 | 1/1000 | 1.517578e-3 … 1.517718e-3 | 1 s |
| `Memory(3, 5)` | 24 | 1/1000 | 2.25e-3 … 4.19e-3 | 1 s |
| `Memory(3, 5)` | 24 | 1/10000 | 2.80e-5 … 3.03e-5 | 1 s |
| `Memory(5, 2)` | 36 | 1/1000 | 5.90e-5 … 9.20e-5 | 13 s |
| `Memory(5, 3)` | 48 | 1/1000 | 1.12e-4 … 1.87e-4 | 17 s |
| `Memory(5, 5)` | 72 | 1/1000 | 2.17e-4 … 3.91e-4 | 41 s |
| `Memory(5, 3)` | 48 | 1/100 | 1.21e-4 … 0.777: this says nothing | 5 s |

- **Not a memory?** `CertifiedProgram.at("Name", Program(...), SD6(p=p), p)` from `scalerqec.claims.schemes.certified` does the same for a program that returns the bit `L` and the bits `d`. So the [stability experiments of 2408.00758](../reproductions/p2408_00758.py) have both ends: with 9 rounds and p = 1/1000 the rate is between 8.216e-7 and 5.127e-6.
- For chains of errors, install the extra: `pip install "scalerqec[proofs]"`.

### One theorem for every number of rounds

`memory_curve` has formulas of p and of the number of rounds n. The proof is about the start of the memory, one round and the end, so it is as short for a million rounds as for one:

```python
from scalerqec.claims import memory_curve

curve = memory_curve(3)
print(curve.spec)
low, high = curve.at("1/10000", rounds=100)
```

```text
theorem SurfaceMemory_3 (n : ℕ) (p : ℝ)
n ≥ 1, 0 ≤ p ≤ 1/1000
{ any state }
{ (1 − (1 − 2·A)^m)/2 ≤ ℙ[ c ≠ L ] ≤ (n + 1)·p²·U }
{ ℙ[ c ≠ L ] ≤ p²·((n + 1)·U − V), if n ≥ 3 }
{ Q·p²·(408·(n + 1) − 634.8) ≤ ℙ[ c ≠ L ], if n ≥ 3 }
  U ≔ 615.8 + 1.008·10⁵·p
  V ≔ 657.2 + 1.636·10⁵·p + 2.855·10⁷·p²
  A ≔ (1 − 4·p/15)¹⁴⁴·(1 − 10·p/15)⁷⁵·p²·(612.2 − 2408·p)
  m ≔ ⌊(n + 1)/4⌋
  Q ≔ (1 − (8·p/15)²)^(24·n)·(1 − p)^(8·n)·(1 − 2·p/5)¹⁸·(1 − 4·p/15)^(64·n)·(1 − 2·p/3)^(25·n + 9)
L, s, e ← Memory(3, n)(0)
  q : Surface(3), one logical qubit, prepared with Z̄(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..n − 1}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[n − 1, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
SD6(p)
d ≔ s[0, i] | i ∈ {4..7}, s[r, i] ⊕ s[r + 1, i] | r ∈ {0..n − 2}, i ∈ {4..7}, e[i] | i ∈ {0..3}
c ← D(d), for every decoder D with
  c = L(C), where ∂C = d, and C is a lightest such set of edges
  an edge is what one error of SD6(p) flips: one or two bits of d, and maybe L
  it weighs 5 from a level to the next one, 6 in a level, 4 in time, and 4 if it flips one bit alone
  a check on the columns l − 1 and l of the qubits has the level l
```

| d | n | p = 1/1000 | p = 1/10000 | p = 1/1000000 |
|---|---|---|---|---|
| 3 | 3 | 8.68e-4 … 2.02e-3 | 9.83e-6 … 1.83e-5 | 9.97e-10 … 1.81e-9 |
| 3 | 100 | 1.37e-2 … 7.16e-2 | 2.66e-4 … 6.26e-4 | 4.04e-8 … 6.16e-8 |
| 5 | 5 | 8.31e-5 … 4.52e-4 | 1.45e-7 … 3.11e-7 | 1.54e-13 … 3.00e-13 |
| 5 | 100 | 7.72e-4 … 1.06e-2 | 1.21e-6 … 6.91e-6 | 3.87e-12 … 6.63e-12 |
| 7 | 7 | 3.75e-6 … 9.15e-5 | 1.69e-9 … 4.30e-9 | 1.99e-17 … 4.02e-17 |
| 7 | 100 | 3.37e-5 … 1.54e-3 | 5.18e-9 … 7.04e-8 | 3.53e-16 … 6.52e-16 |
| 9 | 9 | 1.55e-7 … 1.73e-5 | 1.60e-11 … 5.23e-11 | 2.27e-21 … 4.70e-21 |
| 9 | 100 | 1.55e-6 … 2.19e-4 | 3.94e-11 … 6.72e-10 | 3.05e-20 … 5.98e-20 |
| 11 | 11 | 6.62e-9 … 3.09e-6 | 1.25e-13 … 5.82e-13 | 2.35e-25 … 4.99e-25 |
| 11 | 100 | 5.51e-8 … 3.09e-5 | 1.60e-13 … 6.12e-12 | 2.51e-24 … 5.21e-24 |

- It is there for the distances 3, 5, 7, 9 and 11. **[`surface_memory`](certify.md#one-theorem-for-every-p)** has the same formulas. That theorem is about a circuit, and this one is about the program in LogicalQ with its code and its noise.
- **`curve.decoder`** is one of these decoders. PyMatching is only tested to be one.
- **Your own round** can take the place of `SurfaceRound`, as `memory_curve(3, memory=Memory)`, if its circuit has the same errors.

#### With the weights of PyMatching

PyMatching calculates its weights from the noise, so they are others for each p. With `weights="near"` one theorem is about all weights in some ranges:

```python
curve = memory_curve(3, weights="near")
circuit = curve.by.memory(3, 9).trial(unproved=True).circuit(noise=SD6(p=0.001))
model = circuit.detector_error_model(decompose_errors=True)
curve.covers(model)  # True
```

```text
c ← D(d), for every decoder D with
  c = L(C), where ∂C = d, and C is a lightest such set of edges
  an edge is what one error of SD6(p) flips: one or two bits of d, and maybe L
  its weights can be any numbers in these ranges, all times one factor:
  11 to 15 from a level to the next one, 11 to 16 in a level, 10 to 12 in time, and 9 to 13 if it flips one bit alone
  a check on the columns l − 1 and l of the qubits has the level l
```

| d | n | p = 1/1000 | p = 1/10000 | p = 1/1000000 |
|---|---|---|---|---|
| 3 | 3 | 5.58e-4 … 5.55e-3 | 6.06e-6 … 4.82e-5 | 6.12e-10 … 4.72e-9 |
| 3 | 100 | 1.37e-2 … 2.14e-1 | 1.54e-4 … 1.73e-3 | 2.33e-8 … 1.69e-7 |
| 5 | 5 | | 6.90e-8 … 1.17e-6 | 7.18e-14 … 1.10e-12 |
| 5 | 100 | | 1.10e-6 … 2.76e-5 | 1.72e-12 … 2.59e-11 |

- **Proved**: both ends, for every decoder whose weights are in the ranges. In this table the upper end is 7 to 16 times the lower one for distance 3, 9.9 times for n = 3 and p = 1/1000. For distance 5 it is 15 to 25 times, and the theorem is only about p ≤ 1/10000.
- **Checked by running**: `curve.covers(model)` calculates the whole numbers with which PyMatching works for this model, and compares them with the ranges.
- **Only tested**: PyMatching finds a lightest set.

### A lower end for every decoder

Is nothing proved about your decoder, as for BP+OSD? Then `least_rate` still finds a lower end. If two sets of three errors change the same bits of d and other logical qubits, then every decoder fails for one of them, whatever it answers.
A search of some seconds finds all such sets, and Lean checks them in the circuit of all rounds:

```python
from scalerqec.claims import least_rate
from scalerqec.logicalq.noises import SD6
from scalerqec.logicalq.rounds import bicycle_round

cycle = bicycle_round("[[72,12,6]]", "Cycle", steps=8)
rate = least_rate(cycle.memory(6, "X", detectors="X", unproved=True), SD6, at=["1/1000"])
print(rate.spec)
low, _ = rate.at("1/1000")  # 1.009e-4, for all six rounds
```

```text
theorem Least_Cycle_6_X (p : ℝ)
0 ≤ p ≤ 1/100
{ q : Bicycle, z : Zeros(36), ∀ i ∈ {0..11}, X̄[i](q) = 1 }
{ ℙ[ ∃ i ∈ {0..11}, X̄[i](q) ≠ (−1)^c[i] ] ≥ 113334·p³ − 11000000·p⁴ − 1380000000·p⁵ − 36200000000·p⁶ }
for t ∈ {0..5} { (q, z, s[t] ← Cycle(q, z)) ∥ SD6(p) }
(q, d ← Checks(q, s)) ∥ nothing
c ← D(d), for every decoder D
```

- **One end only.** A decoder can be as bad as it likes, so there is no upper end, and `rate.at` has 1 in its place.
- **What it covers:** one round that is repeated, or a memory of `memory_program`, with the checks of one kind. Four errors or fewer must never change a logical qubit unseen, and some six do. If this is not so, an error says it.
- **The unit of a paper:** with `each=True` there is a second statement about 1 − (1 − ℙ[E])^(1/n), the rate of one of n rounds. The formula is the paper's. It assumes that all rounds are equally good and independent.
- The search needs the extra "search". To read a record, or the statement, give the four numbers as `terms`: then nothing is searched.

### Before the proof: a forecast

How close can both ends be, and what does a proof have to count for it? The sampler knows this in seconds:

```python
from scalerqec.claims import forecast

plan = forecast(Memory(5, 3), SD6, p="1/1000", decoder="pymatching")   # for a paper: its decoder
print(plan)
```

```text
Memory(5, 3) at p = 1/1000: ℙ[ c ≠ L ] ≈ 0.000146 (0.00013 to 0.00016), measured with PyMatching in 1 s

errors   so many  then c ≠ L  of the rate   ends, if all up to here are counted   within ×2
     2     5.7 %           –            –   0 … 0.00891
     3     0.8 %       1.3 %         71 %   0.000104 … 0.00101      × 9.8         p ≤ 1.2e-04
     4   0.084 %       4.5 %         25 %   0.000141 … 0.000216     × 1.5         p ≤ 1.0e-03
     5   0.007 %       6.9 %        3.3 %   0.000146 … 0.000151     × 1           p ≤ 1.0e-03
```

So three errors are not enough at p = 1/1000, and from p = 1.2·10⁻⁴ on they are. `plan.enough(1e-4)` says this for any smaller p from the same run, and `plan.plot()` draws it.
A forecast is no end: a value that was measured stands in no theorem.

## The error rate of a circuit that prepares a state

`kept_rate` takes a program that prepares one logical qubit, without a decoder. A shot counts only if every result is 0 that the specification says is 0, here `s`. At the end all checks of the code are measured without errors, and they have to be 1. This prepares |0̄⟩ of the Steane code, with SD6 from above:

```python
from scalerqec.claims import kept_rate
from scalerqec.logicalq import *
from scalerqec.logicalq.library import Color


@program
def Zero():
    q = qubits()
    a = zero()
    q[0] = plus()
    q[2] = plus()
    q[6] = plus()
    q[1] = zero()
    q[3] = zero()
    q[4] = zero()
    q[5] = zero()
    tick()
    CX(q[2], q[1])
    CX(q[0], q[3])
    CX(q[6], q[5])
    tick()
    CX(q[2], q[3])
    CX(q[0], q[5])
    CX(q[6], q[4])
    tick()
    CX(q[2], q[4])
    CX(q[0], q[1])
    CX(q[6], q[3])
    tick()
    CX(q[0], a)
    tick()
    CX(q[1], a)
    tick()
    CX(q[2], a)
    tick()
    s = measure(Z(a))  # Z̄ once more
    ensures(q in Color(3), 1 >> Z̄(q), 1 >> (-1) ** s)
    return q, s


state = kept_rate(Zero, SD6, up_to="1/100", at=["1/1000"])  # one theorem for every p
print(state.spec)
```

```text
theorem Zero (p : ℝ)
0 ≤ p ≤ 1/100
{ any state }
{ P₀(p)·k(p) ≤ ℙ[ d = 0 ] ≤ P₀(p)·K(p),
  f(p)/K(p) ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ F(p)/k(p) }
  P₀(p) ≔ (1 − 2·p/3)⁴·(1 − 4·p/5)³·(1 − 14·p/15)³·(1 − p)⁴²
  k(p) ≔ 1 + 41.0577·p² + 268.655·p³ + 2914.34·p⁴ + 26850.9·p⁵ + 231636·p⁶
  K(p) ≔ 1 + 41.0578·p² + 268.656·p³ + 2914.35·p⁴ + 26851·p⁵ + 231637·p⁶ + 1933590·p⁷
  f(p) ≔ 0.288888·p² + 57.304·p³ + 836.669·p⁴ + 10051.6·p⁵ + 98946.8·p⁶
  F(p) ≔ 0.288889·p² + 57.304·p³ + 836.67·p⁴ + 10051.7·p⁵ + 98946.9·p⁶ + 1933590·p⁷
(q, s ← Zero()) ∥ SD6(p)
(q, e ← FinalChecks(q)) ∥ nothing
  q : Color(3), one logical qubit
d ≔ s, e[i] | i ∈ {0..5}
no decoder: only the shots with d = 0 count
```

- **At one p**: `state.at("1/1000")` is 3.4702447e-7 … 3.4702549e-7, and `state.often("1/1000")` is how often a shot is kept, 0.95137. With `p="1/1000"` instead of `up_to`, the theorem has these numbers.
- **The event** is what the specification says about a logical operator, here `1 >> Z̄(q)`. For another one there is `event="YYYYYYY"`, one letter for each qubit.
- **`state.proof.check()`** asks Lean for all of it: the code, the program, the noise, and both numbers. It needed 40 seconds and 2 GB.

## A claim that is measured

`Test` puts together a program with its noise and its decoder, and what is claimed about them:

```python
from scalerqec import SD6NoiseModel, Test, codes

circuit = codes.surface_code(5).memory(rounds=5)
test = Test("Memory", circuit, SD6NoiseModel(0.0003), claims="P[fail] <= 1e-5 by measure")
test.measure(seconds=30)
print(test.brief)
```

```text
test Memory ⊨ ℙ[fail] ≤ 10⁻⁵ by measure   -- CONFIRMED: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4)
-- fail ≔ L ≠ c: the observable L0 is not what the decoder answers, c
-- .review says what was tested, print(…) shows the program
```

`=` before a number means that it was computed, without a statistical error, and `≈` that it was measured, with its 95 % interval. `test.answer.diagnose()` shows why the circuit fails.

**`test.review`** is [one page](claims_reference.md#the-review) for a person who has to decide whether to believe the number: what was tested, how the number was found and checked, what is proved
about it, and what is assumed.

| Word | What was measured |
|---|---|
| CONFIRMED | the claim is true for every number in the 99.9 % interval, or for the computed number |
| REFUTED | it is true for none of them |
| OPEN | everything else, and the text says why |

These words are not about a proof. A proved number has ✓ or ○, as above.

```python
print(test.claim("P[fail] <= 5e-6 by measure"))
print(test.claim("P[fail] <= 9e-6 by measure"))
```

```text
ℙ[fail] ≤ 5·10⁻⁶ by measure   REFUTED: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4)
ℙ[fail] ≤ 9·10⁻⁶ by measure   OPEN: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4). The interval that decides is wider, (7.2 to 10.0): about 10 times more shots can decide it
```

`by measure` says that a measurement is enough for this claim. Without it only a proof is, and the claim stays OPEN. `assert test.confirmed` is a line for a test suite.

## More

- [Everything that can be claimed](claims_reference.md#what-can-be-claimed): `≤` and `≥`, a value with an error, a pseudothreshold, discarded shots, a mean
- [Many distances and rates](claims_reference.md#many-distances-and-rates) in one test
- [The number of a paper](claims_reference.md#the-number-of-a-paper), and whether yours agrees with it
- [Programs with `if` and `while`](claims_reference.md#programs-with-if-and-while)
- [A test as a text](claims_reference.md#a-test-is-a-text), and [why many claims about one number are allowed](claims_reference.md#when-a-claim-gets-its-word)

```{toctree}
:hidden:

claims_reference
```
