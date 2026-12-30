# Proved error rates

A simulation estimates a logical error rate. Here both ends are theorems about the circuit, the noise and the decoder. Each is the last line of a derivation in Hoare logic, and Lean 4 has checked it.

```python
from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import error_rate

circuit = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(rounds=3, common_readout=True))
rate = error_rate(circuit, "blossom on one basis", at_least="1/1000", at_most="1/700")
print(rate.claim)
print(rate)
```

```text
proved
ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≥ 1.029e-3   proved, for every decoder that gets the detectors of one basis
ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 1.305e-3   proved, for blossom on one basis
m[i] is the last result of qubit i, measured in Z; c is the answer of the decoder, and ⊥ if it has none
```

You need no Lean for this: the package has a record of each theorem in the table. `print(rate.derivation())` shows [every step of both](certify_reference.md#the-derivations).

## Memory of Z̄ in the rotated surface code

| Each row is about | |
|---|---|
| code | one block `q : Surface(d)`, and its only logical qubit |
| input | \|0̄⟩, prepared by a reset of all data qubits; the table has no row for \|1̄⟩ |
| program | d rounds of all checks, then every data qubit is measured in Z, with the results m[i] |
| noise | `SD6(1/1000)`: every gate, preparation, measurement and waiting step has an error with probability 1/1000, also the first reset and the last measurement |
| event E | c = ⊥ ∨ (⊕ i ∈ Z̄, m[i]) ⊕ c ≠ 0, where c is the answer of the decoder, and ⊥ if it has none |

<!-- rates: SD6 -->
| d | c reads | L ≤ ℙ[E], any decoder | ℙ[E] ≤ U, `blossom` | U / L | ℙ[c ≠ ⊥ ∧ E] ≤ U, `matching` | Lean, for `blossom` |
|---|---|---|---|---|---|---|
| 3 | Z checks | 1.029e-3 | 1.305e-3 | 1.27 | 1.305e-3 | 34 s |
| 3 | all checks | 6.659e-4 | 1.305e-3 | 1.96 | 1.305e-3 | 34 s |
| 5 | Z checks | 1.430e-4 | 2.377e-4 | 1.66 | 2.396e-4 | 55 s |
| 7 | Z checks | 1.556e-5 | 3.514e-5 | 2.26 | 3.599e-5 | 5 min |
| 9 | Z checks | not proved | not proved |  | 4.949e-6 |  |
| 13 | Z checks | not proved | not proved |  | 8.368e-8 |  |
| 17 | Z checks | not proved | not proved |  | 1.256e-9 |  |
| 21 | Z checks | not proved | not proved |  | 1.642e-11 |  |
<!-- end -->

- **c reads** the detectors of the Z checks, which see Z̄, or those of all checks. `"blossom on one basis"` reads the first ones, and `"blossom"` all. More detectors can help a decoder, so L is smaller for all checks.
- **L**: for every function c of these detectors, so for every program, too.
- **U**: for the program of `blossom`. For `matching` it is the same without c = ⊥: nothing is proved about how often its check refuses an answer. In [the cross-check](certify_reference.md#cross-check-by-measurement) this never happened.
- **Born's rule**: these are probabilities of the results of this circuit, from its state vector, with all gates and signs.

The same for [the X basis](certify_reference.md#memory-in-the-x-basis), [a measurement of Z̄⊗Z̄ by lattice surgery](certify_reference.md#lattice-surgery) and [other noise](certify_reference.md#other-noise).

## One theorem for every p

For the distances 3, 5, 7, 9 and 11, one theorem is about every p up to 1/1000 and each number of rounds. Its ends are formulas:

```python
from scalerqec import SD6NoiseModel, codes, logical_error_rate
from scalerqec.certify import surface_memory

memory = surface_memory(7)
print(memory)
low, high = memory.at(1e-6, rounds=1000)  # fractions

circuit = SD6NoiseModel(1e-3).apply(codes.surface_code(7).memory(7, common_readout=True))
answer = logical_error_rate(circuit, decoder=memory.decoder)  # samples, with the decoder of the theorem
```

```text
theorem SurfaceMemory(7)   for every p ≤ 1/1000
  { |0̄⟩ }  Memory(7, r) ∥ SD6(p) ;  c ← matching(s)     for 1 ≤ r ≤ 100000
      { ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ p⁴ · ((r + 1) · (6.571·10⁶ + 5.03·10⁹ p + 2.381·10¹² p² + 1.505·10¹⁵ p³) − [r ≥ 4] · (1.245·10⁷ + 1.282·10¹⁰ p + 7.187·10¹² p²)) }
      { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ Q · p⁴ · (3.678·10⁶ (r + 1) − 9.391·10⁶) }     for r ≥ 7
      Q = (1 − (8p/15)²)¹⁶⁸ʳ · (1 − p)⁴⁸ʳ · (1 − 2p/5)⁹⁸ · (1 − 4p/15)⁴⁵⁶ʳ · (1 − 2p/3)⁸⁹ʳ⁺⁴⁹
      { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ F · p⁴ · ((1 − 0.01549 (r + 1) p) · (3.678·10⁶ (r + 1) − 9.391·10⁶) − (r + 1) · (8.315·10⁸ p + 2.467·10⁵)) }     for r ≥ 7 and p ≤ 1/1000
      F = (1 − (8p/15)²)¹⁶⁸ʳ · (1 − 2p²/3)⁹⁸ · (1 − p/(15 − 58p))⁹⁴⁵⁵ · (1 − 58p/15)⁴
      { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ F · p⁴ · ((1 − 0.001234 (r + 1) p) · (3.678·10⁶ (r + 1) − 9.391·10⁶) − (r + 1) · (7.282·10⁸ p + 1.934·10⁴)) }     for r ≥ 7 and p ≤ 1/2000
      F = (1 − (8p/15)²)¹⁶⁸ʳ · (1 − 2p²/3)⁹⁸ · (1 − p/(15 − 58p))⁹⁴⁵⁵ · (1 − 58p/15)⁴
  { |0̄⟩ }  Memory(7, r) ∥ SD6(p) ;  c ← D(s)     for every r ≥ 1 and every decoder D
      { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ ½ (1 − (1 − 2A)^⌊(r + 1)/4⌋) }
      A = (1 − 4p/15)¹⁰⁰⁸ · (1 − 10p/15)²⁸⁹ · p⁴ · (2.177·10⁶ − 3.781·10⁷ p)
  ○ proof recorded (Lean 4.33.1, 2026-12-30), not checked here
  T: the errors.  s: the checks that they flip.  L(T) = 1 if they flip Z̄, and 0 if not.
  [r ≥ 4] = 1 from 4 rounds on, and 0 for fewer.
  matching: a lightest set of errors, with the weights 5 for a step to another level, 6 for one in a level, 4 for one in time or at a side.
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/surface_memory-dark.svg">
    <img src="images/surface_memory-light.svg" alt="Logical error rate of the rotated surface code against p, for the distances 3 to 11: the two proved ends for every p up to 1/1000, and samples between them." width="760">
  </picture>
</p>

With d rounds the ends are

<!-- uneven -->
| d | p = 1/1000 | p = 1/10000 | p = 1/1000000 | Lean |
|---|---|---|---|---|
| 3 | 8.68e-4 … 2.02e-3 | 9.83e-6 … 1.83e-5 | 9.97e-10 … 1.81e-9 | 29 s, 2.3 GB |
| 5 | 8.31e-5 … 4.52e-4 | 1.45e-7 … 3.11e-7 | 1.54e-13 … 3.00e-13 | 32 s, 2.5 GB |
| 7 | 5.96e-6 … 9.15e-5 | 1.80e-9 … 4.30e-9 | 1.99e-17 … 4.02e-17 | 99 s, 3 GB |
| 9 | 3.39e-7 … 1.73e-5 | 1.97e-11 … 5.23e-11 | 2.27e-21 … 4.70e-21 | 4 min, 5.2 GB |
| 11 | 6.62e-9 … 3.09e-6 | 1.89e-13 … 5.82e-13 | 2.35e-25 … 4.99e-25 | 9 min, 5.9 GB |
<!-- end -->

with 10 d rounds

<!-- long -->
| d | p = 1/1000 | p = 1/2000 | p = 1/10000 |
|---|---|---|---|
| 3 | 9.32e-3 … 2.14e-2 | 2.64e-3 … 4.98e-3 | 1.17e-4 … 1.88e-4 |
| 5 | 9.95e-4 … 5.23e-3 | 1.70e-4 … 5.15e-4 | 1.74e-6 … 3.44e-6 |
| 7 | 9.11e-5 … 1.07e-3 | 1.01e-5 … 4.26e-5 | 2.29e-8 … 4.91e-8 |
| 9 | 6.36e-6 … 1.97e-4 | 4.96e-7 … 3.13e-6 | 2.50e-10 … 6.04e-10 |
| 11 | 5.96e-8 … 3.41e-5 | 2.03e-8 … 2.10e-7 | 2.42e-12 … 6.74e-12 |
<!-- end -->

and with the option `weights="balanced"`, a decoder for which they are closer together for small p, with d rounds

<!-- balanced -->
| d | p = 1/1000 | p = 1/10000 | p = 1/1000000 | Lean |
|---|---|---|---|---|
| 3 | 1.26e-3 … 2.18e-3 | 1.43e-5 … 1.95e-5 | 1.45e-9 … 1.92e-9 | 3 s, 1.1 GB |
| 5 | 1.82e-4 … 6.98e-4 | 3.18e-7 … 4.45e-7 | 3.38e-13 … 4.27e-13 | 7 s, 1.3 GB |
| 7 | 1.01e-5 … 1.90e-4 | 4.58e-9 … 7.25e-9 | 5.41e-17 … 6.68e-17 | 13 s, 1.7 GB |
| 9 | 2.07e-7 … 4.80e-5 | 4.92e-11 … 9.79e-11 | 6.97e-21 … 8.56e-21 | 46 s, 2.6 GB |
| 11 | 6.62e-9 … 1.14e-5 | 4.18e-13 … 1.19e-12 | 7.85e-25 … 9.65e-25 | 81 s, 4.4 GB |
<!-- end -->

- **Which decoder**: `memory.decoder` is the program `matching` with the weights of the theorem. With `"uneven"` it fails less often: for d = 7 and p = 1/1000 we measured 2.7e-5, and 5.5e-5 with `"balanced"`. So `"uneven"` is the
  default.
- **Why the ends are close**: Lean counts sets of h = (d + 1)/2 errors after which *every* lightest C has L(C) ≠ L(T), so the decoder cannot give L(T). With Q nothing else happens. This is good for small p and few rounds.
- **With other errors**: F only says that no other error is *close* to the h errors. All others may happen, and Lean takes away how likely it is that they change the answer: (r + 1) · (… p + …) for arcs of errors, and … (r + 1) p for ways
  from side to side. So the ends stay close for long memories. There is one such end for p ≤ 1/1000, and for d = 7 and 9 a better one for p ≤ 1/2000. For d = 11 there is only the one for p ≤ 1/2000, so its lower end has a step there. `at` takes the largest end that is about your p.
- **The first and the last round**: (r + 1) · (…) counts a way from side to side once for each layer in which it can start. The second bracket takes away those that would leave the memory. Lean counts what stays in a memory of
  4 rounds (3 for d = 3), and each further round adds one layer.
- **Every decoder**: `memory.least(p, rounds)` is a lower end for each decoder that reads the Z checks. It cannot be close to the rate of one of them.
- **Lean** adds up all ways from side to side once, with p left open. So the time does not depend on p or on the number of rounds, and the package keeps 45 kB for all of these theorems instead of their proofs. `memory.check()` makes the
  proof again.
- **The samples** in the picture are no part of a proof. They have the weights of the theorem, and [the script](https://github.com/yezhuoyang/ScaLERQEC/blob/main/verified/rates/picture.py) draws nothing if one of them does not fit.

`memory.summary(rounds=9)` is a picture for one number of rounds, and `.measured(...)` adds your own numbers to it.

## Which distance is enough

```python
from scalerqec.certify import distance_for

found = distance_for(1e-12, p=1e-4)  # with d rounds, or rounds=1000
print(found)
found.distance, found.decoder  # 11, and the decoder for which this is proved
```

```text
The rotated surface code with d rounds and the noise SD6, p = 1/10000: which distance d has a rate of at most 1e-12?
  ✓ d = 11 is enough:   ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ 5.82e-13   with the decoder of surface_memory(11)
  ✓ d = 3 to 9 are not:   ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ 3.94e-12 for d = 9   with every decoder
```

This needs no Lean and no sample: it asks the theorems. In each cell stands the smallest distance that is proved to be enough for this rate, and then the largest one that is proved not to be:

<!-- distances -->
| rate | p = 1/1000 | p = 1/2000 | p = 1/10000 | p = 1/100000 |
|---|---|---|---|---|
| 1e-6 | 21, 7 | 9, 5 | 5, 3 | 3, – |
| 1e-9 | 31, 11 | 19, 11 | 9, 7 | 5, 3 |
| 1e-12 | 39, 11 | 25, 11 | 11, 9 | 7, 5 |
| 1e-15 | 47, 11 | 29, 11 | 17, 11 | 9, 7 |
<!-- end -->

For the distances between them neither is proved. In a notebook, `found` is a picture with both ends for each distance.

### One theorem for every distance

`surface_memory(d)` counts all ways for one distance. In this theorem d is a variable, too, so it is there for each size, and for more noise:

```python
from scalerqec.certify import every_surface_memory

every = every_surface_memory()
low, high = every.at(1e-4, distance=25)  # with 25 rounds
print(every)
```

```text
theorem SurfaceMemory   for every odd d ≥ 3 and every r ≥ 1
  { |0̄⟩ }  Memory(d, r) ∥ SD6(p) ;  c ← matching(s)     for p ≤ p₀, with one of these lines, and (r + 1) (42d² + 39d − 3) < 1056964597
      { ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ (r + 1) · h · K · (p/p₀)ʰ / μᵈ }     with h = (d + 1)/2
      p₀ = 1/580      μ = 1.121   K = 0.157
      p₀ = 1/1000     μ = 2.412   K = 0.2862
      p₀ = 1/10000    μ = 10.59   K = 0.4554
      p₀ = 1/100000   μ = 35.77   K = 0.5024
      p₀ = 1/1000000  μ = 115.3   K = 0.5169
      and 21 more lines: `strengths`
  { |0̄⟩ }  Memory(d, r) ∥ SD6(p) ;  c ← D(s)     for p ≤ p₀, every size, and every D with { ∃ C, ∂C = s } c ← D(s) { ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C) }
      { ℙ[ c ≠ L(T) ] ≤ the same }
  { |0̄⟩ }  Memory(d, r) ∥ SD6(p) ;  c ← D(s)     for p ≤ 1/2 and every decoder D
      { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ ½ (1 − (1 − 2A)⁽ʳ⁺¹⁾ᵈ) }
      A = (d choose h) · (2p/3)ʰ · (1 − 2p/3)ʰ⁻¹
  ○ proof recorded (Lean 4.33.1, 2026-12-30), not checked here
  SD6(p): gate p, idle p, wait p, measure p, reset p.
  T: the errors.  s: the checks that they flip.  L(T) = 1 if they flip Z̄, and 0 if not.
  C is lightest: no other set that flips the same checks has fewer errors. matching is the program of such a decoder.
  Every μ is larger than 1, so for p ≤ 1/580 the rate goes to 0 for large d: the threshold is at least 0.17%.
```

- **How it is derived**: a set that changes the answer has a way from side to side, and at least half of its edges are errors. Between the errors it has gaps. A gap is counted by its two ends only, so three numbers are enough for all ways of all
  lengths. Lean's kernel checks two inequalities for them: all gaps behind one error, with the next error, cost at most 1. Each line of the theorem has other numbers, and `at` takes the best one.
- **The threshold**: each μ is larger than 1. So below p = 1/580 every decoder that answers with a lightest set gets better with d. [Fowler's proof for matching](https://arxiv.org/abs/1206.0800) has 7.4·10⁻⁴ for a similar noise. [Simulations](https://arxiv.org/abs/0905.0531) find
  7.8·10⁻³. The proof adds up all ways from side to side, so it counts many sets of errors more than once.
- **For d ≤ 11** the ends of `surface_memory(d)` are much closer, and `distance_for` takes those.
- **The lower end** counts only errors in one straight row of data qubits. It is far below the rate of a decoder.
- The circuit is a family in Lean with d, r and the rates of the noise as variables. That it is the circuit of `codes.surface_code(d).memory(r, common_readout=True)` with its noise is compared for some sizes and four noise models, and not proved for all.

### Other noise

The proof in Lean is made once, for all noise models that have one rate, a number times p, for each of: gate, idle, wait, measure, reset. For your own model only the two inequalities of each line are new:

```python
from scalerqec import NoiseModel, SI1000NoiseModel

every_surface_memory(SI1000NoiseModel).at(1e-4, distance=17)
distance_for(1e-12, p=1e-4, noise=SI1000NoiseModel)  # 17 is enough, and 5 is not

def mine(p):  # only what waits and what is measured has errors
    return NoiseModel(p, p_1q=0, p_2q=0, p_reset=0, p_resonator_idle=p)

every_surface_memory(mine)  # Lean proves it now, in 5 seconds
```

| Noise | The threshold is at least | Rate ≤ 10⁻¹² | Lower end |
|---|---|---|---|
| SD6: all rates are p | 1/580 = 0.17 % | d = 11 for p = 10⁻⁴ | every decoder |
| SI1000: measure 5p, reset 2p, idle p/10, wait p/10 and 2p | 1/1200 = 0.08 % | d = 17 for p = 10⁻⁴ | every decoder |
| `mine`: wait p, measure p | 1/170 = 0.58 % | d = 11 for p = 10⁻⁴ | none |

- SD6 and SI1000 come with the package. For other noise Lean and the [compiled rules](certify_reference.md) have to be here: `scalerqec lean --build rates`.
- **The lower end** needs that every data qubit can flip in each layer, also in the first and the last one. In `mine` a preparation has no errors, so the theorem has no lower end.
- The decoder has the weight 1 for every edge, whatever the noise is. So for noise with very different rates the upper end is far above the rate.
- `ValueError` says which rate does not fit, for example one that does not depend on p.

## How it is derived

| | Rules | What the decoder has to do with it |
|---|---|---|
| **U** | H-decoder, H-union, H-weaken, H-promise, H-born | its program has a proof: c is what a lightest correction C with ∂C = s does to Z̄, if at most 64 detectors fired |
| **L** | H-twins, H-weaken, H-noise, H-born | nothing: two sets of errors look the same to every decoder, and do different things to Z̄ |

| Which decoder? | Upper end | Lower end |
|---|---|---|
| `"blossom"`, `"blossom on one basis"` | yes, for the same event as the lower end | yes |
| `"matching"`, `"matching on one basis"` | yes, for c ≠ ⊥. It decodes hundreds of times faster | yes |
| PyMatching, union-find, BP+OSD, correlated matching and all others | no: about the program of PyMatching nothing is proved, and no derivation starts from the proofs of the others yet | yes, the one for any decoder |

If more than 64 detectors fire, `"blossom"` has no answer: c = ⊥, and this is inside the event E. For a large code or much noise take `blossom(one_basis=True, most=256)` from `scalerqec.decoders`, with any even
number up to 1024. `error_rate` names the number that is enough. If a circuit has more detectors than this number, there is an upper end only on one basis.

## What you have to trust

| | |
|---|---|
| **proved** | both numbers, for the circuit, its noise and the decoder in the theorem. Without errors, every detector and the logical value are 0 |
| **tested** | the theorem has the circuit that Stim reads from your file: Lean prints the source it has stored, and Python compares it line by line with what Stim reads. The gates have the matrices of Stim |
| **assumed** | the noise model describes your device |

[Other circuits, a check on your computer, and how the proof goes](certify_reference.md)
