# Large codes and qLDPC codes

This page says which codes, noise models and decoders the package can deal with at which size, how long it takes, and what sets the
limit. It also shows how to analyse a qLDPC code of your own.

**In short:**

* **Surface codes up to d = 31.** One thread and a minute for d = 17, four processes and one to four minutes for d = 21, 25 and 31. The rate at
  a tenth of the noise, such as 4e-34, comes from the same run.
* **Bicycle codes.** [[72,12,6]] takes half a minute on one thread. For [[144,12,12]] four minutes with four processes mostly give an error of 11 to 25 %,
  also where it fails twice in 10^8 shots. For [[288,12,18]] this time is enough at p = 0.005 (8.5e-4 ± 13 %). At p = 0.004 it takes 20 minutes
  (1.7e-5 ± 34 %), and at p = 0.003 four minutes only tell what the rate is probably below.
* **Color codes** up to d = 11, **toric codes**, and **hypergraph product codes** with up to 450 data qubits and 32 logical qubits.
* **All kinds of noise**: uniform, SD6, SI1000, EM3, phenomenological, code capacity, biased, a rate of its own for every place, crosstalk,
  erasure and leakage. Phenomenological noise and all that follow it were tried with a surface, a toric, a color, a bicycle and a product
  code.
* **Decoders**: PyMatching, the BP+OSD of this package, the decoders of `ldpc` and of sinter, and your own.

You always call the same function, `logical_error_rate`, which chooses the method. For the surface code with d = 17 and the noise SI1000:

```python
from scalerqec import SI1000NoiseModel, SurfaceCode, logical_error_rate

answer = logical_error_rate(SurfaceCode(17), noise=SI1000NoiseModel(0.001), seconds=180, scales=(1, 0.1))
print(answer)
print(answer.at(0.1))  # a tenth of the noise, from the same run
```

```text
LER = 6.885e-09, 95 % interval [6.28e-09, 7.70e-09]
  event: L ≠ c: the observable L0 is not what the decoder answers, c
  method: min_weight. Plain Monte Carlo would need about 3e+20 shots for this accuracy at all scales, 1e+08 years here; min_weight took 9 s.
  check: the ladder gives 5.76e-09 [4.2e-09, 9e-09] and min_weight 6.89e-09 (z = 0.8)
  noise: SI1000NoiseModel, p = 0.001; decoder: PyMatching; 2 minutes
at 0.1 times the noise: LER = 3.314e-18, 95 % interval [3.12e-18, 3.54e-18]
  event: L ≠ c: the observable L0 is not what the decoder answers, c
  method: min_weight. The same run as for the scale 1.
  check: the ladder gives 5.76e-09 [4.2e-09, 9e-09] and min_weight 6.89e-09 (z = 0.8)
  noise: SI1000NoiseModel, p = 0.001; decoder: PyMatching; 2 minutes
```

This is one thread. The value has the same precision with `seconds=60`. Most of the time is for the independent check. The answer always
says whether there was one, or how much time it needs.

These are the answers for the largest codes. All circuits are memory experiments in the basis X with d rounds (color codes: `memory_xyz` of
Stim). "Uniform" is the noise of Stim's generator with its four rates equal to p. It is not what `p=0.001` means in `logical_error_rate`, see
[noise_models.md](noise_models.md#sid-uniform-depolarizing-noise). The bicycle and product codes have the detectors of one basis only, and
for all noise but SD6 a common readout. So the row "bicycle code [[144,12,12]], 0.001, SI1000" is

```python
from scalerqec.QEC import bicycle_code

circuit = bicycle_code("[[144,12,12]]").memory(rounds=12, basis="X", detectors="X", common_readout=True)
noisy = SI1000NoiseModel(0.001).apply(circuit)
```

| Circuit | p | Noise | LER | LER at p / 10 | Method, time | Other methods |
|---|---|---|---|---|---|---|
| surface code d = 17 | 0.003 | uniform | 1.67e-5 ± 4.7 % | 5.09e-15 ± 2.2 % | `min_weight`, 57 s | `ladder` 1.7e-5 ± 26 % |
| surface code d = 17 | 0.003 | SD6 | 3.05e-4 ± 4.2 % | 1.54e-13 ± 1.2 % | `min_weight`, 58 s | `ladder` 3.5e-4 ± 14 %; `stratified` 2.9e-4 ± 13 %; Stim 2.98e-4 ± 3.7 % |
| surface code d = 17 | 0.003 | SI1000 | 4.44e-4 ± 7 % | 9.99e-14 ± 1.5 % | `min_weight`, 57 s | `stratified` 4.0e-4 ± 12 %; Stim 4.40e-4 ± 3.4 % |
| surface code d = 17 | 0.001 | uniform | 3.25e-10 ± 5.1 % | 1.90e-19 ± 4.3 % | `min_weight`, 14 s | `ladder` 3.2e-10 ± 12 % |
| surface code d = 17 | 0.001 | SD6 | 8.11e-9 ± 5.2 % | 5.73e-18 ± 3.6 % | `min_weight`, 57 s | `ladder` 1.0e-8 ± 58 % |
| surface code d = 17 | 0.001 | SI1000 | 7.29e-9 ± 4.9 % | 3.24e-18 ± 3.3 % | `min_weight`, 18 s | `ladder` 8.2e-9 ± 26 % |
| surface code d = 21 | 0.001 | uniform | 3.00e-12 ± 4.8 % | 1.31e-23 ± 4.3 % | `min_weight`, 144 s, 4 processes | `ladder` 3.3e-12 ± 24 % |
| surface code d = 21 | 0.001 | SI1000 | 1.33e-10 ± 5.2 % | 4.36e-22 ± 4.6 % | `min_weight`, 120 s, 4 processes | `ladder` 1.1e-10 ± 20 % |
| surface code d = 25 | 0.001 | uniform | 2.72e-14 ± 4 % | 8.03e-28 ± 5.1 % | `min_weight`, 62 s, 4 processes | `ladder` 2.6e-14 ± 56 % |
| surface code d = 25 | 0.001 | SI1000 | 2.33e-12 ± 5.1 % | 4.63e-26 ± 4.2 % | `min_weight`, 249 s, 4 processes | `ladder` below 5.4e-12 |
| surface code d = 31 | 0.001 | uniform | 2.24e-17 ± 3.6 % | 3.60e-34 ± 1.7 % | `min_weight`, 124 s, 4 processes | `ladder` below 1.1e-15 |
| color code d = 11 | 0.001 | uniform | 3.4e-6 ± 20 % |  | `ladder`, 200 s, 4 processes | `splitting` 4.7e-6 ± 46 %; `stratified` 1.7e-6 ± 54 %; Stim 4.1e-6 ± 34 % |
| bicycle code [[72,12,6]] | 0.001 | uniform | 1.22e-4 ± 5 % |  | Monte Carlo, 25 s | `ladder` 1.20e-4 ± 3.4 %; `splitting` 1.17e-4 ± 6.1 %; Stim 1.16e-4 ± 3.4 % |
| bicycle code [[72,12,6]] | 0.001 | SD6 | 2.06e-4 ± 5 % |  | Monte Carlo, 17 s | `ladder` 1.98e-4 ± 6.6 %; `splitting` 1.8e-4 ± 15 %; Stim 1.98e-4 ± 2.7 % |
| bicycle code [[72,12,6]] | 0.001 | SI1000 | 4.42e-4 ± 5 % |  | Monte Carlo, 12 s | `ladder` 4.58e-4 ± 4.4 %; `splitting` 4.3e-4 ± 12 %; Stim 4.53e-4 ± 2 % |
| bicycle code [[144,12,12]] | 0.002 | uniform | 2.2e-6 ± 17 % |  | `ladder`, 199 s, 4 processes | `splitting` 3.1e-6 ± 50 %; `stratified` 2.2e-6 ± 35 %; Stim 2.4e-6 ± 33 % |
| bicycle code [[144,12,12]] | 0.002 | SD6 | 8.6e-6 ± 11 % |  | `ladder`, 200 s, 4 processes | `splitting` 7.5e-6 ± 27 %; `stratified` 6.0e-6 ± 24 %; Stim 7.8e-6 ± 19 % |
| bicycle code [[144,12,12]] | 0.002 | SI1000 | 4.9e-5 ± 11 % |  | `stratified`, 196 s, 4 processes | `ladder` 4.5e-5 ± 13 %; `splitting` 3.3e-5 ± 21 %; Stim 4.3e-5 ± 10 % |
| bicycle code [[144,12,12]] | 0.001 | uniform | 1.8e-8 ± 24 % |  | `ladder`, 207 s, 4 processes | `splitting` below 6.0e-8; `stratified` below 6.4e-7 |
| bicycle code [[144,12,12]] | 0.001 | SD6 | 5.0e-8 ± 38 % |  | `ladder`, 832 s, 4 processes | `splitting` below 4.8e-7; `stratified` below 8.1e-7 |
| bicycle code [[144,12,12]] | 0.001 | SI1000 | 1.9e-7 ± 20 % |  | `ladder`, 199 s, 4 processes | `splitting` 8.3e-8 ± 55 %; `stratified` 1.7e-7, between 1.9e-8 and 9.2e-7 |
| bicycle code [[288,12,18]] | 0.005 | uniform | 8.5e-4 ± 13 % |  | Monte Carlo, 206 s, 4 processes |  |
| bicycle code [[288,12,18]] | 0.004 | uniform | 1.7e-5 ± 34 % |  | Monte Carlo, 1220 s, 4 processes |  |
| bicycle code [[288,12,18]] | 0.003 | uniform | below 2.4e-5 |  | Monte Carlo, 206 s, 4 processes |  |
| product code [[450,32,8]] | 0.001 | uniform | 7.5e-6 ± 21 % |  | Monte Carlo, 209 s, 4 processes |  |

(± is the standard error. The LER at p / 10 comes from the same run and belongs to the decoder that was made for p. "Other methods" are
independent runs of up to 250 s with four processes, or 60 s on one thread. Two rows had more time: [[144,12,12]] with SD6 at p = 0.001,
where 200 s give 49 %, and [[288,12,18]] at p = 0.004. Times on one thread are CPU times, those with four processes are
times by the clock on a busy computer. The preparation of the circuit is not in them: 3 s for d = 17, 12 s for d = 25, and 1 s for the
bicycle codes.)

* At p = 0.001 the run stops when it has reached 5 %. At p = 0.003 failures of d = 17 are 30,000 to 60,000 times as frequent, but come
  from many more kinds of chains: a minute gives 4 to 7 % there.
* The *distance* of the surface code decides less about the time than one may think: from d = 17 to 25 the rate falls by a factor of
  10,000 (uniform noise), and the time of `min_weight` on one thread for the same precision grows from 11 s to 75 s, most of it for its tables.
* For bicycle codes the time goes into the decoder. The shots that decide about a rare failure have many faults: one with 100 faults takes 7
  ms for [[144,12,12]], an ordinary one 0.04 ms. So 200 s give 11 to 17 % at p = 0.002, and 20 to 50 % at p = 0.001.

**More rounds than the distance.** The surface code with d = 11 (uniform noise, p = 0.001) has the rates 6.2e-7, 1.60e-6 and 3.27e-6 with
22, 55 and 110 rounds, ± 1 % after a minute each on one thread. Every further round adds 3.0e-8, so two short runs tell what a long one
would give. For d = 17 it is 2.1e-11 for a round (6.9e-10, 1.39e-9 and 2.2e-9 with 34, 68 and 100 rounds). This is the way to very long
circuits, too: beyond about 120 rounds of d = 17 the tables of `min_weight` need more than 1.5 GB, so it refuses, and the `ladder` wants 1.3
hours for 200 rounds. [[72,12,6]] with 100 rounds has 3.5e-3 ± 8 % after a minute (SD6, p = 0.001).

**The largest circuits that we tried.** The largest product code is [[625,25]] with 8 rounds
(SD6, p = 0.001): between 1.3e-4 and 4.3e-4 after a minute, by Monte Carlo. The largest one that BP+OSD has decoded is [[756,16,34]] with 90
rounds and the detectors of both kinds: 68,040 detectors, 2.8 million kinds of faults, 80 s of preparation, 2.9 GB. A shot at p = 0.001 has
670 faults there and takes 1.6 s, so this shows that it runs, and no more.

**Confirmed by longer runs.** The `ladder` has nothing in common with `min_weight` but the table of faults and the decoder. With more time it
finds the same rates. The first rows are for circuits of the table above, which are memories in the basis X. With uniform noise they fail 1.4
to 1.6 times as often as the memory in the basis Z:

| Surface code, p = 0.001 | `ladder` | Time | `min_weight` |
|---|---|---|---|
| d = 17, SD6 | 8.57e-9 ± 4.1 % | 27 minutes | 8.11e-9 ± 5.2 % |
| the same at p = 0.0001 | 6.8e-18 ± 13 % | the same run | 5.73e-18 ± 3.6 % |
| d = 17, SI1000 | 6.84e-9 ± 4.4 % | 27 minutes | 7.29e-9 ± 4.9 % |
| d = 25, SI1000 | 2.18e-12, between 1.7e-12 and 3.3e-12 | 54 minutes, 4 processes | 2.33e-12 ± 5.1 % |
| d = 31, uniform | 5.6e-17, less than 1.1e-15 | 45 minutes, 4 processes | 2.24e-17 ± 3.6 % |
| d = 17, uniform, basis Z | 1.93e-10 ± 9 % | 6 minutes | 2.28e-10 ± 0.3 % |
| d = 21, uniform, basis Z | 2.00e-12 ± 6 % | 54 minutes, 4 processes | 2.02e-12 ± 1 % |
| the same at p = 0.0001 | 8.7e-24, between 6.6e-24 and 1.4e-23 | the same run | 1.11e-23 |
| d = 25, uniform, basis Z | 1.89e-14 ± 11 % | 4 hours | 1.75e-14 ± 2 % |

For d = 31 the `ladder` only excludes that the rate is much larger: 17 % would take it about 19 hours. But the rates lie on one line: with
uniform noise they fall by the factors 10.4, 10.5 and 10.7 for every step of 2 in the distance, from 17 to 21, to 25 and to 31.

For [[90,8,10]] (SD6, p = 0.001) Monte Carlo with Stim's sampler gave 2.57e-6 ± 8 %, from 57 million shots in 18 minutes. Eight runs of
`logical_error_rate` with other seeds, a minute each, gave 2.4e-6 to 3.9e-6, and all eight intervals contain that rate.

**Other noise at d = 17**, one thread, 60 s:

| Noise | p | LER | Method, time | Other methods |
|---|---|---|---|---|
| biased, 99 % phase flips | 0.002 | 2.74e-6 ± 5.1 % | `min_weight`, 47 s | `ladder` 2.56e-6 ± 8.6 % |
| a rate of its own for every place, from p / 30 to 25 p | 0.001 | 5.20e-9 ± 5.8 % | `min_weight`, 18 s | `ladder` 4.7e-9 ± 21 % |
| phenomenological | 0.01 | 1.77e-7 ± 5 % | `min_weight`, 14 s | `ladder` 1.6e-7 ± 11 % |
| code capacity, 2 rounds | 0.05 | 8.11e-5 ± 4.6 % | `min_weight`, 6 s | `ladder` 8.20e-5 ± 1.6 %; `min_weight` 8.35e-5 ± 0.24 % |
| uniform, and errors on four qubits | 0.001 | 5.2e-10 ± 51 % | `ladder`, 59 s | `ladder` 5.54e-10 ± 4.6 %; `splitting` 6.1e-10 ± 31 % |
| erasure, with heralds, and uniform noise of p / 10 | 0.02 | no failure, probably below 7.2e-05 | Monte Carlo, 60 s | `ladder` 2.2e-07, with an interval up to 1e-05 |
| uniform, and leakage with p / 10 | 0.001 | 2.7e-05, with an interval up to 8e-05 | Monte Carlo, 60 s | Monte Carlo 2.85e-5 ± 7.8 % |

* `min_weight` needs a decoder that does pure minimum-weight matching. Errors on four qubits, heralds of erasures and leakage take this away.
  Then only the `ladder` and Monte Carlo are left for a code of this size.
* With errors on four qubits there are so many kinds of failure that a minute of the `ladder` tells only the order of magnitude. The two
  other values come from 18 minutes with four processes each. All three answers warn that nothing excludes failures with fewer than the 8
  or 9 faults that they met.
* With erasures a shot has 160 faults, and the `ladder` wants 15 minutes. The value of 2.2e-7 took 29 minutes with four processes. Its interval
  goes up so far because it allows for kinds of failure that this run did not meet; without them the standard error would be 8 %.
* With leakage nothing is faster than Monte Carlo at this size. The second value took 12 minutes with four processes.

## Your own qLDPC code

All you need are the two check matrices, with a row for every check and a column for every data qubit (0 and 1; numpy or
scipy.sparse). Here they come from a product of two Hamming codes, [[58,16,3]]:

```python
import numpy as np
from scalerqec import SD6NoiseModel, logical_error_rate
from scalerqec.QEC import css_memory, hypergraph_product

hamming = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])
code = hypergraph_product(hamming, hamming)
hx, hz = code.hx, code.hz  # or your own matrices

circuit = css_memory(hx, hz, rounds=3, basis="Z", schedule=code.schedule, detectors="Z")
answer = logical_error_rate(SD6NoiseModel(0.001).apply(circuit), seconds=60, scales=(1, 0.1))
print(answer)
print(answer.at(0.1))  # a tenth of the noise, from the same run
```

A shot fails if *any* of the k observables is predicted wrongly. Papers often give the rate per round,
`1 - (1 - answer.ler) ** (1 / rounds)`, and count the failures of both bases. The second basis needs its own run with
`basis="X"`; for rare failures the two rates add up.

## The circuits

`css_memory(hx, hz, rounds, basis)` prepares all data qubits in 0 (or +), measures all checks in every round, and then the data
qubits. It finds the k logical operators itself, and all of them are observables. Qubits are numbered in the order data, ancillas of the
X checks, ancillas of the Z checks. The coordinates of a detector are (check, round, kind) with kind 0 for X and 1 for Z. The
circuit has no noise; every noise model works on it ([noise_models.md](noise_models.md)).

**The schedule matters.** A fault on an ancilla spreads to all data qubits that it meets afterwards. So the order of the gates decides how
many faults make a logical error.

* If you give no schedule, all X checks go first and all Z checks second, in as few steps as possible: as many as the largest number of
  ones in a row or a column, for each of the two kinds. This is always right, but rarely the best circuit.
* A schedule of your own is two integer matrices of the shapes of `hx` and `hz`: the time step 1, 2, ... of the gate at every 1 of
  the check matrix. X and Z gates may share a time step. It is refused, with the reason, if a check would not be measured: the
  proof is that the X check goes first on an even number of the qubits that it shares with a Z check, for all pairs.
* So check your schedule: `distance_bounds(noisy_circuit)` of `scalerqec.QEC` says how many faults a logical error needs. The lower
  bound is a proof, the upper bound is a logical error that was found.

| Code | Schedule | Steps with gates | Rounds | Faults for a logical error | Time |
|---|---|---|---|---|---|
| [[72,12,6]] | automatic | 12 | 6 | 4 | 1 s |
| [[72,12,6]] | published | 7 | 6 | 6 | 1 s |
| [[90,8,10]] | published | 7 | 9 | 8 | 4 s for the bounds 6 and 8; 2 minutes for the proof |
| [[108,8,10]] | published | 7 | 9 | 8 | 6 s for the bounds 6 and 8; 2 minutes for the proof |
| [[144,12,12]] | published | 7 | 9 | 7 to 10 | 8 s for the bounds 6 and 10 |
| [[98,18,4]], a hypergraph product | from `hypergraph_product` | 6 | 4 | 4 | 1 s |
| toric code of distance d | from `hypergraph_product` | 4 | d | d | below 1 s |

(SD6 noise, one basis at a time, both bases checked. The authors of the bicycle codes give 6, 8, 8 and 10 as upper bounds. For the
longer proofs, `distance._MOST_SETS` of `scalerqec.QEC` was raised to 10^9.)

**Codes that are built in:**

| Function | Codes |
|---|---|
| `bicycle_code("[[144,12,12]]")` | the bivariate bicycle codes of Bravyi et al. ([arXiv:2308.07915](https://arxiv.org/abs/2308.07915)): [[72,12,6]], [[90,8,10]], [[108,8,10]], [[144,12,12]], [[288,12,18]], [[360,12,24]], [[756,16,34]], with their circuit of depth 7 |
| `bicycle_code(l, m, a, b)` | others of this kind, such as `bicycle_code(12, 6, "x^3 + y + y^2", "y^3 + x + x^2")`. With three terms in each polynomial they get the same circuit |
| `hypergraph_product(h1, h2)` | the product of two classical codes, with the cardinal circuit of [arXiv:2109.14609](https://arxiv.org/abs/2109.14609): X and Z checks at the same time. The distance of this circuit is that of the code ([arXiv:2308.15520](https://arxiv.org/abs/2308.15520)). Two repetition codes give the surface code, two rings the toric code |

All three return a `CheckMatrices`: `code.hx`, `code.hz`, `code.schedule`, and `code.memory(rounds, basis)` is the circuit.

**Two options** change the size of the problem and the noise:

* `detectors="Z"` leaves out the detectors of the X checks in a Z memory. The problem for the decoder becomes seven times smaller, and
  decoding 20 times faster. But the decoder cannot see any more that a Y error is an X and a Z error, so it fails more often:

  | Circuit, p = 0.003, memory X | `detectors="X"`: LER, time per shot | `detectors="XZ"` (the default) |
  |---|---|---|
  | [[72,12,6]], 6 rounds, SD6 | 1.23e-2, 0.033 ms | 2.7e-3, 0.77 ms |
  | [[72,12,6]], 6 rounds, SI1000 | 3.30e-2, 0.056 ms | 1.5e-2, 1 ms |
  | [[98,18,4]], 4 rounds, uniform | 6.28e-2, 0.025 ms | 2.62e-2, 0.65 ms |

  Both numbers are right, for two different decoders. Say which one you give. Most published numbers for bicycle codes are of the first
  kind.
* `common_readout=True` measures all ancillas in one step of their own. Use it for SI1000 and other noise in which the readout takes long.
  Without it, [[72,12,6]] fails 5 times as often with SI1000 at p = 0.001, and the noise model warns you
  ([noise_models.md](noise_models.md#qldpc-and-other-css-codes)).

## Decoders

| `decoder=` | What it is | Codes |
|---|---|---|
| nothing | the decoder that suits the circuit: PyMatching, with correlations if there are heralds of erasures, or else BP+OSD (see below) | all |
| `"pymatching"` | minimum-weight matching | surface, toric and repetition codes |
| `"correlated"` | PyMatching in two passes. Fewer failures, three times slower | the same |
| `"correlated_by_basis"` | the same with better parts of errors: often fewer failures again, but not the numbers of sinter ([the difference](automatic.md#which-decoder)) | the same |
| `"bposd"` | the BP+OSD of this package: belief propagation, then ordered statistics | all |
| `"certified"` | minimum-weight matching in which a proved program checks every answer ([decoders.md](decoders.md)). 2 to 10 times slower than PyMatching, and more where over a hundred detectors fire in a shot. Where matching does not suit the circuit, an exact search, only for few qubits and little noise | all; those without matching need `pip install "scalerqec[search]"` |
| `"matching"`, `"matching on one basis"` | only this matching, with or without the detectors that see no observable. [`error_rate`](certify.md) knows the same names, and has proved ends for them | as for `"pymatching"` |
| `"blossom"`, `"blossom on one basis"` | matching as [one program with a proof](decoders_reference.md#matching-as-one-program). About 2 ms for each shot with d = 5, hundreds of times slower than `"matching"`. `error_rate` has proved ends for them, too | the same |
| a decoder of `scalerqec.decoders`, or one in the language for decoders | it says what it promises, and how this is known ([decoders.md](decoders.md)) | what the decoder can do |
| `"separate_xz"`, or `decoding.SeparateXZ` | X and Z checks decoded apart, each by the BP+OSD of this package. `partial(decoding.SeparateXZ, decoder=...)` takes any other decoder of this table | CSS codes in a memory of the basis `"X"`, `"Z"` or `"XZ"` |
| `decoding.EachObservable` | one matching for each observable, with the checks that are near it. For transversal gates, after which errors flip more than two detectors. `partial(decoding.EachObservable, decoder=decoders.matching(), groups=...)` takes another decoder, and says which detectors belong together | patches with a boundary |
| `windows.Windows`, `windows.InSteps` | any decoder of this table, a few rounds at a time, or some detectors first and then the others (see below) | what the decoder can do |
| an object of the package `ldpc`, such as `SinterLsdDecoder(max_iter=30, bp_method="ms")` from `ldpc.sinter_decoders`, or another decoder for sinter | | what the decoder can do |
| a function or class of your own | it gets the `stim.DetectorErrorModel` of the circuit and returns an object with the method `decode_batch(shots)` | what the decoder can do |

**Which decoder suits a circuit?** PyMatching if all errors can be split into parts that flip at most two detectors, and if it does not
decode many single errors wrongly that BP+OSD corrects (0.7 % of the noise is the limit; this is measured before the first shot). So
surface, toric and repetition codes get PyMatching; color codes, codes with flags and all other qLDPC codes get BP+OSD. The answer names
the decoder.

**A decoder of your own:** `decode_batch` gets one row for every shot, with a bool for every detector, and returns one row for every shot,
with 0 or 1 for every observable. `Greedy` in `benchmark/scale.py` is an example with 20 lines. Equal shots must get equal predictions. A
decoder that is written in Python works with all methods, but the time for a shot decides what you can reach.

**How good are they?** Failures on the same shots, and the time for a shot on one thread. `ldpc` is version 2.4.1 with 30 iterations, and
its decoders differ in the kind of belief propagation and in what follows it:

| Circuit | Shots | BP+OSD of this package | `ldpc`: product-sum, serial, `osd_cs` 10 | product-sum, `osd_cs` 60 (default of `stimbposd`) | min-sum, `osd_cs` 10 | product-sum, LSD |
|---|---|---|---|---|---|---|
| [[72,12,6]], 6 rounds, uniform, 0.005 | 2,000 | 127, 0.10 ms | 135, 45 ms | 171, 29 ms | 234, 14 ms | 270, 12 ms |
| the same, SI1000, 0.003 | 5,000 | 217, 0.07 ms | 250, 41 ms | 291, 25 ms | 372, 12 ms | 448, 10 ms |
| [[144,12,12]], 12 rounds, uniform, 0.005 | 1,000 | 8, 1.2 ms | 45, 640 ms | 64, 700 ms | 87, 600 ms | 136, 110 ms |
| [[225,9]] hypergraph product, 4 rounds, uniform, 0.004 | 1,000 | 81, 0.5 ms | 146, 400 ms | 201, 310 ms | 206, 200 ms | 325, 97 ms |
| color code d = 7, 7 rounds, uniform, 0.005 | 2,000 | 64, 0.3 ms | 40 in the first 1,000 (ours 30), 1,100 ms | 99, 100 ms | 219, 57 ms | 196, 42 ms |

Without errors in the gates the differences are smaller. With code capacity and phenomenological noise and codes of up to 225 qubits, the
BP+OSD of this package fails between 11 % less and 4 % more often than the best of these decoders, and 12 % more often for the toric code
with d = 10. For larger codes it fails less often: with code capacity noise (p = 0.1) by 9 % for [[288,12,18]], 19 % for [[360,12,24]] and
42 % for [[756,16,34]], and with phenomenological noise (p = 0.04, four rounds) by 24 % for [[288,12,18]]. It never took more than a
sixteenth of their time ([some of these comparisons](../QEPG/engine/README.md#the-bposd-decoder)).

It starts belief propagation up to six times, with five iterations each. If a circuit has more than 1000 detectors, or no errors in the
gates, the last three starts have twenty. This halves the failures of [[288,12,18]] with 18 rounds at p = 0.005 (43 instead of 80 of
5,000), and shots with many faults take up to 1.8 times as long. With more than 800 detectors, ordered statistics decoding looks at more
errors, which saves another third of the failures (68 instead of 108 of 3,000 at p = 0.0055) for 1.5 times the time. `BpOsd(circuit.detector_error_model(), iterations=...)` of
`scalerqec.bp_osd` is a decoder with other numbers.

**The BP+OSD of a publication.** With one number as `scale` there is one start, and `osd` names what follows belief propagation, as in the
package `ldpc`:

```python
from functools import partial
from scalerqec import BpOsd, SD6NoiseModel, codes, logical_error_rate

circuit = SD6NoiseModel(0.003).apply(codes.bicycle_code("[[72,12,6]]").memory(6, detectors="Z"))
usual = partial(BpOsd, schedule="parallel", scale=0, iterations=30)  # min-sum; scale=0: 1 - 2^-k in iteration k
combinations = partial(usual, osd="osd_cs", order=40)  # one change: one error more, or two of the first 40
exhaustive = partial(usual, osd="osd_e", order=10)  # the best of 2^10 changes
plain = partial(usual, osd="osd_0")  # no change
alone = partial(usual, osd=None)  # belief propagation alone
print(logical_error_rate(circuit, decoder=combinations))
```

Belief propagation alone finds nothing for some shots, and these are counted as logical errors, as if an observable differed from the answer. Bit for bit the answers are not those of `ldpc`, because this
decoder computes with integers. On the same shots both fail equally often, up to chance. Failures with 30 iterations of min-sum in the
parallel schedule, `BpOsd` and then `ldpc`:

| Circuit | Shots | `osd_0` | `osd_cs` 7 | `osd_cs` 40 | `osd_e` 10 | `None` | the default search |
|---|---|---|---|---|---|---|---|
| [[72,12,6]], 6 rounds, SD6, 0.005 | 3,000 | 704, 686 | 550, 548 | 518, 519 | 684, 662 | 1,398, 1,389 | 532 |
| surface code d = 5, 3 rounds, 0.01 | 10,000 | 287, 281 | 197, 198 | 187, 187 | 279, 275 | 1,880, 1,873 | 189 |

With its six starts, the decoder `"bposd"` fails in 308 and 139 of these shots.

**A few rounds at a time.** A quantum computer cannot wait for the last round. `Windows` decodes `width` rounds, keeps the errors that
begin in the first `commit` of them, and goes on with the rest:

```python
from functools import partial
from scalerqec import SD6NoiseModel, codes, logical_error_rate
from scalerqec.windows import InSteps, Windows

circuit = SD6NoiseModel(0.004).apply(codes.surface_code(5).memory(20))
print(logical_error_rate(circuit, decoder=partial(Windows, width=10, commit=5, decoder="correlated")))
z_checks_first = partial(InSteps, steps=lambda at: at[2] == 0)
print(logical_error_rate(circuit, decoder=z_checks_first))
```

`InSteps` is the general form: each detector belongs to a step, and what the errors that a step has found flip elsewhere is undone before
the next step. With it, X errors can be decoded first, and then Z errors with what is known by then. If the decoder explains what it sees
in every step, the errors that were kept explain all detectors together. Failures on the same shots of memories with SD6 at p = 0.004,
with detectors of both bases for the surface code and of one for the other code:

| Circuit | Decoder in the windows | Shots | half the distance | the distance | twice the distance | all rounds |
|---|---|---|---|---|---|---|
| surface code d = 5, 20 rounds | `"pymatching"` | 100,000 | 12,816 | 7,273 | 7,022 | 7,018 |
| the same | `"correlated"` | 100,000 | 9,550 | 4,672 | 4,446 | 4,400 |
| [[72,12,6]], 12 rounds | `"bposd"` | 20,000 | 1,750 | 1,637 | 1,649 | 1,652 |

The columns are widths of the windows; each window keeps the errors of about half of its rounds. For matching, the windows split an error only into
parts of one basis.

Where matching works, it is the fastest. Surface code with d = 7, 7 rounds, SD6, p = 0.005:

| | PyMatching | PyMatching with correlations | BP+OSD of this package | `Greedy`, in Python |
|---|---|---|---|---|
| LER | 4.4e-2 | 2.9e-2 | 2.3e-2 | 2.3e-1 |
| time per shot | 0.02 ms | 0.06 ms | 0.3 ms | 1.7 ms |

**Shots with many faults take longer.** The methods for rare events decode many of these. As long as belief propagation finds the solution,
BP+OSD is fast; above a certain number of faults it is not. Times in ms, for the circuits at p = 0.001:

| Code (SD6; * uniform) | usual number of faults | 5 faults | 10 | 20 | 30 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| [[72,12,6]] | 3 | 0.010 | 0.033 | 0.21 | 0.57 | 0.89 | 1.1 | 1.2 |
| [[144,12,12]] | 12 | 0.024 | 0.038 | 0.11 | 0.30 | 0.90 | 6.8 | 13 |
| [[288,12,18]] | 36 | 0.082 | 0.12 | 0.22 | 0.35 | 1.1 | 4.3 | 18 |
| [[450,32,8]], product code * | 23 | 0.053 | 0.078 | 0.16 | 0.33 | 0.80 | 3.5 | 22 |
| color code d = 7 * | 1 | 0.14 | 0.35 | 0.87 | 1.2 | 1.6 | 1.7 | 1.8 |
| color code d = 11 * | 6 | 0.20 | 0.40 | 1.0 | 2.0 | 4.5 | 10 | 15 |
| [[72,12,6]], `detectors="XZ"` | 4 | 0.19 | 0.45 | 1.4 | 3.1 | 7.8 | 15 | 24 |
| [[144,12,12]], `detectors="XZ"` | 17 | 1.6 | 2.1 | 4.4 | 6.1 | 16 | 44 | 206 |

If you call the decoder yourself, give it 500 shots or more at a time: a shot alone takes 6 to 13 times as long as one of many. The code
is written for processors with AVX2. Others get plain code with the same results, which took 8 to 19 times as long (with GCC 1.7 times) on the same x86
computer; it was not measured on ARM.

## Compared with published numbers

The circuits of the bicycle codes are those of Bravyi et al. ([arXiv:2308.07915](https://arxiv.org/abs/2308.07915)). We repeated the
simulation of their Figure 3a: d rounds with the noise SD6 between two perfect ones, all logical X and Z operators at once, X and Z
detectors decoded separately. Their decoder is BP+OSD with up to 10,000 iterations of min-sum, the parallel schedule and a search of
order 7. This is one point of the figure:

```python
from functools import partial
from scalerqec import BpOsd, SD6NoiseModel, codes, decoding, logical_error_rate

theirs = partial(BpOsd, schedule="parallel", scale=0, iterations=10_000, order=7)
circuit = codes.bicycle_code("[[72,12,6]]").memory(6, "XZ")
result = logical_error_rate(circuit, noise=SD6NoiseModel(0.004), decoder=partial(decoding.SeparateXZ, decoder=theirs), seconds=30)
print(1 - (1 - result.ler) ** (1 / 6))          # per round
```

The table has failures per round. In brackets are the ratios to the published numbers, which were read from the figure and have standard
errors of about 10 %:

| Code, decoder | p = 0.001 | p = 0.002 | p = 0.003 | p = 0.004 | p = 0.005 | p = 0.006 |
|---|---|---|---|---|---|---|
| [[72,12,6]], published | 7.1e-5 | 9.2e-4 | 5.7e-3 | 1.5e-2 | 3.4e-2 | 6.8e-2 |
| the same settings | 6.7e-5 (0.94) | 8.5e-4 (0.92) | 4.6e-3 (0.81) | 1.5e-2 (1.02) | 4.0e-2 (1.18) | 7.7e-2 (1.13) |
| our default settings | 5.9e-5 (0.83) | 7.4e-4 (0.80) | 3.7e-3 (0.66) | 1.2e-2 (0.81) | 3.0e-2 (0.90) | 6.2e-2 (0.92) |
| [[90,8,10]], published | 5.1e-6 | 1.3e-4 | 1.3e-3 | 6.7e-3 | 2.3e-2 | 6.4e-2 |
| the same settings | 6.0e-6 (1.17) | 1.2e-4 (0.94) | 1.2e-3 (0.92) | 7.5e-3 (1.11) | 2.6e-2 (1.13) | 6.7e-2 (1.05) |
| our default settings | 4.6e-7 (0.09) | 3.0e-5 (0.24) | 4.0e-4 (0.30) | 2.4e-3 (0.36) | 1.0e-2 (0.45) | 3.0e-2 (0.47) |
| [[108,8,10]], published | 3.2e-6 | 6.7e-5 | 9.4e-4 | 5.4e-3 | 1.8e-2 | 5.8e-2 |
| the same settings | 2.2e-6 (0.69) | 8.5e-5 (1.27) | 8.5e-4 (0.90) | 5.7e-3 (1.07) | 2.1e-2 (1.18) | 5.4e-2 (0.93) |
| our default settings | 2.0e-7 (0.06) | 1.0e-5 (0.15) | 1.9e-4 (0.21) | 1.5e-3 (0.28) | 7.5e-3 (0.41) | 2.6e-2 (0.45) |
| [[144,12,12]], published | 2.4e-7 | 2.0e-5 | 4.0e-4 | 3.5e-3 | 1.4e-2 | 5.3e-2 |
| the same settings | | 1.8e-5 (0.91) | 4.2e-4 (1.04) | 3.1e-3 (0.89) | 1.6e-2 (1.17) | 5.2e-2 (0.99) |
| our default settings | 8.2e-9 (0.03) | 1.4e-6 (0.07) | 5.3e-5 (0.13) | 5.8e-4 (0.17) | 4.9e-3 (0.35) | 2.4e-2 (0.45) |
| [[288,12,18]], published | | | | 2.7e-4 | 4.4e-3 | 3.2e-2 |
| our default settings | | | | 5.7e-6 (0.02) | 4.6e-4 (0.10) | 9.7e-3 (0.30) |

(Standard errors, with the same settings: up to 9 %, but 14 to 19 % for [[90,8,10]] at p = 0.001, [[108,8,10]] at 0.002 and [[144,12,12]]
at 0.003, and about 40 % for [[108,8,10]] at 0.001 and [[144,12,12]] at 0.002. With the default settings: up to 13 %, but 20 % for
[[144,12,12]] at p = 0.001, and 37 % for [[288,12,18]] at 0.004, where seven failures were seen.)

* With the same settings the numbers agree: the deviations at all 24 points together (p = 0.0005 included) are as large as the errors of
  both sides let one expect (chi-square 23).
* The default settings of this package fail less often: for the codes of distance 10 and 12 half as often at p = 0.006, and 11 to 30 times less
  often at 0.001. The decoder repeats belief propagation with other factors and orders until three starts end in equally likely
  solutions with the same prediction, with at most six starts.
* So the decoder belongs to a published number like the noise does. Do not mix decoders in one plot.

## What limits the size

**Not the circuit.** It becomes a table of all its faults, once. That takes seconds, also for circuits that nobody can decode in a
reasonable time (d rounds, p = 0.001, SD6 for the bicycle codes and uniform noise for the others, checks of one kind only):

| Code | Qubits | Detectors | Kinds of faults | Faults per shot | Preparation | Memory | Time per shot |
|---|---|---|---|---|---|---|---|
| surface d = 9 | 161 | 720 | 1,945 | 4 | 0.5 s | 106 MB | 0.006 ms |
| surface d = 17 | 577 | 4,896 | 13,873 | 26 | 3 s | 148 MB | 0.04 ms |
| surface d = 25 | 1,249 | 15,600 | 45,001 | 82 | 9 s | 268 MB | 0.18 ms |
| color d = 11 | 136 | 495 | 16,422 | 6 | 0.5 s | 117 MB | 0.22 ms |
| [[72,12,6]] | 144 | 252 | 2,232 | 3 | 0.1 s | 99 MB | 0.006 ms |
| [[144,12,12]] | 288 | 936 | 8,784 | 12 | 0.4 s | 109 MB | 0.04 ms |
| [[288,12,18]] | 576 | 2,736 | 26,208 | 36 | 1.0 s | 129 MB | 0.37 ms |
| [[756,16,34]] | 1,512 | 13,230 | 129,276 | 178 | 4 s | 246 MB | 17 ms |
| [[98,18,4]], product code | 196 | 245 | 2,058 | 3 | 0.1 s | 98 MB | 0.006 ms |
| [[450,32,8]], product code | 900 | 2,025 | 18,450 | 23 | 1.0 s | 123 MB | 0.15 ms |

(One thread of an Intel Core i9-13900F next to other work. Surface codes with matching, the others with BP+OSD. The surface codes have the
detectors of both kinds, as Stim writes them.)

**Frequent failures: the time to decode one shot.** Monte Carlo needs 400 failures for a standard error of 5 %, and 100 for 10 %. At an LER
of 1e-6 the latter are 10^8 shots: a little more than an hour on one thread, for the surface code with d = 17 as for [[144,12,12]]. With
`workers=4` it takes a quarter of this.

**Rare failures: the number of faults that a failure needs.** The rare-event methods work with shots that have n faults, for all n between
the smallest number that can fail and the number that fails often, and each of these shots has to be decoded. Shots with many faults take
long, above all with BP+OSD (see the table above). So there is a *shortest useful run*. A method that gets less time refuses and says how
much it wants. One thread, and in brackets the relative standard error after this time ("useless": more than 100 %; empty: not tried, or not
possible):

| Circuit, noise, p | `ladder` | `min_weight` | `splitting` |
|---|---|---|---|
| surface 9, uniform, 0.001 | 2 s (19 %) | 1 s (3 %) | 5 s (55 %) |
| surface 13, uniform, 0.001 | 17 s (40 %) | 1 s (9 %) |  |
| surface 17, uniform, 0.001 | 109 s (35 %) | 4 s (10 %) |  |
| surface 21, uniform, 0.001 |  | 12 s (21 %) |  |
| surface 25, uniform, 0.001 |  | 52 s (21 %) |  |
| color 7, uniform, 0.001 | 3 s (useless) |  | 7 s (60 %) |
| color 9, uniform, 0.001 | 22 s (31 %) |  | 30 s (67 %) |
| [[72,12,6]], SD6, 0.001 | 2 s (41 %) |  | 6 s (34 %) |
| [[90,8,10]], SD6, 0.001 | 28 s (30 %) |  | 28 s (87 %) |
| [[144,12,12]], SD6, 0.001 | 178 s (51 %) |  | 240 s |
| [[450,32,8]], uniform, 0.003 | 15 min |  | 175 s |

Half the error takes four times as long, as always. `min_weight` counts the chains of faults that just suffice for a failure. This works
only with PyMatching, and there it is the best method for low rates.

**Kinds of failure that nobody has met.** A run counts the kinds of failure that it meets. For PyMatching, a search of its graph tells how few faults can
fail. For BP+OSD there is no such search, and no sampling method can exclude that some rare set of two or three faults is decoded wrongly.
The answer then says how much that could be, for example "nothing excludes failures with fewer faults than those that were met (5 or more):
at noise scale 1 they could add up to 1.2e-06, which is not in the interval" ([[144,12,12]], SD6, p = 0.001).

For the bicycle codes we looked for such sets with a test of its own, which is not in the package. It decodes sets of faults that hang
together because they have common detectors (SD6, p = 0.001, detectors of one kind). All sets with one and two faults were tried, and
those with three faults of [[72,12,6]] and [[90,8,10]]. The others are random: they grow from one fault by a neighbour of any of their faults,
again and again:

| Code | 1 fault | 2 faults | 3 faults | 4 faults | 5 faults |
|---|---|---|---|---|---|
| [[72,12,6]] | 0 of 2,232 fail | 0 of 110,700 | 15,530 of 9,094,176 | 3,386 of 250,000 | 10,843 of 250,000 |
| [[90,8,10]] | 0 of 4,590 | 0 of 235,755 | 213 of 19,872,180 | 87 of 250,000 | 398 of 250,000 |
| [[144,12,12]] | 0 of 8,784 | 0 of 455,112 | 0 of 1,000,000 | 0 of 1,000,000 | 1 of 1,000,000 |

So for [[144,12,12]] nothing speaks for failures with fewer than five faults. The 213 sets of [[90,8,10]] add at most 2 % to its logical error
rate at p = 0.001, but they decide it at p = 0.0001: alone they give 1.7e-11 there, and the `ladder` finds 2.4e-11 (7.8e-12 to 7.8e-11). A
perfect decoder would correct them, because a logical error of this circuit needs 8 faults.

**Memory.** One thread needs 100 to 150 MB for nearly all codes with BP+OSD in the table below, 150 to 260 MB for the surface codes with
d = 9 and 13, and 350 MB for d = 17 (600 MB with 51 rounds). Four processes need 200 to 800 MB for the bicycle codes, 1.3 GB for d = 21,
2.1 to 2.3 GB for d = 25 and 2.5 to 3.3 GB for d = 31. Most of it are the tables of `min_weight`, which know the shortest chains of faults.
They may take up to 1.5 GB; the toric code with d = 8 needs 1.0 GB on one thread.

**What does not limit the size** is the logical error rate itself. A rate of 1e-19 takes no longer than one of 1e-10, because it comes from
the same samples: `answer.at(0.1)`.

## All results

Made with `python benchmark/scale.py`. The front door ran with its defaults, so it ended when the standard error was 5 %, or after 60 s on
one thread ("x 4": 200 s with four processes, 250 s for the surface codes, and more for two of the bicycle codes). Times on one thread are CPU times, those with four processes are
times by the clock. The preparation of the circuit is not in them.

The last column compares the value with other runs of the same circuit: one or two methods that the front door did not use, and Monte Carlo
with the sampler of Stim where it could expect ten failures. "+1.0" means that the value is one standard error above that of the other
run (the errors of both are taken together). In brackets: one of the two results is so rough that the comparison would not notice a factor
of two. The methods of this package have the decoder and the table of faults in common, Stim only the decoder.

All circuits are memory experiments with d rounds in the basis X (color codes: `memory_xyz` of Stim), and code capacity has two rounds. The
decoder of the bicycle and product codes sees the checks of this basis only; with "XZ" it sees all. These codes have a common readout for all
noise but SD6. The functions in `NOISE` of `benchmark/scale.py` say what the noise is, and `cell_experiment("[[72,12,6]], SI1000, 0.001")` in
the same file gives the experiment of a row. "Circuits of this repository" are files of the folder `stimprograms` with uniform depolarizing
noise (`SIDNoiseModel`). They have three rounds or more for every unit of the distance, and one observable.

Of the 209 comparisons without brackets 94 % are within 1.96 standard errors, and their mean is +0.17. The largest is +2.9. The two or three
comparisons of a row are not independent: if its first value is high, all of them are.

* The +2.9 belong to the color code with a rate of its own for every place. This is chance: 130 answers of the front door with other seeds
  are 1.004 ± 0.020 times the rate of Stim on average, and 94 % of their intervals contain this average. The same noise gives +2.8 for
  [[98,18,4]]. There 611 answers with other seeds are 0.999 ± 0.002 times the rate that 27 million shots found, and 94 % of the intervals
  contain it.
* An earlier run of the front door for [[98,18,4]] with code capacity noise was 3.4 standard errors below Stim. With 100 other seeds it gave
  1.004 ± 0.005 times the rate that two million shots of each sampler found (3.33e-2 and 3.34e-2, ± 0.4 %), and 97 of the 100 intervals
  contained that rate.
* `min_weight` is below Stim in 8 of the 11 surface codes that Stim can reach. So we ran the front door with 24 other seeds for d = 9 and
  p = 0.003: 0.992 ± 0.013 times the rate of Stim, and 23 of the 24 intervals contain that rate.

### Surface and toric codes

| circuit, noise, p | LER | 95 % interval | method | time | memory | other methods |
|---|---|---|---|---|---|---|
| surface 9, uniform, 0.003 | 0.000645 | 0.00059 to 0.00071 | min weight | 6 s | 144 MB | ladder -0.5, splitting -1.8, Stim -2.1 |
| the same at 0.1 p | 7.03e-09 | 6.6e-09 to 7.5e-09 | min weight |  |  | ladder +1.2, splitting +0.2 |
| surface 9, uniform, 0.001 | 2.43e-06 | 2.2e-06 to 2.7e-06 | min weight | 16 s | 148 MB | ladder +0.1, Stim -1.1 |
| the same at 0.1 p | 2.12e-11 | 1.9e-11 to 2.3e-11 | min weight |  |  | ladder -0.6 |
| surface 9, SD6, 0.003 | 0.00391 | 0.0036 to 0.0043 | min weight | 7 s | 143 MB | ladder +0.0, Stim -0.2 |
| the same at 0.1 p | 5.24e-08 | 5e-08 to 5.5e-08 | min weight |  |  | ladder -0.2 |
| surface 9, SD6, 0.001 | 1.78e-05 | 1.6e-05 to 2e-05 | min weight | 28 s | 148 MB | ladder +2.1, Stim -0.6 |
| the same at 0.1 p | 1.84e-10 | 1.7e-10 to 2e-10 | min weight |  |  | ladder +0.3 |
| surface 9, SI1000, 0.003 | 0.00438 | 0.004 to 0.0048 | min weight | 7 s | 141 MB | ladder -0.8, Stim -1.0 |
| the same at 0.1 p | 4.48e-08 | 4.3e-08 to 4.7e-08 | min weight |  |  | ladder +0.3 |
| surface 9, SI1000, 0.001 | 1.48e-05 | 1.3e-05 to 1.6e-05 | min weight | 7 s | 146 MB | ladder -1.3, Stim -1.5 |
| the same at 0.1 p | 1.65e-10 | 1.5e-10 to 1.8e-10 | min weight |  |  | ladder +0.5 |
| surface 13, uniform, 0.003 | 0.00011 | 0.0001 to 0.00012 | min weight | 54 s | 251 MB | ladder +0.4, splitting (-0.2), Stim +1.1 |
| the same at 0.1 p | 6.48e-12 | 6.2e-12 to 6.8e-12 | min weight |  |  | ladder +0.5, splitting (-0.2) |
| surface 13, uniform, 0.001 | 3.12e-08 | 2.8e-08 to 3.5e-08 | min weight | 30 s | 244 MB | ladder -1.0, splitting (-0.5) |
| the same at 0.1 p | 2.26e-15 | 2.1e-15 to 2.5e-15 | min weight |  |  | ladder -0.9, splitting (-0.3) |
| surface 13, SD6, 0.003 | 0.00106 | 0.00097 to 0.0012 | min weight | 50 s | 244 MB | ladder -0.5, splitting -0.1, Stim -0.8 |
| the same at 0.1 p | 9.66e-11 | 9.2e-11 to 1e-10 | min weight |  |  | ladder +1.2, splitting (-0.6) |
| surface 13, SD6, 0.001 | 3.88e-07 | 3.6e-07 to 4.3e-07 | min weight | 33 s | 239 MB | ladder -0.5, splitting (-0.3) |
| the same at 0.1 p | 3.79e-14 | 3.6e-14 to 4e-14 | min weight |  |  | ladder +0.3, splitting (+0.2) |
| surface 13, SI1000, 0.003 | 0.00137 | 0.0013 to 0.0015 | min weight | 60 s | 235 MB | ladder -0.1, splitting -0.1, Stim -0.9 |
| the same at 0.1 p | 7.24e-11 | 7e-11 to 7.5e-11 | min weight |  |  | ladder +0.2, splitting (-1.2) |
| surface 13, SI1000, 0.001 | 3.68e-07 | 3.4e-07 to 4.1e-07 | min weight | 42 s | 248 MB | ladder -0.0, stratified (+0.3) |
| the same at 0.1 p | 2.47e-14 | 2.3e-14 to 2.7e-14 | min weight |  |  | ladder -0.3, stratified (+0.0) |
| surface 17, uniform, 0.003 | 1.67e-05 | 1.5e-05 to 1.8e-05 | min weight | 57 s | 349 MB | ladder -0.2 |
| the same at 0.1 p | 5.09e-15 | 4.9e-15 to 5.3e-15 | min weight |  |  | ladder (+1.2) |
| surface 17, uniform, 0.001 | 3.25e-10 | 3e-10 to 3.6e-10 | min weight | 14 s | 341 MB | ladder -0.0 |
| the same at 0.1 p | 1.9e-19 | 1.7e-19 to 2.1e-19 | min weight |  |  | ladder +0.2 |
| surface 17, SD6, 0.003 | 0.000305 | 0.00028 to 0.00034 | min weight | 58 s | 325 MB | ladder -1.1, stratified +0.5, Stim +0.4 |
| the same at 0.1 p | 1.54e-13 | 1.5e-13 to 1.6e-13 | min weight |  |  | ladder (-0.7), stratified (+1.6) |
| surface 17, SD6, 0.001 | 8.11e-09 | 7.4e-09 to 9.1e-09 | min weight | 57 s | 336 MB | ladder (-0.4) |
| the same at 0.1 p | 5.73e-18 | 5.3e-18 to 6.2e-18 | min weight |  |  | ladder (-0.0) |
| surface 17, SI1000, 0.003 | 0.000444 | 0.0004 to 0.00052 | min weight | 57 s | 326 MB | stratified +0.8, Stim +0.1 |
| the same at 0.1 p | 9.99e-14 | 9.7e-14 to 1e-13 | min weight |  |  | stratified (+1.7) |
| surface 17, SI1000, 0.001 | 7.29e-09 | 6.7e-09 to 8.1e-09 | min weight | 18 s | 326 MB | ladder -0.5 |
| the same at 0.1 p | 3.24e-18 | 3e-18 to 3.5e-18 | min weight |  |  | ladder (+0.3) |
| surface 21, uniform, 0.001 | 3e-12 | 2.8e-12 to 3.3e-12 | min weight | 144 s x 4 | 1332 MB | ladder -0.5 |
| the same at 0.1 p | 1.31e-23 | 1.2e-23 to 1.4e-23 | min weight |  |  | ladder (-0.0) |
| surface 21, SI1000, 0.001 | 1.33e-10 | 1.2e-10 to 1.5e-10 | min weight | 120 s x 4 | 1342 MB | ladder +0.7 |
| the same at 0.1 p | 4.36e-22 | 4e-22 to 4.8e-22 | min weight |  |  | ladder (+0.2) |
| surface 25, uniform, 0.001 | 2.72e-14 | 2.5e-14 to 3e-14 | min weight | 62 s x 4 | 2271 MB | ladder (+0.1) |
| the same at 0.1 p | 8.03e-28 | 7.3e-28 to 8.9e-28 | min weight |  |  | ladder (+0.2) |
| surface 25, SI1000, 0.001 | 2.33e-12 | 2.1e-12 to 2.6e-12 | min weight | 249 s x 4 | 2137 MB | ladder (+0.7) |
| the same at 0.1 p | 4.63e-26 | 4.3e-26 to 5.1e-26 | min weight |  |  | ladder (+0.4) |
| surface 31, uniform, 0.001 | 2.24e-17 | 2.1e-17 to 2.5e-17 | min weight | 124 s x 4 | 2520 MB | ladder (-0.0) |
| the same at 0.1 p | 3.6e-34 | 3.5e-34 to 3.7e-34 | min weight |  |  | ladder (-0.0) |
| toric 8, uniform, 0.003 | 0.000218 | 0.0002 to 0.00025 | min weight | 51 s | 1031 MB | ladder +1.2, splitting +0.5, Stim +0.5 |
| the same at 0.1 p | 2e-09 | 1.9e-09 to 2.1e-09 | min weight |  |  | ladder -0.4, splitting +0.3 |
| toric 8, uniform, 0.001 | 6.45e-07 | 4.8e-07 to 1.1e-06 | min weight | 58 s | 1010 MB | ladder +0.9, splitting +1.1 |
| the same at 0.1 p | 1.79e-11 | 1.8e-11 to 1.8e-11 | min weight |  |  | ladder -1.3, splitting +1.1 |
| toric 8, SD6, 0.001 | 1.19e-06 | 1.1e-06 to 1.3e-06 | min weight | 38 s | 1034 MB | ladder -0.6, splitting -0.3 |
| the same at 0.1 p | 3.71e-11 | 3.6e-11 to 3.9e-11 | min weight |  |  | ladder -0.2, splitting (+0.3) |

### Codes with BP+OSD

| circuit, noise, p | LER | 95 % interval | method | time | memory | other methods |
|---|---|---|---|---|---|---|
| color 5, uniform, 0.003 | 0.0101 | 0.0091 to 0.011 | monte carlo | 1 s | 110 MB | ladder +0.0, splitting -0.1, Stim +0.8 |
| color 5, uniform, 0.001 | 0.000651 | 0.00059 to 0.00072 | monte carlo | 3 s | 111 MB | ladder -0.1, splitting +0.3, Stim +0.2 |
| color 7, uniform, 0.003 | 0.00517 | 0.0047 to 0.0057 | monte carlo | 12 s | 115 MB | ladder +0.1, splitting +0.9, Stim +0.1 |
| color 7, uniform, 0.001 | 0.000117 | 0.0001 to 0.00013 | monte carlo | 60 s | 116 MB | ladder +0.7, splitting +0.8, Stim +0.8 |
| color 9, uniform, 0.003 | 0.00287 | 0.0026 to 0.0032 | monte carlo | 60 s | 121 MB | ladder +0.3, splitting +0.3, Stim +0.8 |
| color 9, uniform, 0.001 | 1.73e-05 | 1.1e-05 to 3.3e-05 | ladder | 60 s | 125 MB | splitting (-0.9), stratified (+0.3), Stim (+0.4) |
| color 11, uniform, 0.003 | 0.00137 | 0.0011 to 0.0017 | monte carlo | 60 s | 135 MB | splitting (-0.6), stratified +2.0, Stim +1.0 |
| color 11, uniform, 0.001 | 3.43e-06 | 2.5e-06 to 5.4e-06 | ladder | 200 s x 4 | 240 MB | splitting (-0.6), stratified (+1.2), Stim (-0.4) |
| color 7, SI1000, 0.001 | 0.000276 | 0.00025 to 0.00031 | monte carlo | 60 s | 118 MB | ladder -0.4, splitting +0.2, Stim +1.8 |
| [[72,12,6]], uniform, 0.001 | 0.000122 | 0.00011 to 0.00013 | monte carlo | 25 s | 145 MB | ladder +0.3, splitting +0.5, Stim +0.8 |
| [[72,12,6]], SD6, 0.001 | 0.000206 | 0.00019 to 0.00023 | monte carlo | 17 s | 137 MB | ladder +0.4, splitting +0.5, Stim +0.7 |
| [[72,12,6]], SI1000, 0.001 | 0.000442 | 0.0004 to 0.00049 | monte carlo | 12 s | 123 MB | ladder -0.6, splitting +0.2, Stim -0.5 |
| [[90,8,10]], uniform, 0.001 | 2.1e-06 | 9.7e-08 to 1.1e-05 | ladder | 58 s | 120 MB | splitting (+0.6), stratified (+0.3) |
| [[90,8,10]], SD6, 0.001 | 2.38e-06 | 1.7e-06 to 3.7e-06 | ladder | 58 s | 119 MB | splitting (+0.8), stratified (-0.1) |
| [[90,8,10]], SI1000, 0.001 | 9.17e-06 | 4.3e-06 to 2.5e-05 | ladder | 59 s | 119 MB | splitting (+1.2), stratified (+0.2), Stim (+0.9) |
| [[108,8,10]], uniform, 0.001 | 5.67e-07 | 1.2e-07 to 2.1e-06 | ladder | 59 s | 121 MB | splitting (+0.9), stratified (+0.6) |
| [[108,8,10]], SD6, 0.001 | 6.15e-07 | 3.2e-07 to 1.4e-06 | ladder | 59 s | 121 MB | splitting (-0.0), stratified (-1.2) |
| [[108,8,10]], SI1000, 0.001 | 8.51e-06 | 3.8e-09 to 5.7e-05 | ladder | 59 s | 122 MB | splitting (+0.7), stratified (+0.3), Stim (+0.2) |
| [[144,12,12]], uniform, 0.001 | 1.81e-08 | 1.2e-08 to 3.1e-08 | ladder | 207 s x 4 | 211 MB | splitting (+0.8), stratified (+0.1) |
| [[144,12,12]], SD6, 0.001 | 4.96e-08 | 2.8e-08 to 1.3e-07 | ladder | 832 s x 4 | 231 MB | splitting (+0.4), stratified (-0.3) |
| [[144,12,12]], SI1000, 0.001 | 1.92e-07 | 1.4e-07 to 2.9e-07 | ladder | 199 s x 4 | 208 MB | splitting (+1.4), stratified (+0.1) |
| [[144,12,12]], uniform, 0.002 | 2.21e-06 | 1.7e-06 to 3.4e-06 | ladder | 199 s x 4 | 389 MB | splitting (-0.6), stratified (+0.1), Stim (-0.2) |
| [[144,12,12]], SD6, 0.002 | 8.63e-06 | 7.3e-06 to 1.1e-05 | ladder | 200 s x 4 | 206 MB | splitting +0.4, stratified +1.4, Stim +0.5 |
| [[144,12,12]], SI1000, 0.002 | 4.92e-05 | 4e-05 to 6.1e-05 | stratified | 196 s x 4 | 492 MB | ladder +0.5, splitting +1.5, Stim +0.9 |
| [[288,12,18]], uniform, 0.005 | 0.000851 | 0.00065 to 0.0011 | monte carlo | 206 s x 4 | 693 MB |  |
| [[288,12,18]], uniform, 0.004 | 1.7e-05 | 8.2e-06 to 3.1e-05 | monte carlo | 1220 s x 4 | 832 MB |  |
| [[288,12,18]], uniform, 0.003 | 0 | 0 to 2.4e-05 | monte carlo | 206 s x 4 | 679 MB |  |
| [[98,18,4]], uniform, 0.003 | 0.0608 | 0.055 to 0.067 | monte carlo | 0 s | 113 MB | ladder -0.7, splitting -0.8, Stim -0.6 |
| [[98,18,4]], uniform, 0.001 | 0.00623 | 0.0057 to 0.0069 | monte carlo | 0 s | 114 MB | ladder +1.8, splitting +1.2, Stim +1.4 |
| [[450,32,8]], uniform, 0.003 | 0.00159 | 0.0012 to 0.0021 | monte carlo | 60 s | 146 MB |  |
| [[450,32,8]], uniform, 0.001 | 7.51e-06 | 4.8e-06 to 1.1e-05 | monte carlo | 209 s x 4 | 716 MB |  |
| [[72,12,6]] XZ, SD6, 0.001 | 2.08e-05 | 5.7e-06 to 5.3e-05 | monte carlo | 60 s | 141 MB | stratified (-0.1) |
| [[72,12,6]] XZ, SI1000, 0.001 | 0.000232 | 0.00016 to 0.00033 | monte carlo | 60 s | 139 MB | splitting (-0.1), stratified -0.6, Stim +1.2 |
| [[144,12,12]] XZ, SD6, 0.001 | 0 | 0 to 2.1e-05 | monte carlo | 209 s x 4 | 807 MB |  |
| [[144,12,12]] XZ, SI1000, 0.001 | 0 | 0 to 3.3e-05 | monte carlo | 208 s x 4 | 822 MB |  |
| [[98,18,4]] XZ, uniform, 0.001 | 0.00243 | 0.0022 to 0.0027 | monte carlo | 37 s | 137 MB | ladder +0.2, splitting -0.0, Stim +2.2 |

### Other kinds of noise

| circuit, noise, p | LER | 95 % interval | method | time | memory | other methods |
|---|---|---|---|---|---|---|
| surface 7, phenomenological, 0.01 | 0.000582 | 0.00053 to 0.00064 | monte carlo | 3 s | 112 MB | Stim +1.0 |
| toric 6, phenomenological, 0.01 | 0.000542 | 0.00049 to 0.0006 | monte carlo | 4 s | 109 MB | Stim -0.6 |
| color 5, phenomenological, 0.01 | 0.00388 | 0.0035 to 0.0043 | monte carlo | 1 s | 110 MB | ladder -1.0, splitting -0.6, Stim -0.9 |
| [[72,12,6]], phenomenological, 0.01 | 0.00246 | 0.0022 to 0.0027 | monte carlo | 1 s | 117 MB | ladder -1.2, splitting +0.0, Stim -0.3 |
| [[98,18,4]], phenomenological, 0.01 | 0.0536 | 0.049 to 0.059 | monte carlo | 0 s | 113 MB | ladder +0.4, splitting +0.6, Stim +0.5 |
| surface 7, code capacity, 0.02 | 0.000119 | 0.00011 to 0.00013 | monte carlo | 2 s | 110 MB | Stim -1.4 |
| toric 6, code capacity, 0.02 | 0.000457 | 0.00041 to 0.0005 | monte carlo | 1 s | 103 MB | Stim +1.5 |
| color 5, code capacity, 0.02 | 0.000625 | 0.00062 to 0.00062 | exact | 0 s | 113 MB | ladder +1.1, splitting +0.7, Stim +0.4 |
| [[72,12,6]], code capacity, 0.02 | 0.00243 | 0.0022 to 0.0027 | monte carlo | 0 s | 118 MB | ladder +0.1, splitting +0.2, Stim -0.2 |
| [[98,18,4]], code capacity, 0.02 | 0.0299 | 0.027 to 0.033 | monte carlo | 0 s | 116 MB | ladder -2.1, splitting -2.1, Stim -2.2 |
| surface 7, biased, 0.002 | 0.000816 | 0.00074 to 0.0009 | monte carlo | 2 s | 111 MB | Stim +0.0 |
| toric 6, biased, 0.002 | 0.000571 | 0.00052 to 0.00063 | monte carlo | 4 s | 109 MB | Stim +1.4 |
| color 5, biased, 0.002 | 0.00429 | 0.0039 to 0.0047 | monte carlo | 1 s | 111 MB | ladder +1.2, splitting +1.2, Stim +1.3 |
| [[72,12,6]], biased, 0.002 | 0.0038 | 0.0035 to 0.0042 | monte carlo | 2 s | 115 MB | ladder +1.0, splitting +0.9, Stim +1.0 |
| [[98,18,4]], biased, 0.002 | 0.0397 | 0.036 to 0.044 | monte carlo | 0 s | 113 MB | ladder -1.5, splitting -1.7, Stim -1.5 |
| surface 7, own rates, 0.001 | 6.3e-05 | 5.7e-05 to 7e-05 | min weight | 5 s | 118 MB | Stim -0.4 |
| toric 6, own rates, 0.001 | 4.28e-05 | 3.9e-05 to 4.8e-05 | min weight | 13 s | 873 MB | Stim +1.9 |
| color 5, own rates, 0.001 | 0.00129 | 0.0012 to 0.0014 | monte carlo | 2 s | 111 MB | ladder +2.9, splitting +2.5, Stim +2.6 |
| [[72,12,6]], own rates, 0.001 | 0.000277 | 0.00025 to 0.00031 | monte carlo | 17 s | 131 MB | ladder -0.5, splitting -0.4, Stim -0.9 |
| [[98,18,4]], own rates, 0.001 | 0.0109 | 0.0099 to 0.012 | monte carlo | 0 s | 115 MB | ladder +2.7, splitting +2.3, Stim +2.8 |
| surface 7, crosstalk, 0.001 | 2.56e-05 | 2.3e-05 to 3.2e-05 | ladder | 8 s | 107 MB | ladder +0.6, splitting +1.1, Stim +0.6 |
| toric 6, crosstalk, 0.001 | 4.92e-05 | 4.5e-05 to 5.4e-05 | monte carlo | 22 s | 145 MB | Stim +0.8 |
| color 5, crosstalk, 0.001 | 0.00144 | 0.0013 to 0.0016 | monte carlo | 2 s | 111 MB | ladder +0.1, splitting +0.4, Stim +0.2 |
| [[72,12,6]], crosstalk, 0.001 | 0.00016 | 0.00015 to 0.00018 | monte carlo | 38 s | 139 MB | ladder +0.0, splitting +0.1, Stim -0.3 |
| [[98,18,4]], crosstalk, 0.001 | 0.00625 | 0.0057 to 0.0069 | monte carlo | 1 s | 117 MB | ladder -0.5, splitting -0.4, Stim +0.0 |
| surface 7, erasure, 0.02 | 0.000491 | 0.00045 to 0.00054 | monte carlo | 38 s | 124 MB | Stim +0.0 |
| toric 6, erasure, 0.02 | 0.000299 | 0.00027 to 0.00033 | monte carlo | 42 s | 128 MB | Stim -0.1 |
| color 5, erasure, 0.02 | 0.00475 | 0.0043 to 0.0052 | monte carlo | 3 s | 111 MB | ladder -0.6, splitting -0.6, Stim -1.4 |
| [[72,12,6]], erasure, 0.02 | 0.00136 | 0.0012 to 0.0015 | monte carlo | 13 s | 123 MB | ladder +0.4, splitting +0.2, Stim +0.4 |
| [[98,18,4]], erasure, 0.02 | 0.0258 | 0.023 to 0.028 | monte carlo | 1 s | 115 MB | ladder +1.9, splitting +1.8, Stim +1.4 |
| surface 7, leakage, 0.001 | 0.000178 | 0.00016 to 0.0002 | monte carlo | 7 s | 159 MB | monte carlo -0.2 |
| toric 6, leakage, 0.001 | 0.000252 | 0.00023 to 0.00028 | monte carlo | 9 s | 146 MB | monte carlo -0.2 |
| color 5, leakage, 0.001 | 0.00158 | 0.0014 to 0.0017 | monte carlo | 2 s | 112 MB | ladder -0.2, splitting +0.0, monte carlo +0.1 |
| [[72,12,6]], leakage, 0.001 | 0.00755 | 0.0068 to 0.0083 | monte carlo | 2 s | 128 MB | ladder +0.6, splitting +0.3, monte carlo +0.2 |
| [[98,18,4]], leakage, 0.001 | 0.0209 | 0.019 to 0.023 | monte carlo | 1 s | 127 MB | ladder +1.2, splitting -0.5, monte carlo +1.0 |
| pairs 7, EM3, 0.01 | 0.000281 | 0.00025 to 0.00031 | monte carlo | 1 s | 101 MB | Stim +0.4 |
| pairs 7, EM3, 0.001 | 1.37e-06 | 1.3e-06 to 1.6e-06 | stratified | 3 s | 101 MB | Stim -1.8 |

### Other decoders

| circuit, noise, p | LER | 95 % interval | method | time | memory | other methods |
|---|---|---|---|---|---|---|
| surface 7, SD6, 0.002, correlated matching | 0.000673 | 0.00061 to 0.00074 | monte carlo | 17 s | 113 MB | Stim -0.3 |
| surface 7, SD6, 0.002, BP+OSD | 0.000499 | 0.00045 to 0.0006 | ladder | 59 s | 118 MB | splitting +1.0, stratified +1.5, Stim -0.1 |
| surface 7, SD6, 0.002, greedy | 0.0466 | 0.042 to 0.051 | monte carlo | 9 s | 180 MB | ladder -1.3, splitting -1.3 |
| color 7, uniform, 0.002, BP+LSD | 0.0136 | 0.012 to 0.016 | monte carlo | 60 s | 109 MB | ladder +0.6 |
| color 7, uniform, 0.002, greedy | 0.046 | 0.042 to 0.051 | monte carlo | 2 s | 145 MB | ladder -1.0, splitting -1.0 |
| [[72,12,6]], SD6, 0.002, stimbposd | 0.00396 | 0.0027 to 0.0056 | monte carlo | 60 s | 113 MB | Stim +0.2 |
| [[72,12,6]], SD6, 0.002, BP+OSD of ldpc | 0.0125 | 0.011 to 0.014 | monte carlo | 60 s | 111 MB | ladder +0.4, splitting +0.4 |
| [[72,12,6]], SD6, 0.002, BP+LSD | 0.0113 | 0.01 to 0.012 | monte carlo | 60 s | 111 MB | ladder -0.8, splitting +0.2 |
| [[72,12,6]], SD6, 0.002, belief find | 0.0473 | 0.043 to 0.052 | monte carlo | 17 s | 109 MB | ladder +1.5, Stim +0.3 |
| [[72,12,6]], SD6, 0.002, greedy | 0.0651 | 0.059 to 0.072 | monte carlo | 2 s | 133 MB | ladder -0.9, splitting -0.8 |
| [[144,12,12]], SD6, 0.002, BP+LSD | 0.00191 | 0.00087 to 0.0036 | monte carlo | 60 s | 121 MB |  |
