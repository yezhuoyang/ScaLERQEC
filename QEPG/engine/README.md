# The sampling engine (`scalerqec._engine`)

This folder turns a noisy circuit in Stim's language into detector and observable flips, and it has a
[decoder](#the-bposd-decoder) for quantum LDPC codes, and [matching](#matching-that-a-proved-program-checks) with a proof of
each answer. It has no dependencies besides pybind11. Python users reach it through `scalerqec.sampling` (`FaultModel`,
`CompiledDetectorSampler`), `scalerqec.rare`, `scalerqec.leakage`, `scalerqec.bp_osd` and `scalerqec.certified`.

## The idea

A detector sees only the *parity* of the faults that flip it. A Poisson variable with mean λ is odd with
probability (1 − e^(−2λ))/2. So

> "flip the set S of outputs with probability p"  is exactly the same as
> "XOR S into the shot N times, where N is Poisson with mean λ = −½ ln(1 − 2p)".

This is an identity, not an approximation for small p. It helps in three ways.

**Speed.** Independent Poisson processes merge.

* Faults that flip the same outputs become one column of a *fault table*; their rates add.
* All columns of a block over a whole chunk of shots (1024 for most circuits) are one Poisson number of events. Every event
  hits a uniformly random shot and a column drawn from a fixed table.
* One 64-bit random word is enough for an event: the top bits and the low 40 bits choose the column (alias
  method), the bits from 40 on choose the shot. Then the column is XORed into the shot, usually one or two words.
* Long shots (many rounds, or a large distance) do not fit into the cache. A detector is flipped only by faults
  near it, so the sampler fills such shots from front to back through a window of a few words per shot: draw all
  columns that begin in the first words of the window, hand these words out, move on. If the circuit repeats
  itself, all rounds share one small set of tables; if not, a chunk has 4096 shots, so that the time to load a
  table pays off.

The cost is a few nanoseconds per fault that happens, also in a memory experiment with thousands of rounds.
Gates, silent locations and faults that did not happen cost nothing. A simulator that walks through the circuit
pays for all of them.

**Any noise model.** A shot has n events, where n is Poisson with mean Λ, the sum of all rates. Given n, the
events are independent draws with probabilities proportional to their rates. Therefore

    LER = Σ_n Pois(n; Λ) f(n),      f(n) = P(failure | n events)

for *every* noise model, not only for uniform noise. This is the basis of `scalerqec.rare`.

**Importance sampling.** Drawing events with other rates λ′ gives a shot the weight
e^(Λ′ − Λ) ∏ λ/λ′, a product over its events.

## From a circuit to a fault table

`compile.cpp` walks once backwards through the circuit. At every point it knows, for each qubit, which outputs
an X or a Z error at this point would flip. A noise channel then becomes columns with rates:

* A channel on k basis symptoms has the characters χ(a) = Σ_b P(b) (−1)^(a·b). If they are positive and
  λ(b) = 2^(−k) Σ_a ln χ(a) (−1)^(a·b) ≥ 0 for all b ≠ 0, the channel is a set of independent columns with these
  rates. `DEPOLARIZE1(p)` gives −¼ ln(1 − 4p/3) for each Pauli, `DEPOLARIZE2(p)` −(1/16) ln(1 − 16p/15).
* Other channels (heralded noise, `ELSE_CORRELATED_ERROR`, strongly biased channels) become a *group* of
  exclusive columns: only the first event of a group counts.
* Probability ½ (also detectors that are random without noise) becomes a *coin*. Probability above ½ becomes a
  constant flip and the rest.

`faults.hpp` states the law of a shot in ten lines. All flips are relative to the noiseless circuit, as in Stim.

## The BP+OSD decoder

`bposd.*` decodes errors that flip any number of detectors, as in quantum LDPC codes and color codes: belief propagation
(BP), then ordered statistics decoding (OSD) ([1904.02703](https://arxiv.org/abs/1904.02703),
[2005.07016](https://arxiv.org/abs/2005.07016)). Python users reach it through `scalerqec.bp_osd.BpOsd`, or with
`decoder="bposd"`. Its input is a list of errors ("columns") with their probabilities p and the detectors ("checks") that
they flip. With the weight ln((1 − p)/p) for each error, the most likely set of errors that explains a syndrome is the
lightest one.

**One start** has three steps:

1. *Belief propagation* with the min-sum rule. The checks take turns. Each one tells each of its columns whether the others
   explain the check, and how sure they are: the smallest belief among them, times a factor. After every round the columns
   that look flipped are compared with the syndrome. If they explain it, they are the solution.
2. *Ordered statistics decoding*, if this has not happened after five rounds (or twenty, see below). The columns are
   sorted by their beliefs, summed over the rounds, and taken one after the other until the syndrome is a combination of
   them. The elimination ends there, or some columns later (see below). With a usual number of faults this takes about as
   many columns as detectors have fired, with very many faults up to five times as many.
3. *Search.* Every other column that is a combination of these can be flipped together with its combination. The best
   such change is made as long as one makes the solution lighter; if none does, the best pair among the 20 best changes.

**The variants of publications.** `Osd` in `bposd.hpp` replaces the search: `kCombinations` makes one change at most, the best
one, and takes pairs among the first columns in the order of the beliefs (OSD-CS). `kExhaustive` tries all sets of these
columns (OSD-E, and OSD-0 with order 0). With `kNone`, a syndrome that BP does not explain has no answer.

**Several starts.** If BP finds a solution in the first start, it counts. The other syndromes go through more starts, with
other factors (0.6, 1, 0.8, 0.6, 1, 0.8) and with the checks in other orders, until three of them have found the lightest
solution, or one that is as light and flips the same observables. The weight alone would not do: if all errors are equally
likely, two starts often find different solutions with the same number of errors. For [[144,12,12]] with 12 rounds and
p = 5e-3, one to six starts leave 401, 265, 190, 172, 153 and 144 failures of 10,000 shots. Twelve starts leave 124, in 1.2
times the time.

**How far the elimination goes.** The search can only use columns that are combinations of the pivots. More pivots make more
columns candidates, and the elimination and the search take longer. A single start takes all pivots, as other
implementations do. With several starts, small codes gain little from it. Models with more than 800 detectors gain much, and get
a tenth as many further pivots as they have detectors. Failures on the same shots, and CPU time per shot:

| Circuit | p | Shots | No further pivots | A tenth of the detectors | More |
|---|---|---|---|---|---|
| [[288,12,18]], 18 rounds, SD6 | 5.5e-3 | 3,000 | 108, 13 ms | 68, 19 ms | 59, 31 ms (600) |
| [[144,12,12]], 12 rounds, uniform | 5e-3 | 10,000 | 144, 0.9 ms | 105, 1.3 ms | 93, 4.6 ms (400) |
| [[72,12,6]], 6 rounds, uniform | 5e-3 | 20,000 | 1,242, 0.09 ms | | 1,171, 0.15 ms (32) |
| [[225,9]] hypergraph product, 4 rounds, uniform | 4e-3 | 5,000 | 389, 0.44 ms | | 380, 0.61 ms (64) |
| color code, distance 7, 7 rounds, uniform | 5e-3 | 2,000 | 64, 0.25 ms | | 62, 1.1 ms (64) |
| [[90,8,10]], 10 rounds, SD6, a single start | 2e-3 | 30,000 | 47, 0.03 ms | | 27, 0.06 ms (all) |

The text and the table on the starts above and the next table were measured without further pivots.

**Five rounds or twenty.** Large bicycle codes gain much by more rounds of BP. Others gain little, or even fail more often if
all starts have more rounds. So models with more than 1000 detectors have five rounds in the first three starts and twenty
in the last three. So do those with fewer than four errors per detector (without errors in gates), where rounds cost next to
nothing. All others have five in every start. Failures on the same shots, and CPU time per shot ("perfect measurements" here and
below: `DEPOLARIZE1(p)` once on every data qubit, and only the Z checks):

| Circuit | p | Shots | 5 rounds | 10 rounds | 5, 5, 5, 20, 20, 20 |
|---|---|---|---|---|---|
| [[288,12,18]], 18 rounds, SD6 | 5e-3 | 5,000 | 80, 7.2 ms | 56, 7.3 ms | 43, 9.4 ms |
| the same | 4e-3 | 20,000 | 18, 3.7 ms | | 5, 5.7 ms |
| [[756,16,34]], perfect measurements | 0.1 | 20,000 | 582, 0.24 ms | 342, 0.17 ms | 289, 0.23 ms |
| [[288,12,18]], 4 rounds, phenomenological noise | 0.04 | 10,000 | 77, 0.22 ms | | 45, 0.21 ms |
| [[144,12,12]], 4 rounds, phenomenological noise | 0.04 | 24,000 | 764, 0.09 ms | | 672, 0.09 ms |
| [[450,32,8]], 8 rounds, uniform | 3e-3 | 40,000 | 57, 1.1 ms | 62, 1.4 ms | 54, 1.3 ms |
| [[144,12,12]], 12 rounds, SD6 | 5e-3 | 20,000 | 806, 1.1 ms | 739, 1.2 ms | 707, 1.2 ms |
| color code, distance 7, 7 rounds, uniform | 5e-3 | 20,000 | 623, 0.24 ms | 649, 0.32 ms | 612, 0.32 ms |

**Sixteen shots at a time.** Checks that take turns need fewer rounds than checks that all speak at once, but one shot
alone cannot use the vector registers then. So every register holds one number of 16 different shots. A shot that is done
leaves its lane to the next one.

**Integers only.** Beliefs are 16-bit integers in units of 1/64 that stop at the ends of their range, weights are sums of
multiples of 2^−20, and columns with equal numbers are taken in their order. So the prediction depends on nothing but the
syndrome: not on the number of threads, not on the other shots, and not on the processor. Without AVX2, plain code gives
the same numbers. It is 8 to 19 times slower on our computer, and 1.7 times if GCC compiles it; on ARM it was not measured.

**Failures on the same shots, and CPU time per shot** on one thread. The referees are the decoders of the package ldpc 2.4.1
with 30 rounds of BP: with the product-sum rule and a serial schedule, their most precise setting in our tests; with the
default of stimbposd; and with min-sum.

| Circuit, uniform noise | p | Shots | This decoder | Product-sum, serial, `osd_cs` 10 | Product-sum, `osd_cs` 60 | Min-sum, `osd_cs` 10 |
|---|---|---|---|---|---|---|
| [[72,12,6]], 6 rounds | 5e-3 | 2,000 | 127, 0.10 ms | 135, 45 ms | 171, 29 ms | 234, 14 ms |
| the same with SI1000 | 3e-3 | 5,000 | 217, 0.07 ms | 250, 41 ms | 291, 25 ms | 372, 12 ms |
| [[144,12,12]], 12 rounds | 5e-3 | 1,000 | 8, 1.2 ms | 45, 640 ms | 64, 700 ms | 87, 600 ms |
| [[225,9]] hypergraph product, 4 rounds | 4e-3 | 1,000 | 81, 0.5 ms | 146, 400 ms | 201, 310 ms | 206, 200 ms |
| color code, distance 7, 7 rounds | 5e-3 | 2,000 | 64, 0.3 ms | 40 in the first 1,000, 1,100 ms * | 99, 100 ms | 219, 57 ms |
| surface code, distance 7, 7 rounds | 7e-3 | 2,000 | 35, 0.3 ms | 17 in the first 1,000, 740 ms * | 43, 190 ms | 60, 100 ms |

(* This decoder fails 30 and 17 times in the first 1,000 shots.) Between it and the serial product-sum decoder there is no
difference in the first and the last row. In the other rows it is 2 (color code) to 6 standard errors.

Without errors in the gates, all errors of the data qubits are equally likely. Then the product-sum decoders are as good or
slightly better for some of the smaller codes, but not for the largest:

| Circuit | p | Shots | This decoder | Product-sum, serial, `osd_cs` 10 | Product-sum, `osd_cs` 60 |
|---|---|---|---|---|---|
| [[144,12,12]], perfect measurements | 0.14 | 19,817 | 9,464, 0.06 ms | 9,267, 2.2 ms | 9,137, 4.0 ms |
| [[288,12,18]], perfect measurements | 0.1 | 10,000 | 564, 0.06 ms | 626, 2.0 ms | 869, 4.7 ms |
| [[360,12,24]], perfect measurements | 0.1 | 10,000 | 353, 0.08 ms | 442, 2.1 ms | 692, 4.7 ms |
| [[756,16,34]], perfect measurements | 0.1 | 10,000 | 130, 0.24 ms | 226, 4.0 ms | 769 in the first 4,922, 18 ms |
| [[144,12,12]], 4 rounds, phenomenological noise | 0.04 | 24,000 | 672, 0.09 ms | 788, 5.3 ms | 734, 7.9 ms |
| [[288,12,18]], 4 rounds, phenomenological noise | 0.04 | 10,000 | 45, 0.21 ms | 67, 8.5 ms | 59, 21 ms |
| toric code, distance 10, perfect measurements | 0.12 | 6,000 | 601, 0.03 ms | 541, 2.0 ms | 536, 6.0 ms |

PyMatching always finds a lightest solution for the toric code. It fails 641 times there.

On 20,000 shots of the surface code of distance 7 with p = 5e-3, it fails 85 times, PyMatching 222 times, and PyMatching with
correlations 102 times. PyMatching is 14 times as fast there.

**Weights.** `decode(..., weigh=True)` also returns the weight of each correction. `BpOsd.gap` adds the observables as further detectors, decodes once for every logical outcome, and compares the weights: this
is the confidence of the decoder. On surface codes it was compared with the exact gap of matching, shot by shot: at p = 0.003 both agree within 0.1 dB in 100, 99, 93 and 83 % of the shots for the distances 3, 5, 7 and 9.

**What is left.** If the errors that happened are less likely than the solution, no decoder that looks for the most likely
errors can be right. This is so for 89 % of the failures of [[72,12,6]] at p = 5e-3 (1,252 of 20,000 shots), for 75 % of those
of [[144,12,12]] (185 of 16,000), and for 92 % of those of the [[225,9]] code at p = 4e-3 (402 of 5,000). Every single fault
is corrected in the circuits of distance 3 or more that we tried: [[18,4,4]], [[58,16,3]], [[72,12,6]], [[98,18,4]], the toric
code of distance 3, and surface and color codes, with SD6 and SI1000 noise.

**Time.** At p = 1e-3 a shot takes 0.007 ms for [[72,12,6]] with 6 rounds, 0.05 ms for [[144,12,12]] with 12 and 0.3 ms for
[[288,12,18]] with 18 (CPU time, one thread, X or Z detectors only). Shots with many faults take longer. For [[72,12,6]] it is
0.25 ms with 20 faults and 1.2 ms with 100, for [[144,12,12]] 0.1 ms and 5 ms. With the detectors of both bases the [[72,12,6]]
circuit has 16,200 different errors instead of 2,232. Then the usual shots take 0.2 ms, and those with 20 faults 1.6 ms. A
syndrome alone takes 6 to 13 times as long as one of many, so hand over some hundred at a time.

## Circuits that depend on their results

`paths.*` samples programs with `if` and `while` on measurement results, for `scalerqec.feedback`. A program is a graph of
*pieces*, ordinary circuits between two decisions. The backward pass above also tells what an error *before* a circuit
flips, so a piece can be prepared without a shot, and used by all shots that come to it:

* At the start of a piece the qubits are in a stabilizer state. Its generators without their signs depend only on the way
  there, and pieces are made for each such set. The signs differ from shot to shot. A shot is the row of these signs and of
  the classical bits that are still needed.
* A wrong sign is an error before the piece, a random result is a coin, and a fault is a column. So the next row is
  a linear map of this row, plus coins, columns and a constant. The map looks up four bits at a time.
* Faults come in a Poisson process along the way of the shot. A shot knows the distance to its next fault, and a piece in
  which there is none takes no random number for that. A piece takes about 50 ns for a small code.
* A shot that comes to an unknown piece waits there. Then Python says what this piece does, and the shot goes on. So only
  pieces are prepared to which shots come.
* For a decoder, shots can keep their path and all their results. They are handed over in groups with the same path.

Every shot has a random stream of its own, so it depends on the seed and its number, and not on what was known before.

## Matching that a proved program checks

`decoder="certified"` consists of three classes. Only the last one matters for the theorem.

* `matching.*` is a blossom algorithm that works on the graph itself. One detector after another grows a region, until it meets
  the boundary or a region that can be matched. The regions become the *hills* that prove the minimum weight.
* `checked.*` writes the graph, the syndrome and the proposal into a memory, in the layout of `image` in
  [`Certified.lean`](../../src/scalerqec/written/lean/DecoderProof/Certified.lean), and lets the program judge.
* `riscv.*` executes the program: 208 instructions for the processor RV32IM. They are compiled from the text in
  `src/scalerqec/written/matching.decoder`, and it is proved that the compiler in Lean makes the same ones. They are decoded
  once, before the first shot.

The tests compare the memory, the processor and the end of the program with what Lean computes from the definitions
(`tests/test_decoders/test_certified.py`). [docs/decoders.md](../../docs/decoders.md) says what is proved and what is only
tested.

## What is exact, and what is not

| Step | Status |
|---|---|
| Parity identity, merging, groups, coins | exact |
| Rates | double precision |
| Column of an event | integer weights that sum to 2^(k+40); each is off by about one unit, or by the rounding of the rates in double precision, except the one that takes the remainder |
| Number of events | multiples of 2^−52 or finer; cut off where the probability is below 1e-18 of its maximum |
| Random words | xoshiro256++, one stream per chunk of shots, seeded with SplitMix64 |

Every alias table is recounted after it is built: the sampler refuses to run if one outcome has the wrong
integer weight. The window changes the order of the work, not the law: which random word flips which column in
which shot is decided in the same way for short and for long shots.

The inner loops in `scaler_kernel.h` are **generated**: they are printed from terms of a small C-like language in
Lean, and Lean theorems say what they compute. Do not edit the file. What is proved, what is assumed and what is
only tested is listed in [`verified/README.md`](../../verified/README.md).

## Reproducibility

A shot depends on the seed and on its position in the stream, not on the number of threads. `first` lets you
continue a stream; it must be a multiple of `chunk_shots`, a power of 2 from 16 to 4096 that depends on the circuit
(1024 for most). Whole chunks are drawn also if fewer shots are wanted. Two calls of an `EventSampler` with the same seed use the same random words, whatever the
numbers of events: take another seed for each.

A thread costs about 0.1 ms, in which a small code gives 50,000 shots. With `threads=0` the sampler therefore times
the first chunk, and starts only as many threads as pay off. The arrays of an earlier batch can be filled again
(`out` in `FaultModel.sample`): to get new memory for a large batch can take longer than to sample it.

## Limits

`REPEAT` blocks are unrolled, so time and memory of the set-up grow with the number of rounds. A circuit may have
2^28 operations after unrolling, 2^26 different columns and 100 nested loops. `EventSampler` takes 2^23 columns, and
so does `Sampler` for the outcomes of channels that exclude each other. Beyond that it is refused.

## Files

| File | Content |
|---|---|
| `circuit.*` | parser for Stim's language and for the extra instructions of Clifft (T gates, rotations, leakage) |
| `compile.*` | backward pass; circuit → fault table |
| `faults.hpp` | the fault table |
| `alias.hpp` | alias tables with integer weights; Poisson tables |
| `sampler.*` | `Sampler` (plain Monte Carlo), `EventSampler` (prescribed numbers of events, other draw rates) |
| `leakage.*` | circuits in which qubits leave the computational space |
| `nearclifford.*` | Clifford circuits with a few T gates or rotations |
| `paths.*` | circuits in which measurement results decide what comes next |
| `bposd.*` | the BP+OSD decoder |
| `mixer.*` | the probabilities of all patterns of a few bits while faults flip them: the exact sums of `method="exact"` when detectors discard shots |
| `sectors.*` | the same for circuits with T gates: draws the faults of one kind, and adds up all of the other kind, for `method="sectors"` |
| `walks.*` | random chains of faults in a decoding graph, for the method `min_weight` |
| `scaler_kernel.h`, `scaler_gates.h` | generated from Lean; do not edit |
| `streams.hpp`, `parallel.hpp` | random streams, threads |
| `module.cpp`, `py_*.cpp` | Python bindings |

Unsupported input is refused with an error that names the line. Nothing is skipped silently.

## Tests

`tests/test_engine` compares laws with exact values, with Stim, and with density matrices.
`QEPG/tests/engine_tests.cpp` runs the C++ code without Python under sanitizers, with random tables and with
thousands of damaged circuits.

`test_bposd.py` compares every correction of the decoder with a second implementation in NumPy
(`tests/test_engine/bposd_oracle.py`), bit for bit. It also checks that every correction explains its detectors, that neither
threads, lanes, batches nor the processor change one, and, for small codes, how close the decoder is to the best possible one.
