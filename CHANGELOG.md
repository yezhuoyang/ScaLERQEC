# Changelog

## 1.7.2

### Repaired

- **Noise with reports in a round that you repeat, or in a program that takes a block.** `Round.memory(n).circuit(noise)` and `program.trial().circuit(noise)` have perfect checks before and after the noise. If the noise model had `erase(p)` or `{erased : p, …}`, at a gate, at a waiting qubit or in a round, these
  checks were compared with other results than their own. Most often this ended with an error: `rec[-16] is before the beginning of this circuit`, or `observable L0 is random even without noise`. In a small program that only looks at Z̄ it gave another error rate without an error: 1.0e-2 in place of 2.0e-4 for a code with two qubits.
  If you have such a number, count it again. This was so since 1.5.0. Not affected: noise without reports, whole memories of `memory_program`, circuits of Stim with `noise.on` and `noise.apply`, `logical_error_rate`, and the reproductions and theorems of this repository.
- **A report of an error on two qubits, in a trial with a reference qubit** (both X̄ and Z̄, or a program that takes a block): the extra qubit that the report needs had the number of the first reference qubit, so the logical results were random. This was so since 1.5.0, too.
- The pages of two papers named their decoder too briefly. 2108.10457 decodes with its own minimum-weight matching program, which is not public, and not with PyMatching; PyMatching is tested in its place. 2404.07482 decodes with its own matching decoder, which runs PyMatching on each lattice. The theorems and their numbers are the same.
- `scalerqec lean --stay` announces itself only when it can be asked. A program that asked in the same moment as it started used a Lean of its own.

## 1.7.1

### Repaired

- The first example on the page of PyPI had a web link in the middle of one line, `S[i](q)`, so a copy of it did not run. This was so since 1.5.0. The README on GitHub was not affected, and the package itself is the same as 1.7.0.

## 1.7.0

Every code, circuit, noise model, decoder and theorem is a colorful picture now, with the assertion that is proved on it, and it answers when you move the mouse over it. One theorem has both ends of the
error rate of the surface code for every odd distance, for SD6, SI1000 and noise models of your own, and it says which distance is enough for the rate that you need.

### New

- **Every program is a picture**: `diagram(x)`, or `x.diagram()`, draws theorems with the assertion that is proved and its two ends as curves, programs in LogicalQ, experiments with their noise, noise models with leakage, erasure and correlated errors, decoders in DecoderIR,
  circuits with `if` and `while`, circuits of Stim, detector error models and every code: surface, color, toric, bicycle, lifted-product, Floquet, or only a list of checks. A theorem alone in the last line of a cell shows it, too. Move the mouse over a part and
  see what belongs to it. Click on an error and see what it flips, what the decoder says, and whether the event of the theorem happens. `.save("x.svg")` keeps the drawing for a paper. [Every program is a picture](docs/diagrams.md)
- **Logical operations as a picture**: `diagram(p)` for a `Program` draws each block as one wire, with lattice surgery, transversal gates, checks, factories and cultivation, and how X̄ and Z̄ go through the program. A click on a surgery opens the joined code and
  marks the checks whose product is the outcome. `diagram(schemes.flag())` shows how a scheme measures a check. `Program.steps` has the operations as they were called. [Logical operations](docs/diagrams.md#logical-operations)
- **Watch a decoder**: `diagram(decoders.union_find())` runs its program on a small surface code. Click on errors, and see step after step which line runs, how the clusters grow, which edges it chooses, and what is proved for the loop that runs. All our decoders can be watched, also BP+OSD and the
  matching decoder with its proofs, and your own function with `@decoder`. `diagram(circuit, decoder=…)` does the same for your circuit. [Watch a decoder](docs/diagrams.md#watch-a-decoder)
- **A gallery on the site** with the codes and circuits of all papers that are measured again, and a link to it on the page of each paper: `python reproductions/diagrams.py 2308.08648`. [Gallery](https://yezhuoyang.github.io/ScaLERQEC/diagrams/)
- **Both ends for BP+OSD**, with one turn of belief propagation: `one_turn_sweep()` has a proof on its whole program that its answer needs no more errors than those that happened, if these come first in its order. For up to three
  errors they do, in every graph with two simple properties, such as ⟦72, 12, 6⟧: 744p³(1 − p)⁶⁹ ≤ ℙ[E] ≤ 744p³(1 − p)⁶⁹ + 1028790p⁴ for bit flips and checks without errors.
  [Both ends for BP+OSD](docs/claims_reference.md#both-ends-for-bposd)
- **`memory_curve(d)` is there for d = 3, 5, 7, 9 and 11**, each as one theorem for every number of rounds and every p up to 1/1000, about the program in LogicalQ with its code, its noise and every decoder that answers with a lightest set of
  edges. For d = 11, 11 rounds and p = 10⁻⁶ the rate is between 2.35e-25 and 4.99e-25. [One theorem for every number of rounds](docs/claims.md#one-theorem-for-every-number-of-rounds)
- **Which distance is enough?** `distance_for(1e-12, p=1e-4)` from `scalerqec.certify` answers at once: d = 11 is enough, and 9 is not, whatever the decoder. Both are proved, and the answer has the decoder with it.
  [Which distance is enough](docs/certify.md#which-distance-is-enough)
- **One theorem for every distance**: `every_surface_memory()` has both ends for each odd d and each number of rounds, for p up to 1/580. So the threshold of every decoder that answers with a lightest set is at least 0.17 % for the noise SD6.
  [One theorem for every distance](docs/certify.md#one-theorem-for-every-distance)
- **The same for other noise**: `every_surface_memory(SI1000NoiseModel)`, or a model of your own whose rates are numbers times p. The proof in Lean is made once for all of them, and for a new model Lean checks a few inequalities in 5 seconds.
  For SI1000 the threshold is at least 0.08 %, and with `distance_for(1e-12, p=1e-4, noise=SI1000NoiseModel)` d = 17 is enough. [Other noise](docs/certify.md#other-noise)
- **The ends of `surface_memory(d)` are closer for p near 1/1000 and for long memories**, for d = 11 from p = 1/2000 on. A new lower end lets other errors happen, as long as they are not close to those that make the decoder fail, and Lean checks how
  likely it is that they change the answer. For d = 9 and p = 1/1000 the ends were a factor of 111 apart, and now it is 51. For d = 11 and p = 1/2000 it was 96, and now it is 12. With 110 rounds and p = 1/10000 it was 39, and now it is 2.8.
  [One theorem for every p](docs/certify.md#one-theorem-for-every-p)
- **258 numbers from fourteen papers have a proof now**, 60 more than in 1.6.0. New are nine rates of [2407.13826](reproductions/p2407_13826.py), such as memories with one or two ancillas for each check, four of
  [2408.00758](reproductions/p2408_00758.py), such as stability experiments with 7, 9 and 11 rounds, the 7 × 7 patch of [2307.10147](reproductions/p2307_10147.py), 20 numbers of states that are injected into the surface code at distances 5 and 7 from [2604.21472](reproductions/p2604_21472.py),
  two shares of kept shots of [2302.12292](reproductions/p2302_12292.py), 18 averages of rounds at distances 7 and 9 from [2208.05601](reproductions/p2208_05601.py), four rates of the surface code with SI1000 from [2108.10457](reproductions/p2108_10457.py), and two pseudothresholds of [2305.00784](reproductions/p2305_00784.py), whose programs decide
  with `if` what they measure next. [All numbers with their ends](docs/reproductions.md)
- **One theorem for every p also for noise such as SI1000**, with 5·p before a measurement and p/10 for an idle qubit: `memory_rate(Memory(3, 3), SI1000, up_to="1/200")`, also with `keep="rounds"`. It works for every model whose
  rates are numbers times p. For p = 1/1000 the rate is between 3.327e-3 and 3.411e-3. [The error rate of a memory](docs/claims.md#the-error-rate-of-a-memory)

## 1.6.0

One theorem now gives both ends of a logical error rate for every p, and for every number of rounds, also where no sampling can reach. You get such theorems for your own memories, preparations and noise models with
one call, and 198 published numbers from twelve papers have one.

### New

- **One theorem for every p**: `surface_memory(7)` from `scalerqec.certify` gives both ends of the logical error rate as formulas, for every p up to 1/1000 and 1 to 100000 rounds, with the noise SD6. It is there for the distances
  3, 5, 7, 9 and 11: for d = 11 and p = 10⁻⁶ the rate is between 2.35e-25 and 4.99e-25. Both ends are about the program `matching` with fixed weights, `memory.decoder`. With `weights="balanced"` they are closer: 7.85e-25 and 9.65e-25.
  `memory.least(p, rounds)` is a lower end for every decoder that reads the Z checks. Lean needs 6 to 128 seconds for each theorem.
  [One theorem for every p](docs/certify.md#one-theorem-for-every-p)
- **The error rate of your own memory, with both ends**: `memory_rate(Memory(3, 3), SD6, p="1/1000")` takes a round of checks and a noise model that you wrote, and gives `0.001517578 ≤ ℙ[ c ≠ L ] ≤ 0.001517718` with a file for Lean that has
  the code, the program, the noise, the decoder and the rate. With `up_to="1/200"` it is one theorem for every p, and with `keep="rounds"` only the quiet shots count. [The error rate of a memory](docs/claims.md#the-error-rate-of-a-memory)
- **One theorem for every number of rounds**: `memory_curve(d)` for d = 3, 5 and 7 has both ends as formulas of p and of the number of rounds, about the program in LogicalQ with its code, its noise and every decoder that answers with a lightest
  set of edges. [One theorem for every number of rounds](docs/claims.md#one-theorem-for-every-number-of-rounds)
  With `weights="near"` it is about all weights in some ranges, and `curve.covers(model)` calculates whether those of PyMatching are in them. [With the weights of PyMatching](docs/claims.md#with-the-weights-of-pymatching)
- **A lower end for every decoder**, also for BP+OSD, which has no proved upper end yet: `least_rate(cycle.memory(6, "X", detectors="X"), SD6, at=["1/1000"])` finds sets of errors that no decoder can tell apart, and Lean checks them in all rounds of the
  circuit. [A lower end for every decoder](docs/claims.md#a-lower-end-for-every-decoder)
- **Noise models that many papers share**, with proved promises: `from scalerqec.logicalq.noises import SD6, SI1000`, and eight more. [Models that many papers share](docs/noise.md#models-that-many-papers-share)
- **A forecast before the proof**: `forecast(Memory(5, 3), SD6, p="1/1000")` measures for each number of errors how often c ≠ L, and says in seconds how many errors a proof has to count, how close both ends will be, and for which p fewer are
  enough. [Before the proof](docs/claims.md#before-the-proof-a-forecast)
- **The error rate of your own preparation circuit, after post-selection**: `kept_rate(Prepare, SD6, up_to="1/100", at=["1/1000"])` finds both ends of the error rate of the shots that are kept, and of how often
  a shot is kept, as one theorem for every p. [The error rate of a circuit that prepares a state](docs/claims.md#the-error-rate-of-a-circuit-that-prepares-a-state)
- **The general forms of theorems behind the papers** are in the package, to use them again: `scalerqec.claims.schemes`, for memories, whole curves, programs with many detectors, shots that are kept, color codes and codes with ties.
- **What is proved, to use it again**: `proved.find("union find")`, `scalerqec proved "[[72,12,6]]"` and the tool `find_proved` for AI agents search in all decoders, codes, circuits, error rates, theorems about papers and rules that Lean has
  checked. Each line has the Python that gives it. Words that nothing is proved about are named. [Agents](docs/agents.md)
- **Lean stays**: in a notebook only the first proof waits until the rules are loaded. In one run a small code took 24 seconds at first and 3 seconds after it, and most of an answer is now the proof itself. `scalerqec lean --stay` does the
  same for several programs, such as AI agents, and `scalerqec lean --check FILE.lean` reads a file of your own. [With and without Lean](docs/language.md#with-and-without-lean)
- **All results in one picture**: `Summary` puts published numbers, each method of sampling, Monte Carlo and the proved ends together, and says which numbers do not fit. A green check mark in a circle stands at an end that Lean has checked,
  and nowhere else.
- **The page of each paper begins with its curves**: the published numbers, what every method of ScaLERQEC finds for them, Monte Carlo and the proved ends, in one picture. `python reproductions/methods.py 2204.13834` measures numbers of a paper
  with all methods.
- **The error rate itself, not only two ends**: where at most 18 detectors are connected with the logical value, such as distance 3 with three rounds, `certify.error_rate(circuit, "blossom", check=True)` proves
  `1.18333e-3 ≤ ℙ[E] ≤ 1.18334e-3`, and such ends for `matching`, too. The kernel adds up all syndromes, and the promise of the decoder says what it answers for each. [The rate itself](docs/certify_reference.md#the-rate-itself-for-few-detectors)
  On a torus and for even distances, where a lightest correction is often not unique, it proves both ends for all observables together, with at most 19 bits for detectors and observables.
  In LogicalQ the same is `group_ends`: five published rates of the rotated toric code with d = 6, for every decoder that answers with a set of the fewest flips: [reproductions/p2511_15177.py](reproductions/p2511_15177.py).
- **The rate in the unit of a paper**: `error_rate(circuit, rounds=3, copies=9, check=True)` proves both ends of `1 − ((1 + (1 − 2·ℙ[E])^(1/3))/2)^9`, and says what this formula assumes.
  [In the unit of a paper](docs/certify_reference.md#in-the-unit-of-a-paper)
- **One theorem for a curve of a paper**: the ends are formulas in p, and each published value of p is one more line of the same file. Ten rates of the surface code in [2502.07150](reproductions/p2502_07150.py) come from one theorem for all
  p ≤ 1/130 and every decoder close to a lightest set, for weights of any such p. The 17 numbers of a Clifford state in [2409.17595](reproductions/p2409_17595.py) come from four: how often a shot is kept, and the rate of the kept ones.
- **Read a proof**: `proof.view()` shows at most 12 lines of it, and the others open with a click or with `open(6)`. The theorem, its conditions and its status are always there. Theorems, programs, decoders and proved
  error rates have views. [Tutorial 17](tutorials/basics/17_read_a_proof.ipynb)
- **Explain a proof inside the proof**: a function with `@view(Rep3Memory)` closes lines with `fold`, gives names to expressions, and puts your words or those of an agent below a line with `say`. They are grey, in “ ”, and the
  page says that they are not from the proof. `changes` shows what is left of a proof after a part of it has changed. [Tutorial 17](tutorials/basics/17_read_a_proof.ipynb)
- **[The rules](docs/rules.md)** that can stand behind a line, on one page.
- **Born's rule for larger circuits**: `error_rate(circuit, check=True)` lets the kernel take 128 detectors at a time if there are many. A lattice surgery with 489 qubits, 3076 detectors and 87971 operations takes
  150 seconds and 2 GB. Before, it needed more than 6 GB. [LoadWindows.lean](src/scalerqec/certify/lean/LerProof/LoadWindows.lean)
- **Error rates of programs that decide by their results**: `logical_error_rate(program, noise=...)` takes programs with `if m { ... }`, such as teleportation with its corrections, or a round that is repeated if a check fails. A returned bit that says which way it was is counted: `𝔼[more]`.
- **Loops that end by their results** in LogicalQ: `while again:` with `@program(most=3)`, in a text `while again = 1 max 3 then go on { … }`. The program can count its turns, `rounds = rounds + 1`, and `1 <= rounds <= 3`
  is a line of the specification with a proof of its own. [A loop that ends by its results](docs/language.md#a-loop-that-ends-by-its-results)
- **`@dynamic(most=20, then="go on")`**: a shot that reaches the limit of a loop leaves it and goes on, in a text `WHILE bad MAX 20 THEN GO ON {`. The default is still that it is a failure. [Dynamic circuits](docs/dynamic.md)
- **Injection of a state**: `memory_program(SurfaceRound, begin=Corner)`, where `Corner` takes a qubit in any state, `X(a) ↦ X̄(q), Z(a) ↦ Z̄(q)`. The step `q[0] ← a` makes a qubit a part of a block.
- **Many logical qubits** in a theorem: `ℙ[ ∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i] ]`, and `∀ i ∈ {0..11}, …`, in Python `any(... for i in range(12))` and `all(...)`. `(x : 𝔹^12)` has a bit for each of them. [Many logical qubits](docs/claims_reference.md#theorems)
- **Noise on some of the qubits** in a theorem: `Flip(p) on {q[0], q[1]}`, in Python `with Flip(p).on(q[0], q[1]):`. The set stands in the theorem, always. [Noise on some of the qubits](docs/claims_reference.md#theorems)
- **Small ends that can be read**: `ℙ[ … ] ≤ 4.1·10⁻⁸` in a theorem, and `0.000000041` is printed like this. A block that begins in the program has a line of its own: `r : Rep3, one logical qubit`.
- **Four more kinds of assertions, in Lean**: the rate of the shots that are kept, `0.00136 ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ 0.00137`; the same if only `d[0]` has to be 0 and a decoder gets `d`; a rate for every decoder whose set of edges is at most 1/100 heavier than a lightest
  one; and a mean, `𝔼[ rounds ] = 1 + u + u²`, for a loop that ends when a check is 1, or after three turns. Each one is derived line by line. Theorems in Python do not have them yet.
  [KeptShots.lean](verified/prob/LogicalQ/KeptShots.lean), [KeptDecoded.lean](verified/prob/LogicalQ/KeptDecoded.lean), [NearLines.lean](verified/prob/LogicalQ/NearLines.lean), [AverageExample.lean](verified/prob/LogicalQ/AverageExample.lean)
- **The mean number of rounds of a program with `if`**, for the program itself: `{ any state of the code } rounds ← Shor(q) ∥ CatGates(0.001, data) { 2.171755431 ≤ 𝔼[ rounds ] ≤ 2.171755433 }`. H-if at every decision
  leaves circuits without decisions, and the kernel adds up their probabilities. For three rules of measuring the checks of the Steane code with cat states, and every p that is a decimal up to 0.75.
  [CatStates.lean](verified/prob/CatStates.lean), [p2208_05601.py](reproductions/p2208_05601.py)
- **The error rate of such a program for all p ≤ 0.01, in one theorem**: `L(p) ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ L(p) + C·p⁹`, and L(p) stands in it with all its numbers. There is one for each of the three rules. The 42
  published rates and the three pseudothresholds are lines in them. All rounds have the same noise, so the kernel counts the errors of one round and then goes from round to round. A file takes about a minute and
  4 GB. [CurveRounds.lean](verified/prob/LogicalQ/CurveRounds.lean), [CurveRoundsExample.lean](verified/prob/LogicalQ/CurveRoundsExample.lean)
- **Noise models with sets of qubits** in a theorem: `let left ≔ {q[i] | i ∈ {0..35}}`, in Python `left = {q[i] for i in range(36)}` above `with IdleOnce(p, left, right):`. The assertion that Lean prints says it
  below the noise, and without it there is no proof. [SetsExample.lean](verified/prob/LogicalQ/SetsExample.lean) proves such an assertion, and that it does not hold with the two sets exchanged.
  [Sets of qubits](docs/claims_reference.md#theorems)
- **A matching decoder for color codes**, the concatenated matching of [arXiv:2404.07482](https://arxiv.org/abs/2404.07482), as a program in DecoderIR with its derivation. Three rates of the paper under bit flips are
  theorems for it and for every other way to break ties: `0.1671419 ≤ ℙ[E] ≤ 0.167142` for d = 3 and p = 0.08, and both ends for d = 5 at p = 0.02 and 0.05, with the code, the programs, the noise and the decoder in
  one file each: [reproductions/p2404_07482.py](reproductions/p2404_07482.py)
- **Six rounds of the bicycle code [[72,12,6]] with flipped results**: `4464·p³ − 110160·p⁴ − 1300000·p⁵ ≤ ℙ[E] ≤ 4464·p³ + 225828·p⁴ + 3·10⁸·p⁵ + 7·10¹⁹·p⁹` for 0 ≤ p ≤ 1/4, where E is that at least one of the
  12 logical qubits has another sign than the decoder says. It is a derivation of 14 lines about the program, its noise and `fewest()`. The lower end holds for every decoder that reads the changes of the Z checks.
  [verified/prob/BicycleSix.lean](verified/prob/BicycleSix.lean)
- **The same with X, Y and Z errors**, p/3 each, and flipped results with p: `3968/3·p³ − 21760·p⁴ − 170000·p⁵ ≤ ℙ[E] ≤ 3968/3·p³ + 44608·p⁴ + 35000000·p⁵ + 10¹⁹·p⁹`, in one theorem for the input Z̄[j] = 1
  and one for X̄[j] = 1. The lower ends hold for every decoder that reads the changes of the 36 checks of one kind; one that reads all 72 can do better. [Several rounds](docs/claims_reference.md#theorems)
- **Noise at every operation of six rounds of [[72,12,6]]**: `ℙ[E] ≥ 113334·p³ − 11000000·p⁴ − …` with gates, preparations, measurements and resting qubits that have errors, for every decoder that reads the 252 bits
  of the X checks. The program stands in the derivation with its time steps. [Noise at every operation](docs/claims_reference.md#noise-at-every-operation)
- **Shorter proofs of small rates.** The promise of the decoder now gives both ends: `∀ T: { s = ∂T } Majority { E ⇔ |T| > 1 }`, so `ℙ[E] = ℙ[ |T| > 1 ]`. This holds for every p, and not only up to 1/2.
- **X, Y and Z errors with a decoder of one kind of checks**: X and Y flip the same Z checks, so a derivation is about one error with probability `u = 2·p/3` on each qubit, and says so in its last line. A bicycle code
  with 30 qubits and four logical qubits has both ends within 0.1 % at p = 0.001. [X, Y and Z](docs/claims_reference.md#x-y-and-z)
- **Can another decoder do better?** `Rep3Memory.proof.every_decoder` proves the lower end alone, `for every decoder that reads d`. [Every decoder](docs/claims_reference.md#theorems)
- A lower end says for which decoders it holds: `for every decoder that reads d`.
- **Both ends for small codes with `fewest()`**, and with `blossom()` if all errors weigh the same, the same as by hand: two rounds of three qubits have `ℙ[E] = 2u(1 − u)` with `u = 3p² − 2p³`. With flipped
  results `blossom()` has `12·p²·(1 − p)⁸ ≤ ℙ[E] ≤ 14·p²·(1 − p)⁸ + 120·p³`. [Several rounds](docs/claims_reference.md#theorems)
- **The exact rate with flipped results**: two rounds of three qubits have `ℙ[E] = 3u² − 2u³` with `u = 2p(1 − p)`, for `fewest()`, in six lines. It promises which one of several smallest sets it returns: `first`.
  `let u ≔ 2·p·(1 − p)` gives a number a name, in Python `u = 2 * p * (1 - p)`. [Several rounds](docs/claims_reference.md#theorems)
- **The exact rate of codes with few checks**: all 2³¹ sets of flips on the 31 qubits of a color code with d = 7 are counted by the kernel of Lean, in a derivation of seven lines. The promise of `fewest()`, a smallest set, is
  enough, because two smallest sets with the same syndrome flip the same. The three polynomials of [arXiv:1108.5738](https://arxiv.org/abs/1108.5738) for d = 3, 5 and 7 are theorems now, with the code, the program, the noise and the
  decoder: [reproductions/p1108_5738.py](reproductions/p1108_5738.py). If smallest sets differ, as on the torus with d = 3, there are two ends.
- **Sets of errors that no decoder can correct**: 24 sets of two flips on the torus with d = 4, and 120 sets of three with d = 6, as in [arXiv:2511.15177](https://arxiv.org/abs/2511.15177), are the first terms of a lower end for
  every decoder and of an upper end for `fewest()`: [reproductions/p2511_15177.py](reproductions/p2511_15177.py).
- **Given that there are exactly k errors**: `729/7140 ≤ ℙ[ E | |T| = 3 ] ≤ 873/7140` says how often three flips on the 36 qubits of a rotated toric code with d = 6 are too many. T is the set of places where the noise puts an error. The theorem is about every
  decoder that takes a smallest set of errors, and the value is the same for every p. The numbers come from counting, in the kernel of Lean. For larger codes there is the first k that is too many: 744 of the 59640 sets of three flips for ⟦72, 12, 6⟧, and 120 for the toric code with d = 6.
  After the first k there are two ends that can be counted by hand: 7920 to 20700 of the 1028790 sets of four flips for the toric code with d = 6. `theorem.proof.given` has them as numbers. [Given k errors](docs/claims_reference.md#given-k-errors)
- Every true bound for ℙ[E] has a derivation, also for a decoder that sometimes answers ⊥ (`Derives.complete`).
- **Several rounds in a theorem**: `for t ∈ {0..5} { (q, a[t] ← Wait(q)) ∥ Flip(p) }`, each program with its noise or with `nothing`. [Several rounds](docs/claims_reference.md#theorems)
- `blossom()`: minimum-weight matching as one program, with Edmonds' algorithm. A derivation in Hoare logic on the whole program proves that no lighter set of errors has the same
  syndrome, for every matching graph. If at most 64 detectors fired and the errors weigh less than 2²³, there is an answer, and below half of the distance it is `L(T)`.
  [Matching as one program](docs/decoders_reference.md#matching-as-one-program)
- The loops of a decoder can take up to 2⁶⁴ turns together, instead of 2³². A graph that could need more is refused, and the message names the loop with the largest limit.
- `elimination()`, `one_turn()`, `fewest()`, `lightest()` and `likeliest()`: ordered statistics decoding of order 0, BP+OSD with one turn, a search for the fewest errors with one proof for every number of them, and tables for the lightest set of errors and for the most likely answer. Each one is a
  whole program with invariants, derived in Hoare logic for every graph. No decoder at all does better than `likeliest()` by more than `g.edges/2³⁰` for each syndrome.
  [Decoders with a proof on the whole program](docs/decoders_reference.md#six-decoders-with-a-proof-on-the-whole-program)
- Lean checks the proofs of decoders for graphs with more than 300 errors, too: 40 seconds and 1.4 GB for 648 errors, such as six rounds of [[72,12,6]].
- Promises can say `{ s = ∂T } ↦ { c ≠ ⊥ }`, that there is an answer, `fewest`, `first`, `lowest` and `likeliest(k)`, and conditions can have `weight(T) < n`, `|g.near[d]| ≤ n` and powers. [What a promise means](docs/decoders_reference.md#what-a-promise-means)
- **A proved error rate is about the results of your circuit.** Each theorem of `error_rate` now begins with the state vector and has the matrix of each gate and the sign of each measurement. It ends with a probability by Born's
  rule. For the surface code with d = 3 and `SD6(1/1000)`, where `m[i]` is the last result of data qubit `i`, and `c` the answer of `matching`:

  ```text
  ℙ[c ≠ ⊥ ∧ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 13050/10000000
  ```

  In 1.5.0 it was assumed that errors move through the gates as Pauli frames. Now this is proved. Still assumed is that the noise model describes your device: `rate.assumed` and `rate.tested` say what is not proved.
  [Proved error rates](docs/certify.md)
- **Both ends about one event**: `error_rate(circuit, "blossom on one basis")` has an upper end for `c = ⊥ ∨ …`, the event of the lower end, because `blossom()` is proved to have an answer. For the surface code with d = 3:

  ```text
  1.029e-3 ≤ ℙ[c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 1.305e-3
  ```

  Each line of `rate.derivation()` names the lines that it uses, and what the kernel of Lean computes stands in lines of its own, `by the kernel`.
- **`blossom(most=256)`**, and any even number up to 1024: so many detectors may fire, where it was 64. One proof is for all these programs, and the one for 64 is as before. If more of them fire, c = ⊥, and this is inside the
  event of a proved rate. `blossom(scale=1024)` has finer weights. [Matching as one program](docs/decoders_reference.md#matching-as-one-program)
- `blossom().python` works, too.
- For a circuit with S or an inverted target, for example, the logical value `x` is compared with a run without noise, and one row says which instruction is the reason.
- **Published numbers between proved ends**: `python reproductions/bounds.py` counts how many of the 1,825 published numbers are reproduced by a proof: 198 numbers from twelve papers, and 8 statements about codes. A number
  counts if Lean has checked both ends of it, and also the code, the program, the noise and the decoder. `--prove` lets Lean check the ends for the circuit of a script alone, and these do not count. The [pages of the papers](https://yezhuoyang.github.io/ScaLERQEC/papers/) show each number between its ends.
  [Published results](docs/reproductions.md)

### Changed

- "Reproduced" is now said only of a published number with a proof. What agrees with a measurement is "measured, agrees", and stands below the proofs as a cross-check, on the page of
  [published results](docs/reproductions.md) and on that of each paper.
- The text of a noise model says `flip_result(p)`, as in Python, where 1.5.0 said `wrong(p)`. Texts with `wrong(p)` are still read.
- The share of the shots that are not discarded is `ℙ[kept]` in a claim, where 1.5.0 said `ℙ[accept]`. Texts with `P[accept]` are still read.
- `logical_error_rate` and `error_rate` know the same names of decoders. `"matching"` and `"blossom"`, each also with `" on one basis"`, have proved error rates and can be measured, too. `error_rate` refuses a name that it does not know.
- The circuits of arXiv:2403.18901 and arXiv:2406.18655 have one idle error for each data qubit and round, and none for the right block in the last round, as the program of the authors of the first article has it. The article itself
  says that all idle qubits have noise. All 65 values are counted again, and they agree with the published ones as before: [the script](reproductions/s2403_18901.py) has the numbers before and after.

### Fixed

- Until 1.5.0 an assertion about an error rate could have a range of p that its noise model does not allow, such as `0 ≤ p ≤ 1` with `noise Flip (p : ℝ) ⊨ p ≤ 1/2`. No theorem
  in the repository had one. Now such an assertion does not hold in Lean, and in Python its status says why it is not proved.
  [RangeExample.lean](verified/prob/LogicalQ/RangeExample.lean)
- For some large circuits, `error_rate` found an upper end whose certificate Lean refused: there was too little room for the edges at the boundary.
- For graphs with more than 5000 edges Lean ran out of memory when it compared the edges of the circuit with those of the program. Now it needs half a minute for 15503 edges.
- `error_rate(circuit, check=True)` could fail for a large patch, because Lean refused the certificate of the lower end: a sum could need one bit more than the certificate had room for. No bound was affected.
  Now the certificate has as much room as Lean asks for.
- `theorem.table` failed for a theorem with flipped results. Now a flipped result has a name: `flip(ZZ(q[0], q[1]))`.
- Lean refused some derivations with a decimal in the range or in a bound, such as `p ≤ 0.01`, because their last step did not know decimals.
- On Linux, Lean ended a few proofs of the package because of our limit of 3.5 GB. Now it is 6 GB. This is only a limit: these proofs use 2.5 GB on Windows.

## 1.5.0

Codes, logical operations, noise models and decoders are short texts that say what they promise. Lean proves it, and each text says what is only checked by running.

### New

- **Codes, programs, noise models, decoders and theorems are Python functions** with `@code`, `@program`, `@noise`, `@decoder` and `@theorem`, after `from scalerqec.logicalq import *`. A function is read, not called:
  `print` shows the text that Lean checks, `.python` the function, and an error names the line in your file. All of them can also be texts, as before.
  [Write it in Python](docs/language.md#write-it-in-python)
- [One example, from paper to proof](docs/one_example.md): three qubits and a majority vote on every layer, the five-qubit code, and the five steps for your own case. It is also the new
  [chapter 0](tutorials/basics/00_one_example.ipynb) of the course.
- **LogicalQ**, a language for codes and logical operations. A program says what it does to Pauli operators, ScaLERQEC finds the proof, and Lean checks it. Without a proof it runs only with `unproved=True`,
  and the result says so. [docs/language.md](docs/language.md)
- Codes with ⟦n, k, d⟧ and their logical operators as a specification: rotated surface, XZZX, toric, planar and Iceberg codes, proved for every size, and color codes, proved size by size.
  [Codes](docs/language.md#codes)
- `Outer ∘ Inner`, a code inside a code. Its distance is at least the product of the two distances, proved for every pair. [A code inside a code](docs/language.md#a-code-inside-a-code)
- Rounds of checks as programs, such as `SurfaceRound`, `ToricRound`, `PlanarRound`, `ColorRound` and `bicycle_round`. One proof holds for any number of rounds. `memory_program` writes a whole memory as one program.
  [A round of all checks](docs/language.md#a-round-of-all-checks)
- `logical_error_rate`, `diagnose`, `compare`, `sweep` and `threshold` take programs of LogicalQ. [How often a program fails](docs/language.md#how-often-a-program-fails)
- **Decoders with promises**: `matching()`, `two_passes()`, `search()`, `bp_osd()` and `union_find()` in `scalerqec.decoders`, proved for every graph, down to the machine code that runs (for `bp_osd()` only that it always stops). How often they fail is
  measured, as before. [docs/decoders.md](docs/decoders.md)
- `union_find()` returns what the errors flip, for every set of errors that weighs less than half of the distance, proved for matching graphs. [The exact promise](docs/decoders_reference.md#errors-below-half-of-the-distance)
- **Decoders of your own** with `@decoder`: their loops have invariants, which prove what the decoder promises. [docs/decoders.md](docs/decoders.md)
- What is derived in Hoare logic on the program is proved, and the rest is checked by running it. The specification is a formula, such as
  `∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }`: if at most one error `T` has happened, the program returns what it flips. The examples are [a majority vote for repetition codes of every length](docs/decoders.md),
  with its derivation, and a table for the five-qubit code. In `g : Graph₂` an edge has at most two detectors. [A decoder of your own](docs/decoders.md#a-decoder-of-your-own)
- A decoder from outside can have promises that are checked in every shot.
- **Noise models with promises**, such as `p ≤ 1/5, each ≤ 5·p`: what happens at each gate, reset, measurement or idle qubit, as a text or in Python. [docs/noise.md](docs/noise.md)
- Errors that report themselves: `erase(p)`, detectors with the tag `herald`, `postselect="herald"`, and `decoders.with_heralds`.
  [Errors that report themselves](docs/noise.md#errors-that-report-themselves)
- **`theorem`**: a logical error rate as an assertion about the final state, proved in Lean without a sample. For the three-qubit code, `{ q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }`
  is about a program, its noise and its decoder, and says which logical qubit and which basis. `print` shows the derivation, `.table` all cases, and `logical_error_rate(theorem, p=0.1)` measures the same event.
  It is a text or a Python function with `@theorem`. Small codes with one parameter for now.
  [docs/claims.md](docs/claims.md#a-theorem)
- **Proved error rates for surface codes**: `scalerqec.certify.error_rate(circuit, "matching on one basis")` gives a lower and an upper end, such as `ℙ[c ≠ ⊥ ∧ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ 1.306e-3`. Each is
  the last line of a derivation that Lean has checked, and `.derivation()` prints all its lines. The lower end holds for every decoder that reads one basis, the upper end for `matching`, whose program is proved. No
  number comes from samples. The package has the records of the circuits in the tables: memories of Z̄ and X̄, a measurement of Z̄⊗Z̄ by lattice surgery, and other noise, for d = 3, 5 and 7 (for d = 7 most have only the upper
  end). For new proofs you need Lean and the extra `proofs`. [docs/certify.md](docs/certify.md)
- **`Test`**: claims such as `ℙ[fail] ≤ 1/100` about a program, its noise and its decoder, also about many distances or a published number. A measurement says CONFIRMED, REFUTED or OPEN, which is no proof, and `test.review` is one page
  about how each number is known. [docs/claims.md](docs/claims.md)
- The published results that we measured again have pages with their curves and our points: `python reproductions/papers.py --show`. Under "Details" they say
  what is proved about the programs. Five large ones are NOT PROVED or ASSUMED: three color codes, a toric color code and a bicycle code. [docs/reproductions.md](docs/reproductions.md)
- `goal` and `prove`: you or an AI agent write a proof, and ScaLERQEC always writes the statement. `scalerqec skill proofs` teaches agents the whole way, with the five steps for a new case. [Write a proof yourself](docs/language.md#write-a-proof-yourself)
- `scalerqec lean` shows which proofs this computer can check. With and without Lean, the records in the package count, so nobody waits for a known proof.
  [With and without Lean](docs/language.md#with-and-without-lean)
- `decoder="correlated_by_basis"`: on the same shots of 90 circuits it failed clearly less often than `"correlated"` in 66 of them, by up to 56 %. [Which decoder](docs/automatic.md#which-decoder)
- `scalerqec.windows` decodes a few rounds at a time, `decoding.EachObservable` each observable by itself, and `BpOsd(osd=...)` has the searches of the package ldpc. [docs/scale.md](docs/scale.md)
- `scalerqec.language.clifford`: circuits of Stim with names for results and with decisions, as text. [docs/dynamic.md](docs/dynamic.md)
- `memory(..., marks=True)` and `stability(..., marks=True)` mark the data qubits once in every round, for code capacity and phenomenological noise. [docs/noise.md](docs/noise.md)
- `codes.bicycle_code` also reads `"x³ + x·y"`.

### Changed

- Every result says in one line which event its rate is the probability of, such as `event: L ≠ c: at least one of the 12 observables L0 to L11 is not what the decoder answers, c`: `logical_error_rate`,
  `diagnose`, `compare`, `sweep`, `threshold` and `Test`, as text, in the files (`event`) and on the pages. For a program of LogicalQ it names the lines of the specification.
- The pages of `diagnose`, `compare`, `sweep` and `threshold` show the answer and the pictures first. Explanations are behind a question mark, and all other numbers are in "Details". The files keep their format,
  with the new keys `warnings` and `doubts`. [docs/diagnosis_reference.md](docs/diagnosis_reference.md)
- What comes from samples is called "measured" everywhere, and only a proof gives a bound. If no failure was seen, a result says what its rate is probably below, and `compare` says that the measurements do not tell
  two designs apart. Three names changed, and the older ones still work: `AccuracyControlledProfile` (`CertifiedProfile`), `accuracy_reached` (`accuracy_certified`) in the metadata of a polynomial,
  and `never fail below` (`proven`) in the details of `rare.min_weight`.
- A shot for which a decoder has no answer is counted as a logical error in every method, and every result and page says how many there were.
- `SD6NoiseModel`, `SI1000NoiseModel` and the other noise models are written as texts now, with the same noise at the same places. If p is outside the range of their proof, they run as before, and the results say
  `SPECIFICATION NOT PROVED`.
- `codes.surface_code`, `toric_code`, `planar_code` and `stability_patch` are made from texts of LogicalQ, with the same matrices, gates and circuits as before.
- Rates in a circuit are the doubles next to the exact numbers: `DEPOLARIZE1(0.0003)`, and no longer `0.00030000000000000003`.

### Repaired

- The table of published results was wrong about arXiv:2208.05601. Its errors are bounds for a Bayes factor of 1000 and no 95 % intervals, and the paper does not say which checks are measured first: we had the other
  order. Now 4 of its 14 curves and tables agree. The curves for d = 5, 7 and 9 differ by 4 to 17 %, and one pseudothreshold of 12 by 5 %. We do not know why.
- Our decoder for arXiv:2308.08648 did not know the data errors before each window. It is repaired, and all 8 values are counted again. One is not reproduced: [[625,25,6]] at p = 0.004 has 1.6 times the published
  rate, and it had 1.5 times before. So the paper is "not reproduced" now, and no longer "within 25 %". We do not know why, and it may be our mistake.
- The circuits of arXiv:2403.18901 and arXiv:2406.18655 have the noise of the articles in every round now. 65 values are counted again, and both papers are reproduced as before.
- Texts with `IF` and `WHILE`: `CX 1 a` would change the bit `a`, and has no meaning. After a decision, 1.4.0 to 1.4.2 ran it as `CX a 1`. It is refused now, and so are `CY`, `XCZ` and `YCZ` with a bit as the target.
  Programs that have a meaning always had the right results.
- A `Table` in a program with decisions no longer raises `program changes …` when the program uses it before its first question.
- An error with probability 0 in the error model no longer stops the correlated decoders.
- Pictures of `diagnose` call a qubit "X check" or "Z check" by what it measures, also with CZ gates. A data qubit whose errors are reported is no longer shown as a check. If the qubits have no coordinates, no qubit
  hides another one.
- The diagnosis of a program says "a loop has given up" only of loops, and no longer of `c.fail()`.
- On Python 3.10, `scalerqec serve` and `%ask` say that they need Python 3.11 or newer.
- Plots no longer give two neighbours on an axis the same label, and an axis with a few whole numbers has just these.

## 1.4.2

### Repaired

- What-ifs stated an error that was too small for the new logical error rate. `report.what_if(...)` finds a factor, and multiplies the rate of now by it. Only the error of the factor was given: on the
  command line, in the answers for AI agents and in the tables of the pages it stood beside the new rate, as `rel_err` or "±", though the rate of now has an error, too. With the usual 3 % for it, and a factor
  known to 0.5 to 1 %, the error of the new rate is 3 to 6 times as large as it was printed. The rates and the factors themselves were right. Now the new rate has a 95 % interval with both errors in it, `change.low`
  to `change.high`, and `change.rel_err`. The factor keeps its own error: `change.error`, and `factor_rel_err` in the answers of `scalerqec report --what-if`. Tests count over many runs how often the
  interval contains the exact rate, for circuits, with post-selection, and for programs with decisions. This was wrong since 1.2.0, for programs since 1.4.0. Programs that read `rel_err` from these
  answers now get the error of the rate, as its place beside `ler` says.
- For rare failures, the shots of a diagnosis no longer follow the same random numbers as those of the answer with the same seed. Their errors were correlated (0.4 in our test).
- `diagnose` stopped with "the faults of the circuit do not add up to the fault table" for some channels: `PAULI_CHANNEL_1` with a probability 0, chains of `ELSE_CORRELATED_ERROR`, and noise with a total
  probability above 1/2, if some of their outcomes do the same, or together are independent errors. They share the rate of their column now.
- A comparison from a file could say "0.34 times as much noise" where the first one said "0.33 times": the file has four digits, and the first one had more. Both have four now.

## 1.4.1

### Repaired

- Notebook agent on macOS and Linux: if you stopped it in the moment in which a short wait ran out, the cell could stay busy until the kernel was started again. `queue.SimpleQueue` of Python waits for ever
  then, and is not used here any more.
- `pip install "scalerqec[ldpc]"` takes version 2 of the package ldpc. Version 3 came out on 2026-12-27, and stimbposd cannot be imported with it: `decoding.bposd`, which is only there for comparisons,
  then said that stimbposd is not installed. The BP+OSD of ScaLERQEC itself never needed these packages.
- The line about an agent at work is there at once, also for agents other than Claude and Codex.

## 1.4.0

Circuits decide with `if` and `while` on their own measurement results.

### New

- A function with `@dynamic` runs pieces of a circuit and uses their results in Python's own `if` and `while`: to repeat a preparation until a check passes, to measure more after a flag, or to
  apply a gate that a decoder asks for in the middle of the circuit (`c.decode`). `logical_error_rate` and `diagnose` take it like a circuit: with exact sums for small ones, methods for rare failures, a second method as
  a check, and a page that shows the source, its decisions and the paths of the failures. The same can be written as a text in Stim's language with `IF` and `WHILE`, also for the command line and for AI agents
  (`scalerqec skill dynamic`). [docs/dynamic.md](docs/dynamic.md)
- A decoder for every path: ScaLERQEC finds the detectors of each path itself. `c.syndrome` takes results that are random or repeated, and `c.detector` refuses a sum that is not certain.
- `apply(circuit, waiting=...)` of the noise models: idle noise on the qubits of the other parts, if the circuit is only a part of a larger one.
- Two papers about adaptive error correction are measured again: [2208.05601](https://arxiv.org/abs/2208.05601) and [2305.00784](https://arxiv.org/abs/2305.00784).
- Chapter 15 of the course is about such circuits.

### Not yet

- T gates and leakage in a circuit that decides, and the methods `min_weight` and `sectors` for it.

## 1.3.0

Your own AI agent works in your Jupyter notebook.

### New

- **Ask** in the toolbar of JupyterLab and Notebook 7 opens a bar below the notebook. You type a wish in plain words, and your own Claude Code or Codex writes cells, runs them in your kernel, repairs what is wrong, and answers
  in a few sentences. In every other notebook `%load_ext scalerqec` and `%%ask` do the same inside a cell. You need `pip install "scalerqec[notebook]"` and one of these agents; it uses your own login, and ScaLERQEC sends nothing
  anywhere. The agent has the rights of your kernel: it asks before a cell that uses the network, starts programs or changes files, and with "ask before each cell" before all of them.
  Tested with Claude Code; Codex follows its documentation and is not tested yet. [docs/notebook_agent.md](docs/notebook_agent.md)
- A guide for agents that program in Python: `scalerqec skill notebook`.
- Chapter 14 of the course is a conversation with an agent.

- A comparison says so if ScaLERQEC chose another decoder for one of the designs, because then a part of the difference may come from the decoders.

### Changed

- The results of `sweep`, `threshold` and `what_if` print as their text also where a notebook shows no pages.

### Fixed

- The page of a comparison names a best design only if the difference is more than chance. Before, it printed one in large letters
  even where its first sentence said that the designs cannot be told apart.
- A circuit or an error model that ends within a tag, such as `H[a`, is refused at once by every function. Stim never returned
  from such a text and took all the memory.

## 1.2.0

ScaLER now chooses its method by itself, on a new sampling engine, for any noise that Stim can express. An audit of 1.1.0
found 158 bugs, many of which changed numbers; [the list](devlog/2026-12-23_audit.md) says what became of each.

**Please revalidate** results of 1.1.0 and earlier that used `SurfaceCode`, `SD6NoiseModel` or `SI1000NoiseModel`, and logical
error rates below about 1e-6 from `Scaler`. "Changed results" below says why.

### New

- `logical_error_rate(source, p=None, noise=None, ...)`: one call for every input. It tries plain Monte Carlo first, uses a method
  for rare events where that needs too many shots, and checks the result with a second method. The answer has a 95 % interval, the
  reason for the choice, and the checks. It keeps its time limit, also with a slow decoder of your own, says when its precision holds
  only under a condition, and refuses inputs that cannot work with one sentence. [docs/automatic.md](docs/automatic.md)
- A comparison with Stim and sinter on the same circuits, with the same decoder and the same cores: counting failures is 1.9 to 3.1 times faster on one core, and both find the same rates.
  [docs/speed.md](docs/speed.md#against-stim-and-sinter-together)
- `scalerqec.rare`: independent methods for logical error rates that are too small for simulation: stratified sampling, an unbiased
  ladder that deletes faults one by one, splitting, importance sampling, and shots built around the smallest failing sets of
  faults. `cross_check` runs several of them and compares. Their intervals were calibrated against exact values.
  [docs/rare_events.md](docs/rare_events.md)
- Large codes. A surface code of distance 17 takes up to a minute on one thread under uniform noise, SD6 and SI1000. With four
  processes distance 25 takes one to four minutes, distance 31 two, and the bicycle code [[144,12,12]] three to four. [docs/scale.md](docs/scale.md) says what works at which size.
- qLDPC codes: a BP+OSD decoder in the C++ engine, 16 shots at a time, which is the default where matching cannot work;
  `bicycle_code`, `hypergraph_product`, and `css_memory` for the check matrices of any CSS code. `BpOsd(..., schedule="parallel")` repeats
  numbers that were published for the parallel schedule.
- `Scaler` measures the strata below the "sweet spot" instead of extrapolating them. The S-curve that it draws begins where failures
  begin, its shape was learned from 61 circuits, and it has an interval. [docs/scurve.md](docs/scurve.md) says how far to trust it.
- `scalerqec.codes`: families of codes in one line each, with circuits: surface, planar, toric and color codes, bicycle codes, lifted products
  over any finite group (quasi-cyclic and mitten codes among them), hypergraph products, stability experiments, Floquet and
  subsystem codes from their layers of measurements. `memory(rounds, "XZ")` counts the X and Z failures of all logical qubits in one shot,
  and `decoding.SeparateXZ` decodes the two kinds of checks apart, as many papers do. [docs/codes.md](docs/codes.md)
- `scalerqec.schemes`: the checks of every CSS code can be measured with flags, verified cat states, superdense pairs of ancillas, or whole blocks
  (Steane and Knill error correction): `code.memory(rounds, scheme="flag")`, `code.stability(...)` and `Program(scheme="flag")`. A gadget of your own is a function that writes its
  circuit. The package proves with stabilizer flows that it measures the check and does nothing else, and finds all detectors. [docs/schemes.md](docs/schemes.md)
- Post-selection on more than numbers of detectors: on tags (`postselect="flag"`, and `"detectors"` for all of them), on functions of the detection events, and on the confidence of the decoder (`gap_below(10)`, the
  complementary gap, with matching and with BP+OSD). `answer.kept` is the share of the kept shots with a 95 % interval, at every noise scale.
- `Program`: logical operations on blocks of any CSS code, as a sequence of short commands: transversal gates, lattice surgery, measurements of logical products, injection, growth. Detectors and observables are
  found, and the finished circuit is checked: it must have the same stabilizer flows (up to signs, that is, up to Pauli operators) as the same program on perfect logical qubits. `distill` adds a factory (15-to-1, 20-to-4, or your own protocol, also in several levels: `distill` works inside `distill`),
  and `Program.cost` counts qubits and time steps. [docs/logical.md](docs/logical.md)
- `Program.surgery(..., region=code)` takes a joined code of your own, and refuses it unless it measures the product and nothing else.
- LogicQ runs: `LogicalParser().parse(text).program()` turns a text with logical gates on named blocks into such a program.
- `diagnose` says why a circuit fails: the share of every kind of noise, place and time step, the patterns of faults behind the failures, the smallest logical error, and what better hardware would give. `compare` tests two designs against each other. Both write
  interactive pages, which also work on a phone and with the keyboard; their map shows single qubits and pairs. A qubit, pair, round or step is named only if it clearly
  matters more than others like it. [docs/diagnosis.md](docs/diagnosis.md)
- Magic state cultivation: `cultivate(program, (3, 5))`, or your own protocol from `Program.check` (measures the logical operator of a T state), `Program.grow` (goes on with a larger code) and
  `Program.postselect`. The error rate is that of the circuit with its true T gates, not with S gates in their place. [docs/cultivation.md](docs/cultivation.md)
- `rare.exact` adds up all faults of a circuit in which detectors discard shots, and `rare.sectors` does it for circuits with T gates. Both are chosen by themselves. `S[T]` and `S_DAG[T]` in a Stim circuit are
  T gates, so noise models and Stim's diagrams work for circuits with T gates. What can only treat Clifford circuits refuses them.
- **A command line.** `scalerqec ler`, `diagnose`, `report`, `compare`, `sweep`, `threshold`, `check`, `circuit` and `codes`, also as `python -m scalerqec`. A source is a `.stim` or `.dem` file, or a code or
  a logical program as a short text such as `"surface_code(5)"`. `--json` prints objects with fixed fields, `--html` writes the interactive pages, and the exit codes are made for pipelines:
  `scalerqec ler my.stim --below 1e-6`. `--common-readout` reads all ancillas of a round at the same time, as SI1000 noise needs it.
- **For AI agents**: an MCP server (`scalerqec serve`, extra `mcp`) with the same functions as tools, and a skill (`scalerqec skill --install DIR`) that teaches the workflow, how to read the answers, and which
  mistakes to avoid. [docs/agents.md](docs/agents.md)
- `scalerqec check` finds common mistakes in a circuit: random detectors, missing noise, an unsuitable decoder, a smaller distance than that of the code. It names the faults of the smallest logical error,
  prints the `DETECTOR` lines that are missing, and names the ancillas whose gates have a bad order.
- `scalerqec compare` tests any number of designs, allows for their number in the test, and says so if nothing is proved.
- `scalerqec.expressions` reads codes, logical programs and noise models from texts, without ever running them as Python. `scalerqec.tasks` has all functions of the command line for Python programs: plain
  values in, dictionaries out.
- `tutorials/`: thirteen chapters with pictures that cover the package, and notebooks that reproduce published results. They open in Colab, and have
  exercises with answers. `python tutorials/store.py` runs them all. The old `Tutorial.ipynb` is the first chapter. [tutorials/README.md](tutorials/README.md)
- A documentation site with a guide, the tutorials, the reproductions and the reference of the interface. Every change is checked against it:
  a broken link or example fails the build.
- For contributors: [CONTRIBUTING.md](CONTRIBUTING.md) with the way from a clone to a pull request, a code of conduct, forms for
  issues, and `pre-commit` hooks. Format, lint rules and tests are the same on your computer and in the continuous integration.
- `reproductions/`: one script for each of 48 papers, which measures their published logical error rates again with the public interface, and a rule that decides
  whether the numbers agree. [docs/reproductions.md](docs/reproductions.md) has the table, and says how many other curves do not agree so far.
- `CustomNoiseModel`: any channel of Stim for each kind of operation. `apply(circuit, idle_qubits=...)` of every noise model limits the idle
  noise to some qubits. `threshold` finds, measures and fits a threshold, and says so if there is none. `same_experiment`
  decides whether two noisy circuits are the same for a decoder, whatever the numbers of the detectors and the choice of the logical
  operators, and `protects` whether a circuit of yours protects the code that it is
  meant for.
- `sweep` measures circuits, codes or logical programs over sizes and strengths of noise, and `sweep(target=1e-12)` names the size that reaches
  a rate. Points can be kept in a `file=`, which refuses those of another circuit, noise or decoder.
- Answers, diagnoses, comparisons, curves and thresholds have `save` and `load`, and can be compared with `==`. `scalerqec.__version__` exists.
- Packages for Linux (x86-64 and ARM), macOS (Apple silicon and Intel) and Windows, for Python 3.10 to 3.14. They are installed and tested on
  each of these systems before a release.
- `Scaler` takes the same inputs, noise models and decoders as `logical_error_rate`, and `workers`. `scaler.estimate` has the interval,
  the method and the checks. `calculate_LER_from_StabCode(code, noise_model)` takes a code.
- `LERProfile` has 95 % intervals (`curve(p).low` and `.high`) and works for any noise: `scale=` multiplies all its rates.
- `scalerqec.sampling`: `FaultModel` and `CompiledDetectorSampler` sample every noisy Clifford circuit that Stim accepts. A seed
  gives the same shots with any number of threads. On one core it draws shots 5 to 43 times faster than Stim built with AVX2 (median 16, 35 circuits), and with eight threads 8 to 43 times faster than eight such Stim processes. [Measurements](docs/speed.md)
- `scalerqec.leakage`: circuits with leakage and Clifford + T gates in the dialect of Clifft, for plain sampling and for the
  methods for rare events. [docs/leakage.md](docs/leakage.md)
- Noise models: `SD6NoiseModel`, `SI1000NoiseModel` and the new `EM3NoiseModel` follow the tables of arXiv:2108.10457 and work on
  every Stim circuit. `NoiseModel` has two more rates, `p_resonator_idle` and `p_after_meas`.
- Codes: `basis="X"` protects logical X, `separate_reset` gives resets a time step of their own, `add_stab(..., order=...)` sets the
  order of the gates, `to_qiskit()` exports the circuit. `circuit_distance` and `distance_bounds` measure how many faults a noisy
  circuit survives, also if matching cannot decode it.
- `LinearNoiseModel.sample_until_accuracy` gives a logical error rate, or a polynomial, with a certified error for any noise that
  is linear in p. Histories with few faults are judged one by one, so they cost no statistical error. A model accepts a
  `stim.Circuit`, its text or a path. Estimates have the new fields `unseen_failure_bound` and `reliable`.
- Post-selection, any number of observables, and any decoder (PyMatching, also with correlations, BP+OSD, those of
  sinter, your own) in all methods. A shot fails if one of its observables is predicted wrongly. Heralded erasures are decoded with
  the matching that uses the heralds. A decoder that does not always give the same answer for the same detectors is noticed, and then
  used with plain Monte Carlo only.
- `seed` in every sampling function of the package.
- `verified/`: Lean proofs of the inner loops of the sampler, of the law of its shots, and of a checker for compiled circuits. CI
  checks them. `verified/tools/certify.py` checks a circuit of yours: with the checker, with a second calculation of its fault table,
  and with a comparison of shots, bit for bit, with the functions in the theorems.

### Changed results

- `Scaler` reports the sum over measured strata. In 1.1.0 it filled the strata with few faults from a fitted curve. That gave rates
  that were 3 to 200 times too low at p <= 1e-4 (surface codes of distance 5 and 7), and at large distance they can also be too high.
- The default decoder is PyMatching if it suits the circuit, otherwise BP+OSD; 1.1.0 always took PyMatching. It cannot use all
  errors of color codes and of codes with flag qubits, and fails up to 30 times as often there: 0.065 instead of 0.0022 for the
  color code of distance 5 at p = 0.001. `decoder="pymatching"` still selects it, with a warning that says what it misses.
- `SurfaceCode(d)` has circuit distance d. In 1.1.0 the order of its gates reduced it to d/2, rounded up. `ShorCode` with the
  scheme "Standard" has distance 3 instead of 1. The scheme "Knill" has the distance of "Standard" for every code; it was 1, because
  nothing checked its encoded Bell pairs, and larger codes failed more often.
- `SD6NoiseModel` has idle noise. `SI1000NoiseModel` resets with 2p instead of p, and has idle and resonator noise. On the same
  circuit, logical error rates were 1.7 to 8 times too low. With `SurfaceCode(d)` the two errors partly cancelled: SI1000 at
  p = 0.001 went from 6.9e-3 to 2.5e-3 for d = 3, and from 1.3e-3 to 5.2e-4 for d = 5.
- `SIDNoiseModel` puts no error in front of a reset. No logical error rate changes, but the number N of fault
  places does, and with it the failure rate for a given number of faults.
- The noise model given to `calculate_LER_from_StabCode` is the one that is simulated, once, in every class.
- Memory experiments of `StabCode` have detectors in the first round and from the final data measurement.
- Monte Carlo runs that stop at logical error K, in shot N, give (K - 1) / (N - 1) instead of K / N, which is too large on average.
  `MIN_NUM_LE_EVENT` must be at least 3. `time_budget` and `samplebudget` are honoured by every method; the default is no time limit.
- f(n), the S-curve of `Scaler`, belongs to n fault events that the decoder or an observable can notice, not to w faulty places. A surface
  code notices about half of its faults, so n = 10 is about w = 20 of version 1.1.0. `Scaler` always returns a logical error rate. In 1.1.0
  it returned None if it had not found enough failures in time.
- `SymbolicLERcalc` is exact for every noise model; numbers for `NoiseModel`, SD6, SI1000, `REPEAT` and more than 32 faults were
  wrong. Its limit is now 22 observables plus detectors in use, not a number of faults.
- `HotspotAnalyzer` samples without bias, and a measurement error in an early round is no longer called a hook error.

### Compatibility

- The names and call signatures in the README of 1.1.0 work as before, with the exceptions under "Removed". Give the arguments of `Scaler` after
  `time_budget` by name: `model_type`, which stood in between, is gone.
- NumPy 2 and PyMatching 2.3 or newer are required. `tqdm` and OpenMP are not used any more, and Qiskit is optional
  (`pip install "scalerqec[qiskit]"`). BP+OSD needs no extra package now; `scalerqec[ldpc]` installs others to compare with.
- The first C++ core, `scalerqec.qepg`, is still there as a second implementation that the tests compare with the new engine. It
  runs in one thread. A gate has one fault site per qubit as it is written: `CZ`, `SWAP` and `S_DAG` are not split into other gates.
- Noise policy in all classes: the noise in a circuit is simulated as it is written; `pvalue` replaces it, and the output says so.
- What used to be ignored in silence is now an error that names the line or the reason: unknown instructions, noise that a method
  cannot treat, several observables where one is assumed, detectors that are random without noise, codes whose memory experiment is
  not protected, probabilities outside [0, 1], and errors that PyMatching would ignore because they flip more than two detectors.
- `StabCode` raises `ValueError` where it had assertions. `stabilizers` is a tuple, and the parity check matrix is [X|Z].
- Profiles of general noise store counts per class of histories: `GeneralNoiseProfile(keys, shots, failures)`. Files written by
  1.1.0 can still be read, pickled objects cannot.
- A polynomial of general noise knows for which p its data determine it (`covered`) and raises a `ValueError` elsewhere, unless you say
  `extrapolate=True`. The standard error of a certified estimate is nan if failures that were not seen could add more than a tenth.
  Without `max_weight`, weights above 100 are included when they are probable.
- `Scaler(error_rate=0)`, the default, now means the noise in the circuit. With `repeat=5`, the interval is that of the mean.
- `num_subspace`, `k_range` and `beta` have no effect any more, and say so with a `DeprecationWarning`. `profile_from_file`
  raises a `ValueError` with the reason if the time is too short.
- `ScalerLDPC` decodes with the BP+OSD of the package. With `max_bp_iters`, `bp_method`, `osd_method` or `osd_order` it takes stimbposd,
  as in 1.1.0. `from scalerqec.Stratified import ScalerLDPC` gives the class, and no longer the module.
- Circuit files may be UTF-8 or UTF-16.

### Removed

- `UniformizedSampler` and the modules `adaptive` and `uniformized`: `LinearNoiseModel.sample_until_accuracy` does their work with
  fewer shots. `sample_bernstein_profile`, `AccuracyControlledProfile` and `BernsteinProfile` are other names for it and its result.
- `scalerqec.QEC`: `ErrorType`, `IRType`, the unused instructions `IF_THEN`, `WHILE`, `REPEAT` and `REPEAT_UNTIL`, the module
  `magicQcompiler`, and in `magic` the classes for factories and the Qiskit simulation. `MGDDistillation.output(p)` computes 15-to-1
  distillation exactly instead.
- `DistanceAnalyzer` with `method="smt"`, which returned the declared distance.
- `CliffordCircuit.save_circuit_to_file`, `get_measIdx_to_parityIdx`, `set_noise_type`, `reset_noise_type`, `show_all_noise` and
  `get_noise_context`, and the examples in that class, `QEPGpython.sample_nonuniform_batch`, and the steps of
  `SymbolicLERcalc` as separate methods.
- `qepg`: `DynamicBitset`, `Sampler`, and the C++ classes behind `HotspotAnalyzer`.
- The choice between several S-curves: the package `Stratified/models` with `ModelType`, `ModelFactory` and `ScurveModelBase`, and in
  `Scaler` the argument `model_type` and the methods `set_model_type`, `compare_models` and `select_best_model`. There is one curve now,
  `scalerqec.Stratified.ScurveModel`, and no logical error rate depends on it. `Scaler.get_model()` still returns it.
- `Stratified/OptimalSampling.py`, which nothing used any more. The single steps of `Scaler` and its relatives, such as `fit_log_S_model` and `subspace_sampling`.
- The functions of the module `Stratified.ScurveModel` (the name is now the class of the curve) and `Stratified.fitting.r_squared`;
  `construct_stabilizers` of the small codes, which their constructors do; `test_commute`; the argument `binary_search_shots` of `ScalerLDPC`. The
  constructors of the instructions of the intermediate representation have changed, for example `ParityInstruction(dest, args)`.
  `qiskitIRCompiler.compile_IR_to_qiskit` takes the code instead of its text; `code.to_qiskit()` is shorter.
- Files that only served single studies: `benchmarksuits/`, `experiment_results/`, `example_results/`, old scripts in `benchmark/` and
  their reports in `docs/`, and the circuits of large distance in `stimprograms/`, which `scalerqec.codes` and Stim make in a moment.
  They are in the history of the repository.

## 1.1.0

- Profile a circuit and fixed decoder once, then evaluate or plot LER over an
  arbitrary p grid without resampling. Save and reload versioned JSON profiles
  with raw counts, provenance, and model-contribution diagnostics.
- Integrate the full binomial support in bounded memory; remove the primary
  Scaler's integer-rounded five-sigma truncation.
- Normalize Stim repeats and grouped operations in Scaler. Reject unsupported
  noise and observable configurations instead of silently changing their meaning.
- Make plots optional, clear state between runs, retain the selected fitted
  model, and reject absent fits instead of exporting default parameters.
- Correct SID injection for coalesced operations and use a decomposed detector
  error model for the default PyMatching decoder.
- Correct repeated-measurement parity propagation, Y-axis decompositions,
  measurement poststates, and composition of mixed Pauli channels.
- Replace Poisson approximations in native Monte Carlo with exact binomial
  sampling and geometric thinning. Correct probability-one behavior and validate
  native batch sizes, probabilities, strided arrays, and record references.
- Write multi-weight samples directly into NumPy buffers. Use portable SIMD
  defaults, with optional local AVX2 via SCALERQEC_NATIVE=1.
- Bundle required C++ and OpenMP runtime libraries in Windows release wheels.
- Add exact small-circuit, sampler, serialization, and native regression tests;
  enforce cross-platform tests and focused profile coverage in release CI.

### Compatibility and interpretation

The single-p API remains available and accepts omitted plot names. Scaler now
requires noiseless SID input and exactly one observable. It does not reuse a
profile for a decoder retuned at each p, and its extrapolation uncertainty is
not a statistical confidence interval. Correctness fixes can change numerical
results compared with 1.0.0. Historical estimates should be revalidated.
