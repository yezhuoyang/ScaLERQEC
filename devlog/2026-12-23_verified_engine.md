# A verified sampling engine, any noise model, and rare events by several methods

**Date:** 2026-12-23
**Branch:** `verified-engine` (from `main` at 0babdb7)
**Author:** Claude (AI pair-programming assistant)

## Objective

1. An infrastructure that is verifiably correct and faster than Stim, also when both use many cores.
2. ScaLER for general noise models (SI1000, SD6, …), and leakage together with Clifford + T.
3. Several algorithms for rare events, as in [arXiv:2511.15177](https://arxiv.org/abs/2511.15177), that check each other.
4. An S-curve without its bias, and one call that decides by itself between Monte Carlo and the methods for rare events, for any input.
5. Distance 17 and beyond, and qLDPC codes with the decoders that belong to them, under every noise model.

## What the audit of the old code found

158 bugs, each confirmed by a second, independent check. 150 are fixed, and 8 were in code that is gone; [the list](2026-12-23_audit.md) says for each what became
of it. The ones that changed published kinds of numbers:

* **The S-curve extrapolation is biased low.** On `surface5` at p = 1e-4 it gave 1.3 to 1.9e-7; the LER is 5.6e-7. On `surface7`
  at p = 1e-4 it gave 0.6 to 1.2e-9 instead of 9e-9, at p = 1e-5 4e-15 instead of 9e-13. R² was 0.98 or better every time. The reference values come from
  the ladder (two seeds) and from direct sampling of the strata.
* `SurfaceCode(d)` had circuit distance ⌈d/2⌉, because of the order of its CNOT gates. The scheme "Knill" had circuit distance 1 for every code, because nothing
  checked its encoded Bell pairs. Now they are n physical pairs with the checks measured on one half, and every outcome is compared twice.
* `SD6NoiseModel` had no idle noise, and `SI1000NoiseModel` a reset error of p instead of 2p and no resonator idling. LERs were 1.7 to 8 times too low.
* The parsers skipped what they did not know: 49 of 72 gate names, all targets but the first on a line, the body of `REPEAT` after its first
  iteration, `CNOT` where `CX` was expected.
* Several entry points for `StabCode` ignored the noise model that they were given.
* The complete test suite passed with 12 planted bugs at once, one of which multiplied the result of `Scaler` by 100.
* The speed comparison with Stim used a Stim build without AVX2 (the wheel for Windows). Against an AVX2 build, the old core was slower on one thread (0.74 to 0.95 times).

## The sampling algorithm

An output bit sees only the parity of its faults, and a Poisson number with mean λ is odd with probability (1 − e^(−2λ))/2. So a fault of probability p *is*
a Poisson number of events with mean λ = −½ ln(1 − 2p). Poisson processes merge, so all events of a block of columns in 1024 shots come from one Poisson number, and one random word per event
says which column and which shot. [QEPG/engine/README.md](../QEPG/engine/README.md) explains it in full.

A chunk of 1024 shots with thousands of detectors each does not fit into the cache, and then every event waits for the memory: at d = 25, or with some hundred rounds,
most of the lead over Stim was gone (2 to 3 times an AVX2 build). But a fault flips detectors that are close together in the circuit. So long shots are filled from front to back through
a window of a few words per shot. All rounds in the bulk of a memory experiment have the same columns, moved by a constant number of detectors, so they share one set of tables, which stays
in the cache as well. Nanoseconds per shot on one thread before and after, at p = 0.001:

| Surface code | before | after |
|---|---|---|
| d = 7, 100 rounds | 684 | 596 |
| d = 7, 300 rounds | 4,206 | 1,465 |
| d = 7, 3000 rounds | 69,709 | 13,158 |
| d = 5, 1000 rounds | 8,342 | 2,085 |
| d = 21, 21 rounds | 2,596 | 1,195 |
| d = 25, 25 rounds | 4,504 | 2,378 |

The tables of two steps are equal only if a whole number of rounds fills a whole number of 64-bit words. That takes 3 words for d = 5 and 7 and 9 words for d = 17, but 33 to 55 words for d = 19 to 25,
more than a window has. Such circuits need new tables for every step, and get 4096 shots per chunk so that each table is used longer.

Two things outside the sampler proper cost more than the sampling of small codes:

* Threads. A thread takes about 0.1 ms to start, so with all 32 threads a batch of 65,536 shots at d = 3 took 2.7 ms instead of 0.15 ms on one. By default the first chunk is now timed, and T = √(work / cost of a thread)
  threads are started. An explicit number is honoured.
* Memory. Windows needs longer to provide the pages of a new 40 MB array than we need to fill it, and does not get faster with more threads. Batches can now be written into the arrays of an earlier one. With that, eight threads
  scale: 0.7 to 4 billion shots per second at d = 3.

What was tried and not used:

* A window whose rows are copied into complete rows first, and these then into the result: 73 MB of buffers per thread for d = 7 and 3000 rounds, and slower than no window at d = 13 to 17. Finished words now go straight to the result.
* 8192 shots per chunk: not faster than 4096. 4096 shots for circuits with a period: not faster than 1024.
* One loop for short and long shots with the window as a template parameter: 5 to 14 % slower for small codes, because the compiler no longer kept everything in registers. Short shots are the case of one step in a function of its own.

* Geometric skipping from one fault location to the next, as in the first core. It needs a logarithm per fault and merges nothing: 0.74 to 0.95 times the speed of an AVX2 build of Stim on one thread.
* Compiling for AVX2: 0 to 7 % faster. The work is one or two XORs per event at a random address; there is nothing to vectorise.
* Copying each shot out with `memcpy`: for d = 3 the call costs more than the sampling. The sampler writes whole words over the tail of the previous row.

## Verification

Three kinds of evidence, from strong to weak: theorems, exact comparisons with another program, and statistics.

**Theorems** (Lean 4, only its three standard axioms). [verified/README.md](../verified/README.md) lists them.

* The inner loops are terms of a small language, MiniC, whose semantics are 100 lines of Lean. Each of the six functions runs to its end without undefined
  behaviour and computes a given pure function. Lean prints the C header. 1,200 calls with random arguments gave the same results in the Lean semantics and in the compiled C (MSVC and four builds with GCC).
* One theorem leads from Born's rule to the bits that the sampler writes: circuit → faults → rates → Poisson events → random words → alias tables → chunks → the calls in `sampler.cpp`, for short shots and for the sliding window.
  One link that Lean cannot see is the order of calls and tables in the C++ file. `verified/prob/pattern.py` recomputes whole chunks in Python and compares every bit. `verified/prob/evaluate.py` does the same for small tables with the functions in the theorems themselves, which Lean evaluates.
* The methods for rare events get their faults and their shots from the same proved functions (`EventSampler`). Until the final review they had drawn the faults with NumPy. Of these methods themselves, only the formulas are proved.
* Its first step is a checker for compiled circuits, proved against quantum mechanics (states, projections, Born's rule). It accepted all 92 bundled circuits with SI1000 noise.
  The checker sees what faults flip, but not what the compiler makes of it. In the final review, a compiler with a planted error that loses every Y error passed `certify.py`. So the script now goes the whole way from a user's circuit to the shots: the checker, a second calculation of the fault table,
  and two chunks of shots compared bit for bit with the functions in the theorems.

**Exact comparisons**

| Part | Compared with | Result |
|------|---------------|--------|
| what every fault flips | Stim's forward simulator, 1,800 random circuits over the whole instruction set | equal |
| probabilities of the faults | the product over the channels, computed from their definitions: 4,800 tables, 963,000 characters | largest error 6e-16 |
| fault tables | a second program, `verified/tools/fault_table.py`, which uses the definition of the channels and what the checker has proved: 16,000 tables of random circuits, and all bundled circuits with SI1000 noise, up to 2.2 million faults | all rates equal to 1e-12 of the noise |
| error models | Stim's, for the bundled circuits and all codes that Stim generates | equal |
| parser | Stim's: 443,000 texts, many of them damaged | nothing accepted that Stim refuses; every error names its line |
| first core, engine and Stim | each other, on every fault of all 92 bundled circuits | equal |
| leakage | density matrices: 28,900 random circuits with up to 5 qubits; the fast path against a general algorithm on 24,000 courses of large circuits | equal |
| general noise | enumeration of all histories, 77 random circuits | equal to 7e-15 |
| noise models SD6, SI1000 | a program written from the tables of the paper only | 80 of 80 error models equal |
| codes | Stim's flow checker on 400 random stabilizer codes, three schemes each | every round measures exactly the stabilizers |

**Statistics**

* Joint distributions of all output bits from the samplers and from Stim, on some hundred random circuits and on memories with up to 500 rounds: no deviation. The smallest of 1,570 p-values was 2e-4.
* The sharpest single number: the [[98,18,4]] code with code capacity noise p = 0.02 and the same decoder fails with probability 0.0332827 ± 0.0000061 in 864 million shots of the engine, and 0.0332908 ± 0.0000071 in 617 million shots of Stim.
* Leakage against Clifft on circuits of QCCDWeb: surface code d = 3, 5, 7 and the [[72,12,6]] code. All pairs of outputs were compared, 212,000 of them; the mean square of the deviations in units of their errors is between 0.97 and 1.00.

**Do the tests notice errors?** In the audit, the old test suite passed with 12 planted bugs at once. This time every engineer planted bugs, one at a time, in a private copy: about 2,000 in the C++ and Python files, in the printed C header and in the
checking scripts. The tests notice all but about 30, and for each of these there is a reason: most do not change any result, one cannot be reached from Python, one only costs speed. The first rounds found gaps in the new tests, too, which were closed.

**The final review.** At the end, three reviewers who had not written the code looked for errors in the statistics, in the proofs and in the repairs of the audit. They found 28 things, all repaired. These changed numbers or what is claimed about them:

* `importance` trusted learned rates too much. On codes in which one quiet kind of failure decides, it gave wrong values with small errors. Its interval now allows for one more failure of a kind that no shot from the circuit's own law has shown.
* An extrapolated S-curve did not say which numbers of faults nobody had looked at. They now raise its upper limit, and a warning names them.
* `exact` lost digits at very small rates, because its sum has terms of both signs. Small rates are now sums of positive terms.
* `certify.py` did not see an error in the fault table. It now checks this step as well, and the shots.
* `docs/scurve.md` said that rates from the S-curve of 1.1.0 are too low. For large distances they can also be too high.
* One audited bug had a test that would not have noticed its return.

The measurements after the review found one more: if somebody had used the same `Experiment` for the exact method before, `logical_error_rate` took the time of a large call of the decoder for that of one syndrome, and thought that only Monte Carlo is fast enough.

## Rare events

The number of *events* n takes the place of the number of faults: LER = Σ_n Pois(n; Λ) f_n for every noise model, and when the noise is scaled only Λ changes.
[docs/rare_events.md](../docs/rare_events.md) describes the methods. This is what we learned while making them.

**Every method was wrong at first, and only many short runs against exact values showed it.** One run with a plausible error bar shows nothing. Since then every method has to
pass the same test (`benchmark/rare_calibration.py`): 100 seeds on each of ten small circuits, mean z within three standard errors of 0, standard deviation of z at most 1.25,
and 95 % intervals that contain the truth in at least 90 % of the runs. What it and larger codes found:

* *Ladder.* The first version (Markov chains that walk up and down in n with flat-histogram weights) was biased by −3 % on small runs. The version that is in the package goes down once,
  and its weights are unbiased at every step: delete a random event; if the rest still fails, count how many random insertions it takes until it fails again. The mean of that count is
  exactly f_n / f_{n+1}, however similar the lists are. But unbiased is not enough: a few paths carry most of the result, and small groups of lists miss them, all in the same way. So
  the groups have a least size that grows with the number of steps, and a run that cannot afford it is refused.
* *Lengths that the ladder steps over* were interpolated on a logarithmic scale at first. That is wrong where f(n) alternates (codes with an odd-even effect) and at strong noise. They are now measured with
  a few lists.
* *Post-selection.* With more noise, fewer shots are kept, so from a kept failure there may be no way to another one. The ladder follows all lists that the decoder gets wrong, kept or
  not, and counts the kept ones.
* *Splitting.* The first version used Markov chains at a sequence of noise strengths, as in the literature. For a surface code of distance 7 at a hundredth of p = 0.001 it was 21 to 53 % too low in six
  runs of 45 seconds, because the chains forget too slowly. Now it is a sequential Monte Carlo sampler, unbiased for any number of lists. A move first changed the faults of all rates at once.
  With biased noise or crosstalk, whose rates differ by a factor of 100, the rare faults then decided how much a move could change, and the frequent ones froze: for a surface code of distance 9 five of six
  runs were 3 to 5,000,000 times too small, with intervals that did not say so. Now every move changes faults of one class, and the classes take turns.
* *Shots built around chains* (`min_weight`) missed a few per cent at first: failures in which no short chain fails, only a longer one. Now ordinary shots stand for these, and where they are too few to meet one,
  the numbers for the shorter chains tell how many to expect. At strong noise that is most of the failures: without it, the error for distance 17 at p = 0.003 was 65 % instead of 9 %.
* *Mixtures* broke `min_weight` once more: two patches of different distance in one circuit, blocks whose failures need 8 to 20 faults, bursts with probability 1e-9. Its values were 3 to 14 times too low, with intervals
  that did not say so. Four things were wrong. (1) Where one node lies on every closed walk of faults, or a loop can be walked in one direction only, nearly all walks led nowhere. They now know such nodes and directions.
  (2) A single try whose walks branch a thousand times can carry the whole result. The upper limit now looks at the tail of the largest contributions, as is usual for importance sampling
  ([arXiv:1507.02646](https://arxiv.org/abs/1507.02646)), and a warning says so. (3) Such a try could take minutes. Now a random half of its walks is given up when they take too long, and the others count twice, which
  changes no average. (4) Chains that the tables know and no try finds: ordinary shots now look for such failures, and the upper limit allows for them. After that, 97 % of 186 intervals on six such mixtures were right.
* *Shots in vain.* At distance 25 and a tenth of the noise `min_weight` did a hundred times the work that is needed. Chains of 11 faults exist there, but they are 10^8 times rarer than those of 12, and the walks find none.
  The planner took a failure that no run will ever see for a huge variance, and spent two thirds of all shots on it. What no run could notice now goes into the error with twice its probability, and gets no shots. In the same
  place: a run with a wanted precision ended by the variance that it had measured, but the result also allows for what the pilot runs saw. So 12 to 24 % were reported where 5 % were asked for, and time was left.
  And caution was paid for again and again: every number of faults got a hundred shots, in case the pilot runs had misjudged it, and every further round made them once more, though most could not matter if they were
  a hundred times as frequent. Without these a run to 5 % takes half as long.
* *Two observables.* When there was time for longer tables, those of two observables could be taken for each other, and an observable that nothing flips ended all worker processes. One is a wrong number (4 % too low,
  with an error of 4 to 5 %), the other an error message about memory. Tests with one observable, or with one process, saw neither: random problems with two processes did.
* *A suspicion that was none.* For one circuit 1,342 answers of the front door were on average 0.4 % below a reference value, three of its standard errors, with no bug in sight. A comparison with 1.5 billion shots showed that the
  reference was too high by 0.13 % and the rest was chance. Before a deviation is called a bias, the reference must be better than the deviation.
* *An upper limit without a bound.* One tiny failure was met, and the error came from larger ones that might have been. The formula of Fay and Feuer then took variance / mean for the size of one count: with 300 shots the limit was
  1e-3, although a run that meets nothing at all says 6e-8. The error itself is now the largest size that is assumed.
* *Processes that stay.* The worker processes of a script that was killed waited for their next job for ever, each with some hundred megabytes. Now they end when their parent does. And Ctrl+C at a moment without work ended
  them, so that the next computation blamed a full memory. Now they survive it, and missing ones are replaced.
* *Time limits* need tests of their own. A run with a limit for the time and one for the error that it could not reach went on forever in `splitting`, because every new round was allowed its first jobs. All methods are now
  tested on a simulated computer whose clock runs with the number of judged shots, with one process and with four.
* *Decoders that guess.* Equal shots are judged once, so a decoder with a random answer (a time limit, a random schedule) made every method wrong without a sign. Now a few shots are judged a second time.
* *Rare faults.* A burst with probability 1e-9 leaves no trace in random samples. Faults below 30 % of the typical rate, if they are few, get shots of their own (`rare/classes.py`). If they are many, as with crosstalk,
  the ladder checks at every length whether failures need one of them, and takes more lists where they do. At first it also asked at lengths that its sweeps pass over, where it had no list at all, and concluded that
  every failure there needs a rare fault: at distance 17 the upper limit was then 40,000 times the value. Three seeds had not shown this. The fourth did.

**What random samples cannot exclude.** A set of few faults that always fails can hide among longer lists: none of the first ones may contain it. For a while the interval of the ladder allowed
for every such set. That was honest, and useless: for the [[144,12,12]] code the upper limit was a million times the value, because nothing is proven about BP+OSD. Now the interval allows
for sets with as many faults as the smallest failure that was met, or more, and a warning states what smaller sets could add. To find small ones, the lists at the end of a run lose one fault
after the other as long as they still fail. The size of the allowance rests on one measurement: a set that fails alone also does so in at least every second longer list that contains it
(52 to 73 % for matching on surface and repetition codes of distance 5 to 17, 64 to 76 % for BP+OSD on the [[90,8,10]] code).

**Decoders.** BP+OSD of the usual packages fails for some *single* faults (for 41 of 638 in a circuit of the [[58,16,3]] code), and then its logical error rate at weak noise is that of the decoder and not of the code. The one in
the engine tries several starts and corrects all single faults of the eight circuits of distance 3 and more that we tried. It works on 16 shots at once with 16-bit integers.

**The S-curve.** The logistic form of 1.1.0 falls much faster than f(n) close to the smallest number of faults that can fail, and the quality of its fit does not show that. The new one begins at this number,
and what it assumes beyond the data was learned from 61 circuits. [docs/scurve.md](../docs/scurve.md) compares both.

## Results

**The sampler.** Shots per second against Stim, 35 circuits, all programs on the same busy computer (Intel i9-13900F, Windows 11), the package as pip builds it:

| | Stim 1.15.0 compiled with AVX2 | Stim 1.16.0 from PyPI (SSE2 on Windows) |
|---|---|---|
| one core | 5 to 43 times, median 16 | 8 to 157 times, median 43 |
| eight threads against eight Stim processes | 8 to 43 times, median 14 | 8 to 94 times, median 39 |

The compilation of the circuit takes longer than Stim's (0.23 s for d = 25), so for less than 10,000 to 25,000 shots Stim is done earlier. And plain Monte Carlo of a small code spends its time in PyMatching: 700 ns
per shot for d = 5, where drawing the shot takes 3 ns. Hence the other half of this work: fewer decoded shots.

**One call for everything.** `logical_error_rate` was tried on 1,200 random problems with known answers: 97.1 % of its intervals contain the exact value. On 45 problems from LER 0.1 to 2e-10
its error (median of three seeds) was 1.23 times that of the best method alone with the same time, in the geometric mean, and at most 1.5 times but for a factory of T states (3.0, where the more precise method leaves something out of its interval), so the decision costs little ([docs/automatic.md](../docs/automatic.md)).

**Large codes.** One thread and up to a minute give the logical error rate of the surface code with d = 17 to 5 % at p = 0.001, and at a tenth of the noise from the same run (3.2e-10 and 1.9e-19 for uniform noise). d = 25 takes one to four
minutes with four processes (2.7e-14, 2.3e-12 with SI1000), and d = 31 two (2.2e-17). Runs of up to an hour of the `ladder`, which works in a different way, agree for d = 17 to 25.
The bicycle codes [[72,12,6]] and [[144,12,12]] need the BP+OSD of the engine: 7 and 50 µs per
shot at p = 0.001 on one thread, where `ldpc` needs milliseconds, and fewer failures than the published decoder. For [[288,12,18]] they give 4.3e-5 (between 1.4e-5 and 1.0e-4) at p = 0.004, and at p = 0.003 only an upper limit of 1.9e-5
([docs/scale.md](../docs/scale.md)).

**Rare events.** 100 runs of every method on each of ten circuits with exact answers, at two noise strengths: 117 of 120 rows meet the criterion that was set beforehand, and the other three do so with 600 new runs. `importance` refuses 94 of 100 runs on a circuit
with rare bursts, as it should ([docs/rare_events.md](../docs/rare_events.md)). On larger codes the methods agree with each other, down to 1e-23 (d = 21 at p = 1e-4: `ladder` 8.7e-24, between 6.6e-24 and 1.4e-23; `min_weight` 1.11e-23). Below that, only `min_weight` gives a value.

**The S-curve.** On sixteen circuits at three noise strengths the intervals of the new curve contained the reference value in 237 of 240 fits, and those of `logical_error_rate` after the same four seconds in 239. For `surface7` the published form gives 0.71 of the logical error rate at p = 1e-3, 0.05 at 1e-4
and 0.004 at 1e-5; the new form 0.99, 0.97 and 0.64, from the same shots ([docs/scurve.md](../docs/scurve.md)).

**Leakage.** The surface code of QCCDWeb with d = 5 and leaking qubits: 7.4 million shots per second on one thread; Clifft draws about 1,000. Replacing the leaks by depolarizing noise gives an LER that is 2 to 4 % too low if the ions are cooled, and 3.7 (d = 3) to 11
times (d = 5) too low if they are not ([docs/leakage.md](../docs/leakage.md)).

## Decisions that are the owner's

* **S-curve.** The old fit is wrong wherever the strata that matter were not sampled: too low at low p (above), and at large distance it can be too high ([docs/scurve.md](../docs/scurve.md)). The old form is still there (`ModelType`), so
  results that were made with it can be reproduced and checked against the new default.
* **Results of 1.1.0** that used `SurfaceCode`, `SD6NoiseModel` or `SI1000NoiseModel` have to be computed again.
* **Branch `StabSchedule`.** Its ideas are in this version, written anew: reading all targets of an instruction (066dffc), qubit count and normal form when a file is read (0e1f309), `REPEAT` blocks (19100bd), export to Qiskit (076f33e), and
  `Scaler.calculate_LER_from_StabCode` (1491005). One part was left out: the schedule of CNOT gates of 19100bd and 73c237b uses one order of directions for X and Z checks, which halves the circuit distance in one of the two bases.
  `StabCode.add_stab(..., order=...)` and `_build_cx_schedule` replace it. Merging the branch as it is would bring the old files back.
* **QCCDWeb.** `scalerqec.leakage` samples its circuits some thousand times faster than Clifft and agrees with it. But the server accepts results of circuits with leakage only from a sampler with the name "clifft", its determinism check compares only 4 shots,
  and weighted results (rare events) have no place in its format. These three need changes in QCCDWeb.
* **Leakage of three-qubit gates.** Clifft splits CCX, CCZ and CH into smaller gates, so a leaked qubit removes only a part of the gate. The package does the same. Whether that is good physics is a question for the experiment.
* **The first C++ core** stays as an independent second implementation for the tests. It has one thread; everything that samples uses the engine.
* **Generated HTML** in `docs/` was not rebuilt. `python -m sphinx.cmd.build -b html docs/source docs` does it.
* **LogiQ sketch in README.md:** `[n=40, k=1, d=5]` with the checks shown has k = 0. The README says now that LogiQ and MagicQ are planned.
* **Version number.** 1.2.0, decided on 2026-12-25.
