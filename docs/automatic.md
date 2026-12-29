# One function for every circuit

`logical_error_rate` takes a circuit and returns its logical error rate (LER) with a 95 % interval, the method that it used, the
reason for it, and an independent check. This page says how it decides, how to read the answer, and how far to trust it.

```python
from scalerqec import logical_error_rate

answer = logical_error_rate("stimprograms/surface/surface7", p=1e-4, seconds=20)
print(answer)
```

```text
LER = 9.306e-09, 95 % interval [8.49e-09, 1.02e-08]
  event: L ≠ c: the observable L0 is not what the decoder answers, c
  method: min_weight. Plain Monte Carlo would need about 5e+10 shots for this accuracy, 12 hours here; min_weight took 0.4 s.
  check: the ladder gives 9.58e-09 [6.6e-09, 1.5e-08] and min_weight 9.31e-09 (z = -0.1)
  check: at 28.9 times the noise, Monte Carlo gives 0.0063 [0.0055, 0.0072] and the ladder 0.00651 (z = 0.4)
  noise: SIDNoiseModel, p = 0.0001; decoder: PyMatching; 5 s
```

## What it takes

| Input | Remarks |
|---|---|
| a file, a text, a `stim.Circuit`, a code of `scalerqec.QEC` | with the noise that is in it, or with `noise=SI1000NoiseModel(0.001)` or another noise model, or with `p=0.001`. `p` and `noise` *replace* the noise in the circuit, and the answer says so |
| `p=0.001` | short for `noise=SIDNoiseModel(0.001)`, uniform depolarizing noise: `DEPOLARIZE1(p)` on every qubit of a gate or measurement, before it, and none for resets and idle qubits. This is less than what is usually called circuit-level noise: with `SD6NoiseModel(0.001)`, a surface code with d = 3 fails 3.5 times as often |
| a `stim.DetectorErrorModel`, or a file with one | its errors are the noise |
| a circuit with leakage, T gates or other rotations | the options of `scalerqec.leakage.experiment` can be given, too ([leakage.md](leakage.md)) |
| a program that decides with `if` and `while` on its results: a `@dynamic` function, or its text | the methods, checks and reports are the same ([dynamic.md](dynamic.md)) |
| `decoder` | nothing: PyMatching if it suits the circuit, otherwise BP+OSD ([see below](#which-decoder)). Or one of the names `"pymatching"`, `"correlated"`, `"correlated_by_basis"`, `"bposd"`, `"separate_xz"` (BP+OSD on X and Z checks apart), `"certified"` (matching whose answers a proved program checks), `"matching"` and `"blossom"`, or each with `" on one basis"` (two programs for matching, as in [proved error rates](certify.md)), a [decoder with promises](decoders.md), a decoder made for `sinter`, or any object with `decode_batch` |
| `postselect` | what discards a shot: the numbers of detectors that fire (for a mask: `np.flatnonzero(mask)`); a tag of detectors, such as `"flag"`; `"detectors"` for all of them (but not for those with the tag `herald`, which only report an error, such as a lost atom); the names of observables, such as `"L2"`, that the decoder predicts wrongly: logical outcomes that are known beforehand, as in a distillation; a function of the detection events; or `gap_below(10)`, if the decoder is not sure enough ([schemes.md](schemes.md#post-selection)). The LER is that of the shots that are kept, and `answer.kept` is their share, with a 95 % interval |

What cannot work is refused with one sentence: a circuit without noise or without an observable, a detector that is random even
without noise, an unknown instruction (with its line), or more rounds than fit into memory. `S[T]` and `S_DAG[T]` are T gates, as in other
simulators, so that a `stim.Circuit` can have them. Other tags such as `I_ERROR[LEAKAGE:0.01]` mean something elsewhere, but not here: the answer warns you. Write `LEAKAGE(p)` and `R_X(a)`.

## How it decides

There are no rules like "importance sampling below p = 0.001". The methods of [rare_events.md](rare_events.md) run for a moment on the
circuit at hand, and what happens there decides.

1. **Can it be known without sampling?** With no more than 22 detectors and observables that matter, all patterns are decoded and
   their probabilities are added up, if this takes less than 15 s and a quarter of the time. This result has no error bar. If every detector discards the shot,
   only detectors that are open at the same time count, so this works for [cultivation](cultivation.md) and factories, too.
   If it turns out that this takes longer, the next steps begin. If their pilots do not promise the precision any sooner, and the exact sum fits into
   the rest of the time and into 2 GB of memory, it is taken after all. Otherwise the answer says what it would need. Whoever has asked for
   `method="exact"` gets an error with the time that it needs.
2. **Plain Monte Carlo** gets a trial run, called a pilot: 5 % of the time, or 20 failures.
3. **Is that enough?** Monte Carlo does the whole job if more than 20 % of the shots fail, or if it reaches `rel_err` about as soon as the
   pilots of the other methods would be done, even if its 20 failures were lucky. Also if fewer than 1000 syndromes can be decoded in the
   time, or if a shot has more than 4000 faults.
4. **The methods for rare events** get pilots with 10 % of the time each: `sectors` if there are T gates and every detector discards the shot; `ladder`; `min_weight` if the decoder is matching, otherwise
   `importance`; and `stratified` if none of them works, or if the decoder is not matching and a shot has less than one fault on
   average. `ladder` may take a third of the time if it needs that and can become the best method, or a fifth if it can only be a check.
   The error of a pilot tells what the method will reach in the time that is left: errors fall like 1/√time, and by another factor of
   0.6 to 0.7, because a pilot loses time with preparations.
   **The smallest predicted error wins.** But a method with more assumptions must be better by a factor of 1.15, in the order
   `monte_carlo`, `sectors`, `stratified`, `ladder`, `min_weight`, `importance`.
5. **The chosen method starts again with new random numbers.** The pilots do not enter the result: perhaps the method was chosen only
   because its pilot was lucky. There are two exceptions, and the answer names them: no time for another run, and a noise scale at which
   the main run found less than a pilot.
6. **The check** compares the result with everything that did not go into it. If this is too rough to check anything, `splitting` gets up
   to 15 % of the time before the main run, unless that is hopeless. After the main run, the time that is left goes to `ladder` or plain
   Monte Carlo, if there is still no check.
7. **If nothing works in the time**, the answer is the result with the smallest `high`: the rate is probably below it. It says how much time would be needed if a pilot can tell.

If you ask for a precision, the pilots stop at twice this error, and they are not longer than with a limit of 20 s. So a generous limit
costs nothing. They are repeated with four times the time if none of them promises a value, or if the best method would be busy for more
than 100 s. And the tables that `min_weight` needs may take a third of the time for which `ladder` would be busy.
`answer.plan` lists what every method promised, or why it could not be used. "Of the order of" means that its pilot saw little.

**In short:** `exact` for distance 3; `min_weight` for nearly everything that matching decodes; `monte_carlo` if failures are
frequent, and for other decoders than matching as long as it sees some; `stratified` for small codes, and where one to three faults do
all the harm, as with leakage; `sectors` for cultivation and factories with T gates; `ladder` for rare failures with other decoders than matching.

## How to read the answer

* **`LER = ..., 95 % interval [...]`**: `answer.ler`, `answer.low`, `answer.high`; `answer.rel_err` is the relative standard error.
  All of them are measured, and none is a proved bound. If no failure was found, `ler` is 0, and the rate is probably below `high`. Draw error bars with `low` and `high`: the errors of rough results
  are skewed, and with `rel_err` above 0.1 to 0.3, ± 1.96 standard errors contain the right value in only 80 to 90 % of the cases.
* **`method: ...`** and **`check: ...`**: `answer.method`, `answer.reason`, and a line for every independent result, where z is the
  distance in standard errors.
* **`warning: NOT consistent`**: two methods disagree by more than chance allows (if Monte Carlo is one of them, then also after a
  second run with four times as many shots, if there was time for it), and the interval contains both results. Find the reason
  before you use the number: run `rare.cross_check` with more time.
* **`warning: nothing excludes failures with fewer faults than those that were met`**: only for matching a search tells how many
  faults a failure needs. With BP+OSD, T gates or your own decoder, fewer may be enough in a case that no run has met. The warning says
  how much this could add. It is not in the interval, and what the answer says about its precision holds only if there are no such failures.
* **`warning: kinds of failure that were not met may decide`**: here they must be expected, for example because some faults are much
  rarer than the others. `high` allows for them, `ler` does not.
* **Other warnings**: the precision was not reached (and how long it takes, if the result is good enough to tell), all that is
  known is what the rate is probably below, no check was possible, or the decoder has a weakness for this circuit.

`answer.at(0.1)` is the answer for all fault rates times 0.1, from the same run: most precise if you ask for it from the beginning, with
`scales=(1, 0.1)`. If plain Monte Carlo was chosen, only the scales that you asked for are there, and all others raise a `ValueError`; so
do scales above the largest one that you asked for. The decoder stays the one for scale 1. One that knows the weaker noise can be better: `surface7` with p = 1e-3 and
scale 0.01 has the LER 1.4e-12, and with `p=1e-5` 9e-13.

A scale multiplies the rate r of every single fault, which happens with the probability (1 - exp(-2 r)) / 2. A channel with a stronger p is almost the same, but not exactly: for the first stage of magic state
cultivation, scale 10 at p = 0.001 gives 8.52e-4, and p = 0.01 gives 8.71e-4. At scale 2 the difference is 0.2 %.

## What the check can show, and what not

* **The pilots at the target** reach it in different ways: from many faults down, from chains of few faults up, by counting, or with
  weights. The interval in the line of a check says what it excludes. With the usual settings, answers that were made wrong by a factor
  of 2 were noticed in 47 of 60 cases: nearly always up to distance 7, but only in half of the cases at distance 9 and 11, where the
  pilot of `ladder` is rough. Answers wrong by 20 % were noticed in 14 of 60. For more, give `rare.cross_check` more time.
* **With T gates** only Monte Carlo can check `sectors`. For [cultivation](cultivation.md) up to d = 3 this takes seconds. For distances
  (3, 5) at p = 0.001 it would take 15 minutes or more, so the answer says that no check was possible.
* **Plain Monte Carlo** gets the time that is left, at most as much as everything before it, if nothing else can check the result at the
  first noise scale. It counts failures of every kind, so it can contradict a value that is far too low.
* **Monte Carlo at stronger noise** runs at the weakest noise at which it finds 200 failures in a twentieth of the time, and `ladder`
  must give the same LER there. There, more faults cause a failure than at the target. So this tests the LER only if a fifth of it or more
  comes from the same numbers of faults: then it noticed most errors by a factor of 2 or 3, otherwise hardly any. If it is the only
  check and does not reach so far, a warning says that no independent check was possible. This is the rule for `ladder` with other
  decoders than matching at low LERs.
* **The time.** The pilots that check get at most a fifth of it. If they were too short to check anything, the main run leaves
  `ladder` the time that it needs, as long as the rest is plenty for the precision that you asked for: at distance 17, two minutes
  on one thread are just enough for both (on a busy computer, one of three answers had no check), and three if you also ask for a tenth
  of the noise. If the main run ends early, `ladder` gets up to twice the time that it needs, and it tries with two thirds of it. If
  there is too little time for it, a warning says how much it needs: one to three minutes at distance 17.
* **Not tested here** is what all methods have in common: the table of faults made from the circuit (the tests of the package compare it
  with Stim, and `verified/tools/certify.py` checks it for your circuit), and the decoder.
* **False alarms**: at most 1 % of the right answers by construction, and 2 of 1200 answers [below](#is-it-right).

Monte Carlo is not checked, because it assumes nothing, and an exact answer has no error to check.

## By hand

| You want | Write |
|---|---|
| a method of your choice | `method="ladder"`. The pilots then run only for the check; `check=False` leaves them out, too |
| the best result in ten minutes | `seconds=600, rel_err=None` |
| 2 %, whatever it takes | `seconds=None, rel_err=0.02`. If no method finds a failure, it gives up after about three hours |
| values to average, or to fit a curve to | `seconds=30, rel_err=None`. A run that may stop at a rough `rel_err` stops too early if it has missed something: with 0.4, its values were on average 7 % too low (the intervals allow for it) |
| the LER at several noise strengths | `scales=(1, 0.3, 0.1)`, then `answer.at(0.1)` |
| all methods, pair by pair | `e = scalerqec.auto.experiment(circuit, p=1e-3)`, then `rare.cross_check(e, seconds=60)` |
| another decoder | `decoder="bposd"` or another name, or your own |
| more processor cores | `workers=8`: eight processes. Starting them is not part of `seconds` |

## Which decoder?

The LER belongs to the circuit *and* its decoder. PyMatching is used if it suits the circuit, otherwise BP+OSD, and the answer says why:

* Every error must split into parts that flip one or two detectors. PyMatching would ignore the others without a word. (If only parts
  without detectors are left over, `decoder="pymatching"` uses it all the same.)
* PyMatching must correct single errors as well as BP+OSD does. It may miss up to 0.7 % of the noise; a warning says so then. An LER
  proportional to p is the sign of such errors.
* If there are heralds of erasures, it is PyMatching with correlations, which uses them.

LER, and time of a shot on one thread (relative errors 2 to 8 %):

| Circuit, `p=0.001` | `"pymatching"` | `"correlated"` | `"bposd"` | taken if you give none |
|---|---|---|---|---|
| `surface/surface5` | 5.4e-4 (3 µs) | 2.6e-4 (7 µs) | 2.0e-4 (25 µs) | PyMatching |
| `square/square3` | 6.6e-3 (0.8 µs) | 4.0e-3 (2 µs) | 1.8e-3 (3 µs) | PyMatching, with a warning |
| `square/square5` | 1.1e-3 (6 µs) | 4.5e-4 (17 µs) | 1.9e-4 (44 µs) | PyMatching |
| `color/color3` | 2.5e-2 (0.6 µs) | 2.6e-2 (1 µs) | 1.1e-2 (2 µs) | BP+OSD |
| `color/color5` | 6.6e-2 (4 µs) | 6.0e-2 (11 µs) | 2.1e-3 (31 µs) | BP+OSD |
| `color/color7` | refused | refused | 4.3e-4 (180 µs) | BP+OSD |
| Steane code with flags, 3 rounds | 1.8e-2 (0.2 µs) | 2.9e-3 (0.6 µs) | 7.7e-4 (0.7 µs) | BP+OSD |
| [[72,12,6]], 6 rounds | refused | refused | 2.0e-4 (7 µs) | BP+OSD |

So `"bposd"` is worth a try for any circuit. But it takes longer, and `min_weight` works only with PyMatching.

An error model without suggested splits (`circuit.detector_error_model()` alone) is split by the two bases of the code, like its circuit. A
`Matching` that you have built with `enable_correlations=True` is used with correlations.

**Matching in two passes** lowers the weights of edges that often come with an edge that it has found. So it matters into which parts an
error is split, and there are two names:

* `"correlated"` takes the parts that Stim gives, as PyMatching and sinter do. Use it to compare with their numbers.
* `"correlated_by_basis"` takes parts that flip detectors of one basis: only X checks or only Z checks. **It is often better**, so use it if
  you do not compare.

Stim splits some errors into two edges to the boundary although one edge joins both detectors. With these parts the rotated surface code
of distance 3 gives an answer that differs from the measured value for 4 or 6 of its single errors, and at p = 0.0001 it fails five times as often as with one pass.
[Others have seen this](https://github.com/oscarhiggott/PyMatching/issues/193), too. If parts of one basis correct such errors, a warning
says how many. We compared both names on the same shots of 90 circuits:

| Circuits | How many | Failures with `"correlated_by_basis"`, divided by those with `"correlated"`: all together | for each circuit |
|---|---|---|---|
| XZZX codes with erasures, d = 3 and 5 | 6 | 0.65 | 0.44 to 0.84 |
| surface codes with crosstalk | 6 | 0.87 | 0.80 to 0.92 |
| surface codes, d = 3 | 12 | 0.89 | 0.61 to 1.00 |
| surface codes with erasures | 9 | 0.90 | 0.78 to 1.03 |
| surface codes, d = 5 | 16 | 0.92 | 0.76 to 0.99 |
| surface codes, d = 7 and more | 16 | 0.93 | 0.86 to 1.00 |
| lattice surgery | 9 | 0.97 | 0.82 to 1.00 |
| repetition codes | 3 | 0.98 | 0.94 to 0.99 |
| toric codes | 4 | 0.99 | 0.95 to 1.00 |
| stability experiments | 6 | 0.99 | 0.96 to 1.00 |
| **toric codes with erasures** | 3 | **1.04** | 1.02 to 1.05 |

So toric codes with erasures are the exception: use `"correlated"` for them.

Not every circuit has parts of one basis. The answer says which ones `"correlated_by_basis"` has taken:

| What the circuit shows | Parts | The answer says |
|---|---|---|
| Its detectors have two bases, as in most memories | of one basis | `the parts of errors are those of one basis` |
| The same, but with these parts more single errors lead to a failure. We have seen this only at distance 3 | Stim's | `the parts of errors are Stim's: they correct more single errors here` |
| An error that is two errors at once (X and Z, for example) flips two detectors of the same basis. So there are no two bases: a twist or a folded patch, as for a logical Y | Stim's | `the parts of errors are Stim's: this circuit has none of one basis` |

An error model alone does not show the third case. (A memory of logical Y at distance 5 fails 6 to 13 % more often with parts of one basis.)

**For very weak noise, `"pymatching"` is the better one.** Matching in two passes fails for some pairs of errors at distance 5 that
one pass corrects: one pair of 24,000 with `"correlated"`, and one of 49,000 with `"correlated_by_basis"`, by their probabilities.
[This goes on for larger distances](https://arxiv.org/abs/2610.26785). The warnings only look at single errors.

**Your own decoder** should always predict the same for the same detectors, because equal shots are decoded only once. Some syndromes are
decoded twice to notice one that does not, because it has a time limit, for example. Then only plain Monte Carlo is used, which
decodes every shot, and the answer says why. All 327 test runs with decoders that give up in 0.1 % of the cases (for larger codes 0.01 %)
or more noticed it. If it happens more rarely, an `exact` answer for a very small code can be wrong: with 0.02 % and a limit of 2 s, 7 of 88
runs did not notice it, and their answers are up to 4 times too low. With the usual 60 s all 27 runs did.

## Is it right?

`benchmark/auto_calibration.py` draws random problems with known answers: repetition and surface codes with five kinds of noise, a
torus, the Steane code, majority votes, random error models, rare bursts, exclusive errors, erasures, random measurements,
post-selection; PyMatching, also with correlations, BP+OSD, a perfect and a random decoder; LERs from 1e-13 to 1; 0.5, 1 or 2 s of
time; one or two noise scales. In a third of the problems, every place in the circuit has an error rate of its own. The exact method is
switched off in the front door, and is the referee. z is (answer − exact value) / standard error.

1200 answers (3 of them say only what the rate is probably below), 0 exceptions, exact values from 1.1e-13 to 1
time over the limit: at most 0.18 s, and more than 0.2 s in 0.0% of the runs

| chosen method | answers | interval contains the exact value | mean of z | standard deviation of z | false alarms |
|---|---|---|---|---|---|
| all | 1200 | 97.1% | +0.00 ± 0.02 | 0.86 | 2 |
| ladder | 9 | 100.0% | +0.10 ± 0.18 | 0.70 | 0 |
| min_weight | 74 | 89.8% | +0.21 ± 0.11 | 1.10 | 0 |
| monte_carlo | 567 | 97.0% | +0.01 ± 0.03 | 0.92 | 0 |
| stratified | 550 | 98.1% | -0.03 ± 0.03 | 0.77 | 2 |

The 74 answers of `min_weight` look worse than they are. We gave the same problems other random numbers, and of these 675 answers 96.0 % contain
the exact value (mean of z +0.01 ± 0.04, standard deviation 0.96).

## Is it a good choice?

`benchmark/auto_regret.py` runs every method alone, and `logical_error_rate`, for 10 s of CPU time each. The numbers are relative
standard errors, medians of up to three runs for the automatic answer and the best method; "-" is a method that refused or found nothing.
*Regret* is the error of the automatic answer divided by that of the best method alone, *deciding* the share of the time for the pilots.
"Uniform" is the noise of Stim's generator with its four rates equal to p.

| problem | LER | monte_carlo | stratified | ladder | min_weight | splitting | importance | automatic | chosen | regret | deciding |
|---|---|---|---|---|---|---|---|---|---|---|---|
| surface 3, uniform, 0.001 | 7.70e-04 | 0.31 % | 0.00022 % | 0.017 % | 0.00022 % | 0.43 % | 0.2 % | 0 % | exact | 0.00 | 0 % |
| surface 5, uniform, 0.01 | 8.38e-02 | 0.27 % | 0.27 % | 0.26 % | 0.21 % | 0.29 % | 0.29 % | 0.24 % | ladder, min_weight | 1.17 | 22 % |
| surface 5, uniform, 0.003 | 3.33e-03 | 0.66 % | 0.48 % | 0.53 % | 0.11 % | 1.3 % | 0.74 % | 0.13 % | min_weight | 1.16 | 22 % |
| surface 5, uniform, 0.001 | 1.32e-04 | 1.9 % | 0.65 % | 0.68 % | 0.051 % | 1.7 % | 1.3 % | 0.06 % | min_weight | 1.18 | 23 % |
| surface 5, uniform, 0.0001 | 1.36e-07 | 21 % | 0.79 % | 0.9 % | 0.0059 % | 2.4 % | 2.3 % | 0.0073 % | min_weight | 1.24 | 27 % |
| surface 5, SI1000, 0.001 | 5.27e-04 | 1.3 % | 0.75 % | 0.73 % | 0.12 % | 2.2 % | 1.2 % | 0.14 % | min_weight | 1.12 | 22 % |
| surface 7, SD6, 0.003 | 7.07e-03 | 0.99 % | 0.99 % | 1.1 % | 0.33 % | 3.3 % | 1.5 % | 0.39 % | min_weight | 1.18 | 23 % |
| surface 7, SD6, 0.001 | 9.74e-05 | 4.7 % | 3.3 % | 2.3 % | 0.19 % | 4.6 % | 13 % | 0.23 % | min_weight | 1.20 | 28 % |
| surface 7, uniform, 0.001 | 1.77e-05 | 9.3 % | 4.4 % | 2.6 % | 0.17 % | 5.6 % | 37 % | 0.2 % | min_weight | 1.22 | 27 % |
| surface 7, uniform, 0.0001 | 1.74e-09 | - | 6.7 % | 2.9 % | 0.13 % | 8.4 % | - | 0.15 % | min_weight | 1.21 | 28 % |
| surface 9, SI1000, 0.003 | 4.57e-03 | 2.2 % | 2.3 % | 3.3 % | 0.91 % | 9.1 % | 6.7 % | 0.99 % | min_weight | 1.09 | 19 % |
| surface 9, SI1000, 0.001 | 1.57e-05 | 18 % | 18 % | 8.3 % | 0.41 % | 23 % | - | 0.5 % | min_weight | 1.23 | 25 % |
| surface 9, uniform, 0.01 | 1.24e-01 | 0.64 % | 0.7 % | 0.86 % | 0.74 % | 0.81 % | 0.96 % | 0.72 % | monte_carlo | 1.12 | 18 % |
| surface 9, uniform, 0.001 | 2.08e-06 | 35 % | 31 % | 7.3 % | 0.3 % | 21 % | - | 0.42 % | min_weight | 1.40 | 43 % |
| surface 11, SD6, 0.003 | 2.15e-03 | 3.9 % | 4.3 % | 5.6 % | 1.6 % | 27 % | - | 1.9 % | min_weight | 1.21 | 29 % |
| surface 11, SD6, 0.001 | 2.61e-06 | 66 % | 58 % | 15 % | 0.63 % | 66 % | - | 0.79 % | min_weight | 1.26 | 32 % |
| surface 13, uniform, 0.003 | 7.59e-05 | 23 % | 26 % | 21 % | 1.7 % | - | - | 2.4 % | min_weight | 1.39 | 35 % |
| surface 13, uniform, 0.001 | 2.33e-08 | - | - | 26 % | 0.72 % | - | - | 0.99 % | min_weight | 1.39 | 33 % |
| repetition 9, uniform, 0.01 | 5.54e-05 | 6.9 % | 4.6 % | 3.3 % | 0.35 % | 7.5 % | 18 % | 0.44 % | min_weight | 1.26 | 27 % |
| repetition 9, uniform, 0.001 | 3.91e-10 | - | 17 % | 5.9 % | 0.16 % | 9.9 % | - | 0.21 % | min_weight | 1.26 | 27 % |
| color 5, uniform, 0.003 | 1.01e-02 | 1.4 % | 1.4 % | 1.4 % | - | 3.7 % | 2.9 % | 2.1 % | ladder, monte_carlo | 1.53 | 21 % |
| color 5, uniform, 0.001 | 6.47e-04 | 2.4 % | 1.9 % | 2.4 % | - | 5.2 % | 5.7 % | 2.5 % | stratified | 1.30 | 32 % |
| surface 17, uniform, 0.003 | 9.16e-06 | 88 % | - | - | 5 % | - | - | 7.2 % | min_weight | 1.43 | 49 % |
| surface 17, uniform, 0.001 | 2.26e-10 | - | - | - | 1.6 % | - | - | 2.1 % | min_weight | 1.31 | 47 % |
| surface 17, SD6, 0.001 | 8.08e-09 | - | - | - | 2 % | - | - | 2.7 % | min_weight | 1.37 | 48 % |
| surface 17, SI1000, 0.001 | 7.21e-09 | - | - | - | 3.1 % | - | - | 3.8 % | min_weight | 1.23 | 53 % |
| toric 6, uniform, 0.003 | 1.09e-03 | 2.4 % | 2.4 % | 2.8 % | 1.5 % | 7 % | 11 % | 2.1 % | min_weight | 1.37 | 49 % |
| toric 8, SD6, 0.001 | 1.19e-06 | 55 % | 54 % | 19 % | 3.5 % | 72 % | - | 4.9 % | ladder, min_weight | 1.39 | 14 % |
| [[72,12,6]], uniform, 0.003 | 7.39e-03 | 1.8 % | 2.1 % | 3.3 % | - | 9.5 % | 5.9 % | 1.8 % | monte_carlo | 1.01 | 4.4 % |
| [[72,12,6]], SD6, 0.003 | 1.26e-02 | 1.6 % | 1.8 % | 2.6 % | - | 8.1 % | 5.2 % | 1.7 % | monte_carlo | 1.03 | 5.1 % |
| [[72,12,6]], SI1000, 0.003 | 3.38e-02 | 1.3 % | 1.6 % | 1.9 % | - | 4.1 % | 3.5 % | 1.4 % | monte_carlo | 1.05 | 5 % |
| [[72,12,6]], uniform, 0.001 | 1.26e-04 | 7 % | 7.2 % | 10 % | - | 39 % | - | 7.7 % | monte_carlo | 1.10 | 18 % |
| [[72,12,6]], SD6, 0.001 | 1.98e-04 | 5.6 % | 5.3 % | 9.1 % | - | 26 % | - | 6.3 % | monte_carlo | 1.19 | 19 % |
| [[72,12,6]], SI1000, 0.001 | 5.32e-04 | 4.3 % | 5 % | 6.6 % | - | 20 % | - | 4.8 % | monte_carlo | 1.12 | 17 % |
| [[144,12,12]], uniform, 0.003 | 1.61e-04 | 55 % | 110 % | - | - | - | - | 66 % | monte_carlo | 1.20 | 12 % |
| [[144,12,12]], SD6, 0.003 | 3.66e-04 | 40 % | 60 % | - | - | - | - | 48 % | monte_carlo | 1.21 | 6.9 % |
| [[144,12,12]], SI1000, 0.003 | 1.86e-03 | 22 % | - | - | - | - | - | 25 % | monte_carlo | 1.12 | 14 % |
| surface 7, SD6, 0.002, correlated matching | 7.12e-04 | 5.9 % | 5.6 % | 7.2 % | - | 25 % | - | 6.2 % | monte_carlo | 1.11 | 20 % |
| surface 7, erasure, 0.02 | 4.96e-04 | 9 % | 10 % | 13 % | - | 45 % | - | 10 % | monte_carlo | 1.14 | 20 % |
| surface 7, crosstalk, 0.001 | 2.60e-05 | 8.6 % | 5.2 % | 7.3 % | - | 11 % | 50 % | 6.8 % | stratified, ladder | 1.31 | 25 % |
| surface 7, leakage, 0.001 | 1.91e-04 | 3.9 % | 3.7 % | 5.8 % | - | 18 % | - | 4.3 % | monte_carlo | 1.18 | 14 % |
| surface 5, uniform, 0.001, burst 1e-06 | 1.33e-04 | 1.9 % | 0.78 % | 0.88 % | 0.11 % | 2.2 % | 1.6 % | 0.13 % | min_weight | 1.19 | 21 % |
| surface 5, uniform, 0.003, post-selected | 1.66e-03 | 0.88 % | 0.53 % | 1.2 % | 0.27 % | 3.2 % | - | 0.31 % | min_weight | 1.13 | 22 % |
| surface 7 and 5, uniform, 0.001 | 1.50e-04 | 3.6 % | 2.8 % | 2.1 % | 0.12 % | 5.5 % | 9.4 % | 0.15 % | min_weight | 1.24 | 27 % |
| factory of T states, 0.001 | 3.51e-08 | 55 % | 2 % | 106 % | - | 1.3 % | 98 % | 4 % | stratified | 3.04 | 37 % |

regret: largest 3.04, geometric mean 1.24, over 45 problems
z of 126 automatic answers: mean +0.01 ± 0.08, standard deviation 0.86, between -1.96 and 1.96 in 98%
error of the main run / error that the pilots promised: median 0.95, from 0.08 to 1.80, between 1/1.3 and 1.3 in 79% of 126 runs
late by more than 10 % and 2 s: only `splitting` alone, at distance 17 (13 to 22 s instead of 10)

Eight of the 132 single runs with an error bar have a regret above 1.5:

* The three for the factory. `splitting` has the smaller error there, but it warns that failures which it has not met could add 1.9e-7, five
  times the LER, and that this is not in its interval. The interval of `stratified` allows for all of them, and this is worth more than a
  factor of 3 in the error.
* One of 6.5 for the toric code of distance 8. After a pilot of a second `min_weight` had no prediction yet, and `ladder` was chosen. With 60 s this
  does not happen.
* The other four have 1.5 to 1.9, by chance.

From distance 9 on, the pilots take up to half of these 10 s, because `min_weight` first needs its tables and `ladder` its shortest useful
run. With 60 s they took 25 to 40 % at the distances 9, 13 and 17, and the regret was 1.2 to 1.3.

Codes up to distance 31, and what a minute gives for them, are in [scale.md](scale.md).

## Can it be fooled?

`benchmark/auto_failure_modes.py` has circuits that are made to fool one method (three answers for each, with 5 s of CPU time).

| Problem | Exact LER | Automatic answers / exact | Alone |
|---|---|---|---|
| repetition code 9 with one more fault, of probability 1e-9, that flips all its qubits | 1.04e-9 | 1.000 | Monte Carlo sees nothing |
| two majority votes: at more noise the long one fails, at the target the short one | 2.74e-8 | 1.000 | Monte Carlo sees nothing |
| a decoder that fails for one syndrome, that of a single fault | 1.93e-4 | 1.000 | `ladder` refuses |
| the same for the syndrome of two faults | 3.72e-8 | 1.000 | `ladder` refuses |
| the same for three faults, but with any other fault next to them the decoder is right | 2.50e-9 | 0.982, 0.982, 0.982 | `ladder` can miss it |
| repetition code 5, matching that gives up in 2 % of the cases, at random, and predicts no flip | 8.83e-5 | 1.007, 1.014, 0.994 | all but Monte Carlo refuse |
| 45 rows of nine bits: five flipped bits of a row are a failure, and so are two special bits, which flip 20 times more rarely | 2.51e-9 | 1.000, 0.994, 0.998, with a `high` of 400 to 800, because another such pair could have been missed | all but `stratified` refuse or see nothing |
| surface code 3, all detectors post-selected | 3.03e-6 | 1.005, 0.999, 1.001 | `importance` refuses |
| surface code 7, a decoder that fails for one pair of faults among 15 million | 2.74e-9 | 0.63, 0.61, 0.71, with a warning | none finds it |

The last line shows the limit: a failure that nothing has seen cannot be in the value. For PyMatching a search of its graph shows that few faults
cannot fail, for your own decoder nothing does. So a warning says how much such failures could add: here up to 6e-8, or 20 times the
exact value. All other intervals contain the exact value.

The fit of an S-curve (`method="ansatz"`) is never chosen, because it assumes a form for the failure rates: for the two majority votes it
gives 0.030 of the exact value, and says that the curve does not describe the data.
