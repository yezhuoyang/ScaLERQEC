# Rare events

Plain Monte Carlo has to see about 100 failures for an error of 10 %. At a logical error rate (LER) of 1e-9 this takes
1e11 shots. The methods of `scalerqec.rare` need 1e5 to 1e7, however small the LER is. They go very different ways, so
they can check each other. This is the idea of "Fail fast" [1], and three of the methods come from there.

If you want one number and no choices, use `scalerqec.logical_error_rate`, described in [automatic.md](automatic.md). It
picks from the methods below. Which codes and noise models are within reach, up to distance 31 and for qLDPC codes:
[scale.md](scale.md). Circuits with leakage or T gates: [leakage.md](leakage.md).

## A first example

```python
import stim
from scalerqec import rare

p = 1e-3
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=5, rounds=5, after_clifford_depolarization=p,
    before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p,
)
experiment = rare.Experiment(circuit)  # decoder: PyMatching if it suits the circuit, otherwise BP+OSD
result = rare.ladder(experiment, seconds=10)
print(result)
print(result.at(0.1))  # a tenth of the noise, from the same samples
```

```text
ladder: LER = 1.313e-04, 95 % interval [1.30e-04, 1.33e-04], 2205735 decodes, 10.0 s
ladder: LER = 1.346e-07, 95 % interval [1.32e-07, 1.37e-07], 2205735 decodes, 10.0 s
```

All these numbers are measured, and one method can be wrong. `cross_check` runs several and compares them pair by pair:

```python
report = rare.cross_check(experiment, seconds=60, scales=(1, 0.1))
print(report)
```

```text
noise scale 1
  method              LER   95 % interval              error    decodes  seconds
  ladder        1.323e-04   [1.307e-04, 1.340e-04]     0.6 %    2429680     10.0
  min_weight    1.321e-04   [1.319e-04, 1.322e-04]     0.1 %     962307     10.0
  splitting     1.264e-04   [1.222e-04, 1.334e-04]     1.6 %    1630374      9.5
  importance    1.299e-04   [1.262e-04, 1.339e-04]     1.5 %    2095267     10.0
  stratified    1.308e-04   [1.290e-04, 1.325e-04]     0.7 %    3034352     10.0
  monte_carlo   1.299e-04   [1.251e-04, 1.348e-04]     1.9 %    8843858     10.0
  z: row - column      ladder  min_weight   splitting  importance  stratified
  min_weight             -0.2
  splitting              -1.6        -1.6
  importance             -1.1        -1.1        +0.9
  stratified             -1.2        -1.4        +1.2        +0.4
  monte_carlo            -0.9        -0.9        +0.8        -0.0        -0.3
noise scale 0.1
  method              LER   95 % interval              error    decodes  seconds
  ladder        1.363e-07   [1.342e-07, 1.387e-07]     0.8 %    2429680     10.0
  min_weight    1.360e-07   [1.359e-07, 1.360e-07]     0.0 %     962307     10.0
  splitting     1.303e-07   [1.254e-07, 1.383e-07]     1.8 %    1630374      9.5
  importance    1.327e-07   [1.270e-07, 1.389e-07]     2.2 %    2095267     10.0
  stratified    1.347e-07   [1.324e-07, 1.371e-07]     0.9 %    3034352     10.0
  z: row - column      ladder  min_weight   splitting  importance
  min_weight             -0.3
  splitting              -1.4        -1.4
  importance             -1.1        -1.0        +0.5
  stratified             -1.0        -1.0        +1.1        +0.6
16 comparisons of f(n) = P(failure | n fault events): largest |z| 2.0 (ladder and stratified, f(7))
no result from exact: 73 detectors and observables are too many for the exact method (limit 22)
All methods use the same fault table and the same decoder: an error there would go unnoticed.
verdict: consistent: the largest |z| of 41 is 2.0 (ladder and stratified, f(7)); 3.7 would be too much. At scale 0.1 the sharpest test, ladder against min_weight, would not have shown a difference below 1.8 %
```

How to read this is explained [below](#reading-a-report).

## What is computed

A shot is a list of independent fault events. Their number n is a Poisson variable with mean Λ, the sum of all fault
rates (`experiment.total_rate`), and each event is fault c with probability rate(c)/Λ. This describes every noise model of
Stim exactly, also correlated and exclusive faults. In a program with decisions, a fault is a place on the path of the shot
([dynamic.md](dynamic.md#why-the-methods-for-rare-failures-stay-right)). Hence

    LER = Σ Pois(n; Λ) f(n),        f(n) = P(the decoder fails | n fault events).

f(n) is the *failure spectrum*. If all rates are multiplied by the same factor s, the *noise scale*, f(n) stays the same and
only the Poisson weights change. So one measurement of f(n) gives the LER at all smaller noise strengths: `result.at(s)`.
Two things to know about this:

* **The decoder stays the one that was built for scale 1.** This can matter at very low noise. The bundled circuit
  `surface7` with p = 1e-3 has the LER 1.43e-12 at a hundredth of the noise. With a decoder for p = 1e-5 it has 8.5e-13
  ([why](#the-smallest-failing-sets)). If you want the second number, build the circuit with this p: the methods work at
  any noise.
* Scaling all rates is not quite the same as scaling p. A fault of probability q has the rate −½ ln(1 − 2q), and a
  channel that contains several faults mixes them in second order. Example: a surface code [[13,1,3]] with p = 0.001 has
  the LER 4.4368e-4. A tenth of the rates gives 4.5138e-6, and p = 0.0001 gives 4.5078e-6.

A shot fails if any observable is predicted wrongly. With `rare.Experiment(circuit, postselect=[...])`, shots in which one
of these detectors fires are discarded, and the LER is that of the other shots. The list can also name observables, such as
`"L2"`: a shot is discarded if this logical outcome is wrong after the correction, and only the other observables can fail.
It can also contain tags such as `"flag"` and conditions, that is, functions of all detection events or of how sure the decoder is ([schemes.md](schemes.md#post-selection)).
`result.kept` is the share of the shots that are kept, with a 95 % interval, and `result.at(s).kept` the same at another noise scale. Every method but `ansatz` allows for all of this.
Faults that neither the decoder nor an
observable can see are left out from the beginning. (Matching does not use the X checks of a Z memory, for example.)

## The methods

All take `(experiment, *, shots, seconds, rel_err, scales, seed)`, stop at the first limit that is reached, and return an
`Estimate`. `rel_err=0.05` means: until the standard error is 5 %. Exceptions: `exact(experiment)` needs no limits, and with
`seconds` it raises an error as soon as it knows that it takes longer,
`monte_carlo` has `failures` in place of `rel_err` and `scales`, and `ansatz` has no `rel_err`. `ladder` also takes
`rough=(5,)`: noise scales for which a rough value is enough. They cost hardly any time and are meant for a comparison
with `monte_carlo` at a noise where failures are frequent.

| Method | How it works | What it assumes | Good for |
|---|---|---|---|
| `exact` | adds up all outcomes | at most 22 detectors and observables. If every detector discards the shot, only those count that are open at the same time, up to 30 (8 GB of memory). `logical_error_rate` goes up to 28 by itself (2 GB) | small codes, factories, cultivation with S gates, and as a referee |
| `sectors` | adds up all faults of one kind, and the likely sets of the other kind, with exact simulations of the T gates | T gates, and every detector discards the shot. Tested for the circuit at hand | [cultivation](cultivation.md) and small factories with real T gates |
| `monte_carlo` | ordinary shots | nothing | LER above about 1e-6 |
| `stratified` | measures f(n) directly, with most shots where they matter most | nothing. Strata without a failure make the interval wider | codes of small distance, any decoder |
| `ladder` | takes failing lists of many faults and deletes one fault after the other | from each failing list, some further fault leads to another failing list. Tested | rare failures with any decoder |
| `min_weight` | finds the smallest failing sets, and builds shots around chains of faults that can fool matching | minimum-weight matching. With another decoder it only tries sets of faults one by one, and strata without a failure make the interval wider | codes that PyMatching decodes, also large ones. The most precise method there |
| `splitting` | follows failing lists of faults from strong noise, where they are frequent, down to weak noise [1, section 5; 2] | nothing. Kinds of failure that are rare at strong noise make the interval wider | an independent check, with any decoder |
| `importance` | learns which faults cause failures, and draws them more often | no kind of failure escaped the learning | few faults that cause most failures |
| `ansatz` | fits the S-curve of `Scaler` where failures are frequent, and extrapolates | that f(n) has this form | a first idea |

**`exact`** has two ways. With up to 22 detectors and observables, it knows the probability of every pattern of them, and decodes each. If every detector discards the shot, no decoder is needed, and only
the faults that leave all detectors quiet count. They are added up detector by detector. A detector is *open* from the first fault that flips it to the last one, and the work is 2^(open detectors), however many there are
in all. The method looks for the best order, and for products of detectors that are open for a shorter time. So a cultivation circuit with 143 detectors and error rates of 1e-11 takes half a minute.

**`sectors`** does this with T gates. A T gate turns an X error into a superposition of X and Y, so a shot with a few faults can take very many courses. But in the usual codes only X-like faults do this, and few sets
of them leave the detectors of their own kind quiet. The likely sets are found and added up, and the others are drawn with their true probabilities. For each set, all other faults and all courses of the
shot are an exact sum, whose parts come from a simulation of the true circuit. That the faults fall into two such kinds is not proved for every circuit. So the method first compares 200 random sets of
faults with a direct simulation. The products of faults that seem to do nothing at all are part of this test. If one of the sets differs, the method
goes on without such products, which takes longer, and if one still differs, it refuses the circuit. In a comparison with density matrices, 4300 random
circuits of up to 5 qubits were right and 110 were refused.

**`stratified`** is the original idea of ScaLER without its extrapolation. f(1), f(2), ... are computed exactly by
trying all faults as long as there are few enough sets, and strata that matching always corrects are zero, as a search of its graph shows. The rest is
sampled. If f(4) decides the LER and is 1e-7, no failure will be seen there. Then `high` says how large the LER could
still be, and the estimate itself is too low. `ladder` does not have this problem.

**`ladder`** starts with lists of so many events that about 1.5 % of them fail. It deletes a random event of each, keeps
the lists that still fail, gives each of them a weight, and draws the next generation with these weights. The weight is the
number of random events that have to be tried until one can be added to the list without repairing the failure. With this
choice the average weight is f(n−1)/f(n) *exactly*, for any number of lists and however similar they are. (Long lists lose
several events at once: at most a seventh of them, and only so many that a fifth of the lists still fail afterwards. A
short pilot run finds out how many that is. The weight is then the number of tries to put as many back.) The lists live on
islands that know nothing of each other, 16 or more, and the differences between the islands give the error. Even longer
lists are simply sampled. This method is not in [1].

An island needs enough lists. A few paths often carry nearly the whole LER, and islands that are too small miss them: then
the result is too low, and the islands agree with each other, so the error looks small, too. The more steps the way down
has, the more lists it takes. A run that cannot afford them is refused, and the message says how much time it needs. On one
thread of our laptop that is about 2 s for a surface code of distance 9, 15 s for 13, 1 minute for 17 and 4 minutes for 21.
Repetition codes need more time than surface codes with a similar number of detectors, because few of their failing lists
survive a deletion: with 5 rounds and p = 0.01, about 1.5 minutes for distance 39 and 4 minutes for 51.

If the islands differ so much that only one of them, or none, should carry half of the result, a warning says that the value
is more likely too low than too high. That happens mostly at a tenth of the noise or less. We compared `ladder` with exact
values and with `min_weight`, for repetition codes up to distance 51 and surface codes up to 17. The shortest runs that are
accepted for a repetition code of distance 31 contained the exact value in their 95 % intervals 58 times out of 60, and at a
tenth of the noise 27 times out of 30. At distance 51 even 7 minutes tell only the order of magnitude: the interval spans a factor of
about 100.

**`min_weight`** knows which faults can fool matching. If matching fails, faults and correction together form a closed walk through the
decoding graph that crosses the observable an odd number of times, and on this walk the correction weighs no more than
the faults. Such a walk is a *chain*. A shortest-path search finds the smallest number of faults for which there is one:
fewer never fail, if the decoder returns a lightest correction. For more faults, the method draws random chains, puts ordinary random faults around them, and asks the
decoder. It looks for the shortest chains in every shot that fails, and their number gives the exact weight of the shot.
Short pilot runs decide how many shots there are for every number of faults and every length of the chain.

Long chains need large tables, and most shots around them are in vain. So chains have at most twelve faults more than the
shortest one, often fewer, and failures that contain only longer chains are left to ordinary shots. If these are too few
to meet any, the error allows for as many as the numbers for the shorter chains let expect. A circuit can also have parts
of very different size or noise, such as two surface codes, one small and quiet, the other large and loud. There chains of
every length matter, and a few of the random chains can carry the result. The method looks at the largest weights: how
fast they fall tells how large the next one may be. `high` allows for that, and a warning says so if it may be
much. In the runs
[below](#codes-of-realistic-size) its error was 20 to 130 times smaller than that of `ladder` after the same time.

**`splitting`** starts with failing shots at strong noise and lowers the noise in small steps. At each step every list of
faults gets a weight, the ratio of its probabilities after and before. Lists with large weights are copied, others
disappear, and random changes that keep the failure (a Markov chain) make the copies different. The product of the average
weights is an unbiased estimate of the ratio of the failure rates, for any number of lists [2]. Independent families of
lists, usually 16 or more and never fewer than 8, give the error. Like the islands of `ladder` they must be large enough,
or the run is refused. In [1],
Markov chains at fixed noise strengths do this work. We tried them first. But they need longer and longer to forget where
they started: with 45 seconds for a surface code of distance 7, the LER at a hundredth of the noise was 21 to 53 % too low
in six runs, and three of the six intervals missed the truth.

If some faults are much more frequent than others, for example the errors of the checks, two things change. At the strong
noise no fault has a rate above two: a fault that happens five times says no more than one that happens once or not at all.
And every random change takes faults of one class only, that is, of similar rates. The classes take turns, and each has the
size of change that suits it. With one size for all, either the frequent faults or the rare ones would stay as they are.

**`importance`** is not better than `stratified` for a code whose faults are all alike. A kind of failure that did not
occur while it learned is hardly ever drawn with the learned rates. So a part of the shots keeps the original rates, at
several strengths of the noise, and `high` allows for every kind that these shots would not have shown. If a shot
of the circuit has many faults, it can be thousands of times the estimate. A warning says so.

**`ansatz`** is an extrapolation. See [below](#extrapolations).

## The smallest failing sets

```python
result = rare.min_weight(experiment, seconds=10)
print(result)
print(result.details)
```

```text
min_weight: LER = 1.321e-04, 95 % interval [1.319e-04, 1.322e-04], 924763 decodes, 10.0 s
{'onset': 3, 'never fail below': 3, 'failing sets': 27136, 'failing sets error': 0.0, 'leading term': 0.00013636793887641103, 'proven': 3}
```

* `onset`: the smallest number of faults for which a failure was found.
* `never fail below`: fewer faults than this never fail, if the decoder returns a lightest correction. This is found by a search over all sets of faults, and not proved in Lean. (`proven` is the older name.)
* `failing sets`: how many sets of `onset` faults fail (faults that flip the same detectors count as one), and `failing sets
  error`: the relative standard error of this number, 0 if they were counted one by one.
* `leading term`: A, where A·s^onset is the LER in the limit of weak noise, with the same decoder.

**The onset can be smaller than half the distance.** Matching compares sums of weights, not numbers of faults, so a few
rare faults can outweigh more of the common ones. The circuit above with distance 7 has 4 failing sets of 3 faults.
`surface7` has 1,804 of them. They hardly matter at p = 1e-3, but cause 36 % of the LER at a hundredth of the noise. A
decoder that was built for this noise corrects them.

## Error bars, warnings, refusals

* `low` and `high` are a measured 95 % interval, and no proved bounds. It contains the statistical error and what may have been
  missed: strata without a failure make it wider.
* `std_err` and `rel_err` allow for one failure more than was seen (`ladder`: for one more island). For a well measured
  result this changes nothing. **But at very low noise a few dangerous sets of faults can cause much of the LER.** Example:
  for the bundled surface code of distance 7 with SI1000 noise these are 1,173 sets of three faults, and the LER at a
  hundredth of the noise is 1.47e-12. `min_weight` counts such sets one by one and gets it within 0.3 %. Four runs of
  `splitting` (45 seconds each), which has to meet them by chance, gave 1.32e-12 [1.05e-12, 1.69e-12], 1.72e-12 [1.31e-12,
  2.24e-12], 2.02e-12 [1.40e-12, 2.87e-12] and 1.49e-12 [1.07e-12, 2.08e-12].
* A circuit with coin tosses (random detectors, or noise of probability 1/2) could fail without any fault. With up to 12
  coins that matter, all their results are tried. With more, `stratified` and `ladder` know only from samples that there is
  no such failure. At low noise their `high` and their standard errors can then be far above the LER.
* `warnings` is a list of sentences, and `print(result)` shows them. They are about all noise scales that were asked for.
  `result.at(s)` has those for the scale s: the weaker the noise, the more failures of few faults matter.
* If a method cannot give a result that it can stand behind, it raises a `ValueError` that says why and what to use instead:
  too little time or too few shots (the exception then has an attribute `seconds` or `shots`: what is needed), too few
  failures, or a decoder without matching for `min_weight`.

What can still go wrong, and how you notice:

| Method | A result can be wrong if | How you notice |
|---|---|---|
| `stratified`, and `min_weight` with a decoder other than matching | failures begin with so few faults that no shot showed one | the interval reaches far up, and a warning says that kinds of failure that were not met may decide |
| `ladder` | some failing lists cannot be reached from longer ones | refused if this is so for a tenth of the first lists, see below |
| `ladder`, `splitting`, `importance` | a small set of faults fails that no list met | see [below](#failures-that-nobody-met): the interval allows for it, or a warning says how much it could add |
| `min_weight` | the decoder is not the minimum-weight matching that it is taken for | a warning if a failing shot contains no chain |
| `min_weight` | a few random chains carry the result, and larger ones were missed | a warning; `high` allows for them |
| `importance` | a kind of failure did not occur while the rates were learned | refused if few failures carry the result; else only by comparison |
| `ansatz` | f(n) has another form where nothing was measured | only by comparison. The warning says how much is extrapolated, and at which numbers of faults nobody looked for failures |
| all | the fault table or the decoder is wrong | comparison with `monte_carlo` or with another simulator |

`ladder` tests its assumption at the start, with up to 100 lists, and at the end: it compares its f(n) with everything
that is known exactly, and with a few direct samples in every stratum. With *random decoders*, for which failures and
corrections have no structure at all, it refused 40 of 400 random circuits, and 95 % of its other intervals contained the
exact value. But no test can find single exceptions. If your own decoder is wrong about one pattern of faults only as long
as no other fault comes along (a table with one wrong entry), then no longer list leads there, and `ladder`, `splitting`
and `importance` do not notice it. Only `exact` and `stratified` can tell how much such patterns add.

All methods need a decoder that gives the same answer whenever it sees the same detectors, because equal shots are decoded
only once. A decoder with a time limit or with random choices is not like that. A part of the shots is therefore decoded
twice, and if the answers differ, the run ends with `scalerqec.decoding.Guesses`. For such a decoder only plain Monte Carlo
is right, and `logical_error_rate` then uses it.

With a post-selection, more noise does not always mean more failures, because fewer shots are kept. An example is a
factory for T states: at most 1 of 32 random shots is kept and wrong. One more fault nearly always makes a detector fire, so
from a kept failure there is hardly a way to another one. `ladder` therefore follows all lists that the decoder gets wrong,
kept or not, and counts at every length how many of them are kept. `splitting` begins with all of them, too, and lets the
discarded ones die out while the noise becomes weaker. `importance` starts at the noise at which kept failures are most
frequent.

### Failures that nobody met

At weak noise the smallest failing sets decide. A method that starts with many faults has to meet them there, hidden among
others. Suppose that a decoder reads 25 bits and fails if 13 or more of them are flipped, or if seven certain ones are. Of
the lists with 13 faults only one in 280 contains these seven, so a short run may not meet them at all, although nothing
else matters at weak noise. What the methods do about this:

* Faults that are much rarer than the others are never left to chance. They get [shots of their own](#faults-that-are-much-rarer-than-the-others).
* f(1), f(2), ... are computed exactly as long as there are few enough sets, and for matching a search says how many
  faults are needed at least. So for codes that PyMatching decodes the question is usually settled.
* Otherwise the interval allows for one more list of a kind that was not met, if this kind needs *as many faults as the
  smallest failure that was met*, or more. To find small ones, `ladder` and `splitting` also take their last lists apart:
  they remove one fault after the other as long as the rest still fails.
* Random samples cannot exclude that something fails with *fewer* faults than everything that was met. `result.possible` is
  what such failures could add, with 95 % confidence. If it is less than a tenth of the LER, `high` contains it. Otherwise
  it does not, because `high` would often be 10 to 10,000 times the LER, though most codes have no such failures. Then a
  warning tells the number: "nothing excludes failures with fewer faults than those that were met (5 or more): at noise
  scale 0.1 they could add up to 2.0e-12, which is not in the interval".
* `importance` learns from few failures at one strong noise. Its interval allows for all kinds, also with fewer faults, so
  it can be very wide.

What to do about such a warning: more shots make the number smaller, and `cross_check` lets methods that start in different
ways look for the same failures. But `ladder`, `splitting` and `importance` all begin with failures at stronger noise. They can
all miss a kind that is hidden there by a more frequent one.

## Reading a report

`cross_check` gives every method an equal share of the time and its own random numbers. It then compares all pairs, at all
scales, and also the single f(n) where two methods have measured them. z is the difference of the logarithms divided by its
error, which is taken from those sides of the two intervals that face each other.

* The verdict is "consistent" if no |z| is above a limit that correct methods exceed in only 1 % of all reports. The limit
  grows with the number of pairs, from 3.3 for 10 to 3.9 for 100.
* "Consistent" can also mean that the errors are too large to see anything. The verdict therefore says which difference the
  best pair would have shown.
* "Consistent" does not mean that nothing is missing. If no method can exclude failures with fewer faults than those that
  were met, the verdict says how much they could add.
* If methods disagree, do not take the average. If one method disagrees and all others agree, the verdict names it. The
  usual reason is a kind of failure that `importance` or `splitting` missed. The warnings and the wider intervals tell more.
* `ladder`, `min_weight` and `stratified` take the lowest f(n) from the same enumeration. For small codes at low noise
  this can be most of the LER. The report says so. `splitting` and `importance` do not use it.
* All methods use the same fault table and the same decoder. For a check of these, compare with `monte_carlo` at a noise
  that is strong enough, or with Stim's own sampler.

## Faults that are much rarer than the others

A burst that flips a whole row of qubits with probability 1e-9 is a logical error by itself. It decides the LER as soon as
that is below 1e-9, and random samples do not contain it. Methods that learn from samples would not even notice that
something is missing.

Therefore faults with a rate below 30 % of the typical one are sorted into classes of similar rates, and shots with no,
with one and with two of them are studied separately (`rare/classes.py`). You will find them in
`result.details["parts"]`. The typical rate is the average rate of the fault that a random event is. If all faults that are at
most as frequent make up 1 % of the noise or more, they get no special treatment, because then every method sees enough
of them. So for the usual circuits with uniform noise, SD6 or SI1000 nothing changes.

`ladder` and `splitting` also find out whether failures need such faults, by counting their failing lists that have
none. Crosstalk that is 40 times rarer than the other errors only helps a surface code to fail, and nothing changes. But
if data errors are 100 times rarer than wrong checks, every failure needs several of them, and the lists hardly find new
combinations. Then `high` allows for those that no list met.

Example: a surface code of distance 9 with two rounds, p = 1e-3 and 63 additional bursts, each of which flips three
neighbouring data qubits with probability 1e-5. At a hundredth of the noise most failures come from two bursts:

| | LER at a hundredth of the noise | 95 % interval |
|---|---|---|
| `min_weight` | 8.950e-12 | [8.94e-12, 8.96e-12] |
| `ladder` | 8.92e-12 | [8.79e-12, 1.21e-11] |
| `stratified` | 9.05e-12 | [8.82e-12, 9.64e-12] |
| `splitting` | 9.11e-12 | [8.43e-12, 1.43e-11] |
| `splitting` without the classes, first of five runs | 1.02e-11 | [1e-49, 2.0e-10] |
| `splitting` without the classes, third run | 4.1e-12 | [2.6e-12, 1.0e-10] |

These runs took 40 seconds each, and `splitting` had 200,000 lists. One limit remains: failures that need three such faults
at once can be missed. Their probability is below (total rate of the rare faults)³/6, and there is a warning if this is not
negligible.

## Do the error bars mean what they say?

`benchmark/rare_calibration.py` runs every method 100 times with different seeds on small circuits, for which `exact`
gives the true LER. The table shows the average estimate divided by the true value, with its standard error, and in
brackets the percentage of the 95 % intervals that contain the true value. "chains" is `min_weight` without the strata
that it can count exactly: a test of the shots built around chains. Each run had 60,000 shots (`splitting` 180,000,
"chains" 15,000, `monte_carlo` stopped at 100 failures). Rows with "×" are for weaker noise, from the same samples.

| Circuit | LER | ladder | stratified | min_weight | chains | importance | splitting | monte_carlo |
|---|---|---|---|---|---|---|---|---|
| exclusive | 1.19e-04 | 0.998 ± 0.004 (92) | 1.002 ± 0.003 (97) | 1.0005 ± 0.0002 (94) | 1.0004 ± 0.0009 (96) | 1.004 ± 0.006 (96) | 0.998 ± 0.003 (98) | 0.999 ± 0.009 (97) |
|   × 0.1 | 1.21e-07 | 0.997 ± 0.005 (91) | 1.000 ± 0.004 (95) | 1.0001 ± 0.0000 (93) | 1.0001 ± 0.0009 (93) | 1.005 ± 0.007 (98) | 0.997 ± 0.004 (99) |  |
| post-selected | 4.19e-03 | 1.0002 ± 0.0002 (93) | 0.9999 ± 0.0002 (97) | 0.9998 ± 0.0002 (98) | 1.000 ± 0.001 (95) | 0.997 ± 0.003 (95) | 1.003 ± 0.002 (99) | 0.994 ± 0.010 (96) |
|   × 0.1 | 4.47e-05 | 1.0000 ± 0.0000 (96) | 1.0000 ± 0.0000 (95) | 1.0000 ± 0.0000 (98) | 1.000 ± 0.001 (98) | 0.995 ± 0.003 (97) | 1.004 ± 0.003 (96) |  |
| rare bursts | 1.46e-09 | 1.003 ± 0.009 (99) | 0.997 ± 0.007 (97) | 1.0005 ± 0.0004 (97) | 1.002 ± 0.001 (94) | 0.942 ± 0.060 (100) | 0.998 ± 0.005 (99) |  |
|   × 0.1 | 1.17e-11 | 1.0004 ± 0.0008 (99) | 0.9991 ± 0.0005 (97) | 1.0000 ± 0.0000 (97) | 1.000 ± 0.001 (97) |  | 0.9997 ± 0.0007 (96) |  |
| repetition 5 | 4.30e-03 | 1.0000 ± 0.0006 (95) | 1.0000 ± 0.0006 (95) | 1.0000 ± 0.0005 (96) | 1.000 ± 0.001 (99) | 1.000 ± 0.002 (94) | 1.002 ± 0.002 (99) | 1.003 ± 0.011 (93) |
|   × 0.3 | 1.34e-04 | 1.0000 ± 0.0003 (96) | 0.9999 ± 0.0003 (95) | 1.0001 ± 0.0002 (96) | 1.001 ± 0.001 (95) | 1.000 ± 0.003 (96) | 1.001 ± 0.003 (97) |  |
| repetition 7 | 1.06e-07 | 1.003 ± 0.006 (97) | 0.999 ± 0.005 (94) | 1.0001 ± 0.0001 (94) | 0.9983 ± 0.0009 (99) | 1.006 ± 0.009 (99) | 1.006 ± 0.006 (98) |  |
|   × 0.1 | 1.06e-11 | 1.004 ± 0.007 (97) | 0.998 ± 0.005 (98) | 1.0000 ± 0.0000 (96) | 0.9983 ± 0.0009 (95) | 1.006 ± 0.011 (99) | 1.006 ± 0.006 (100) |  |
| repetition 9 | 3.50e-11 | 1.004 ± 0.008 (97) | 1.002 ± 0.004 (98) | 1.0000 ± 0.0000 (97) | 1.000 ± 0.001 (92) | 1.008 ± 0.011 (96) | 1.000 ± 0.005 (100) |  |
|   × 0.3 | 8.57e-14 | 1.004 ± 0.008 (97) | 1.002 ± 0.004 (97) | 1.0000 ± 0.0000 (98) | 1.000 ± 0.001 (91) | 1.009 ± 0.011 (97) | 1.000 ± 0.006 (100) |  |
| surface 3 | 7.70e-04 | 1.0000 ± 0.0001 (95) | 0.9999 ± 0.0001 (87) **!** | 1.0000 ± 0.0001 (97) | 1.0013 ± 0.0007 (95) | 1.001 ± 0.003 (91) | 1.005 ± 0.002 (96) | 1.001 ± 0.010 (95) |
|   × 0.1 | 7.90e-06 | 1.0000 ± 0.0000 (96) | 1.0000 ± 0.0000 (88) **!** | 1.0000 ± 0.0000 (97) | 1.0011 ± 0.0007 (90) | 1.001 ± 0.003 (92) | 1.003 ± 0.003 (96) |  |
| toric 3x5 | 1.68e-03 | 1.0000 ± 0.0004 (94) | 1.0000 ± 0.0000 (100) | 0.9999 ± 0.0000 (95) | 0.9995 ± 0.0007 (92) | 1.007 ± 0.003 (95) | 1.003 ± 0.003 (99) | 1.002 ± 0.010 (95) |
|   × 0.1 | 1.55e-05 | 1.0000 ± 0.0001 (95) | 1.0000 ± 0.0000 (100) | 1.0000 ± 0.0000 (95) | 0.9995 ± 0.0005 (95) | 1.009 ± 0.004 (96) | 1.005 ± 0.003 (99) |  |
| coin toss | 3.00e-05 | 1.005 ± 0.003 (97) | 1.001 ± 0.003 (96) |  |  | 1.003 ± 0.004 (98) | 1.003 ± 0.005 (98) | 0.973 ± 0.009 (98) **!** |
|   × 0.1 | 3.09e-08 | 1.006 ± 0.004 (96) | 1.000 ± 0.003 (93) |  |  | 1.004 ± 0.005 (96) | 1.002 ± 0.005 (98) |  |
| steane | 1.22e-04 | 1.0000 ± 0.0000 (98) | 1.0000 ± 0.0000 (96) | 1.0000 ± 0.0000 (96) |  | 1.000 ± 0.001 (96) | 1.001 ± 0.002 (97) | 0.994 ± 0.010 (97) |
|   × 0.1 | 1.23e-06 | 1.0000 ± 0.0000 (97) | 1.0000 ± 0.0000 (96) | 1.0000 ± 0.0000 (97) |  | 1.000 ± 0.002 (96) | 1.001 ± 0.002 (97) |  |

The criterion was set beforehand. With z = (estimate − exact) / (standard error), the mean of z must be within three
standard errors of 0, its standard deviation at most 1.25, and at least 90 % of the intervals must contain the
truth. Three of the 120 rows miss it and have a "!", all by chance:

* `monte_carlo` on "coin toss": 600 more runs gave 0.998 ± 0.004, and 94 % of their intervals were right.
* `stratified` on "surface 3", in two rows that come from the same runs: 600 more gave 1.0000 ± 0.0001, and 95 % and 96 %
  of their intervals were right.

`importance` is weak on "rare bursts", where faults of probability 1e-5 and 1e-10 decide the LER. It refused 94 of the
100 runs. The others have a warning that few failures carry the result, and wide intervals: do not use this method with
such a warning if another one works.

`monte_carlo` was run only where the LER is above 1e-5.

**Short runs** are the hard ones, because few independent groups of lists carry the result. We ran the shortest runs that
the methods accept many times, with the time that they ask for:

| | runs | mean / LER | intervals that contain the LER, at the wanted noise and at a tenth of it |
|---|---|---|---|
| `ladder`, distance 13, 14 s | 116 | 0.996 ± 0.021 | 99 %, 100 % |
| `ladder`, distance 17, 58 s | 30 | 1.01 ± 0.04 | 100 %, 100 % |
| `splitting`, distance 9, 7 s | 80 | 1.03 ± 0.03 | 98 %, 99 % |
| `splitting`, distance 13, 42 s | 68 | 1.02 ± 0.05 | 94 %, 100 % |

(The LER of these surface codes is known within 1 % from long runs of `min_weight`.) At very weak noise a single run of
`ladder` is more often too low than too high: at a tenth of the noise the 116 runs had the mean 1.00 ± 0.05, but the median
0.87. A few paths carry much of the LER there, and not every run meets them. So its intervals reach further up than down.

**Random circuits.** 400 random circuits with random decoders, half of them with coin tosses and a third with a
post-selection, 20,000 shots each:

| | refused | of the others, intervals that contain the exact value |
|---|---|---|
| `ladder` | 40 | 95.0 % |
| `stratified` | 2 | 96.5 % |
| `importance` | 10 | 97.7 % |
| `splitting` | 10 | 99.0 % |

## Codes of realistic size

`benchmark/rare_codes.py` runs `cross_check` on larger circuits. The surface codes are those of the first example, with as
many rounds as the distance, decoded by PyMatching. The bicycle codes [6] are decoded by BP+OSD, for which there is no
`min_weight`. The table shows the LER with the claimed standard error. A field is empty if the method refused, or if it
had no chance in the time.

| Code, noise | `ladder` | `min_weight` | `splitting` | `stratified` | `importance` | `monte_carlo` |
|---|---|---|---|---|---|---|
| surface d = 9, p = 0.001 | 1.9e-6 ± 6.2 % | 2.08e-6 ± 0.3 % | 1.9e-6 ± 11 % | 1.8e-6 ± 55 % |  |  |
|   a tenth of the noise | 1.8e-11 ± 11 % | 2.03e-11 ± 0.3 % | 1.9e-11 ± 15 % |  |  |  |
| surface d = 13, p = 0.001 | 2.2e-8 ± 6.6 % | 2.37e-8 ± 0.3 % | 4.1e-8 ± 36 % |  |  |  |
|   a tenth of the noise | 1.6e-15 ± 12 % | 2.09e-15 ± 0.3 % | 3.9e-15 ± 38 % |  |  |  |
| surface d = 17, p = 0.001 | 2.2e-10 ± 9.7 % | 2.29e-10 ± 0.2 % | 1.9e-10 ± 20 % |  |  |  |
|   a tenth of the noise | 1.7e-19 ± 26 % | 1.65e-19 ± 0.2 % | 1.3e-19 ± 32 % |  |  |  |
| [[72,12,6]], p = 0.001 | 1.14e-4 ± 4.8 % |  | 1.1e-4 ± 10 % | 1.1e-4 ± 9.7 % |  | 1.1e-4 ± 5.2 % |
|   a tenth of the noise | 7.7e-8 ± 9.3 % |  | 7.4e-8 ± 14 % | 4.0e-8 ± 55 % |  |  |
| [[72,12,6]], SI1000, p = 0.001 | 4.78e-4 ± 4.4 % |  | 4.7e-4 ± 11 % | 5.2e-4 ± 6.5 % | 4.2e-4 ± 18 % | 4.58e-4 ± 3.3 % |
|   a tenth of the noise | 3.1e-7 ± 7.4 % |  | 3.4e-7 ± 16 % | 2.2e-7 ± 32 % |  |  |
| [[144,12,12]], p = 0.002 | 2.5e-6 ± 15 % |  | 2.0e-6 ± 29 % | 4.5e-6 ± 31 % |  | 2.0e-6 ± 38 % |

These are the seconds that each method would have needed for a standard error of 5 %, computed from its error and its
time in the same runs (the error falls like one over the square root of the time). The computer was busy with other work,
so only the ratios mean something.

| Code, noise | `ladder` | `min_weight` | `splitting` | `stratified` | `importance` | `monte_carlo` |
|---|---|---|---|---|---|---|
| surface d = 9, p = 0.001 | 15 | < 0.1 | 43 | 1,200 |  |  |
|   a tenth of the noise | 52 | < 0.1 | 85 |  |  |  |
| surface d = 13, p = 0.001 | 92 | 0.2 | 2,840 |  |  |  |
|   a tenth of the noise | 320 | 0.15 | 3,160 |  |  |  |
| surface d = 17, p = 0.001 | 1,200 | 0.75 | 5,370 |  |  |  |
|   a tenth of the noise | 8,610 | 0.54 | 13,030 |  |  |  |
| [[72,12,6]], p = 0.001 | 19 |  | 74 | 76 |  | 21 |
|   a tenth of the noise | 69 |  | 140 | 2,420 |  |  |
| [[72,12,6]], SI1000, p = 0.001 | 16 |  | 85 | 34 | 260 | 8.5 |
|   a tenth of the noise | 43 |  | 190 | 840 |  |  |
| [[144,12,12]], p = 0.002 | 3,980 |  | 15,840 | 19,690 |  | 28,570 |

[scale.md](scale.md) has more codes, up to distance 31, and other noise models.

## Extrapolations

`ansatz` samples f(n) where failures are frequent, fits the S-curve that `Scaler` draws, and continues it to fewer faults.
[scurve.md](scurve.md) explains the curve. The fit cannot see whether f(n) has this form where nothing was measured. What
the curve assumes there was learned from circuits whose f(n) is known, and its interval is as wide as those circuits
differ. If matching decodes the circuit, the number of the smallest sets of faults that can fail is counted, too. So every result has a warning that says which part of it is extrapolated, and `cross_check` runs `ansatz` only if
you ask for it and does not count it as evidence.

For comparison, `details["forms"]` has what the forms `f2`, `f3` and `f5` of [1] give for the same samples. The table shows
LER(fit) / LER(measured by the other methods), the smallest and the largest value of eight runs with 15 seconds each. For the surface
codes, all intervals of `ansatz` contained the measured value, with 3 % allowed for its own error:

| Code | noise | LER | `ansatz` | `f2` | `f3` | `f5` |
|---|---|---|---|---|---|---|
| surface 5 | p = 1e-3 | 1.32e-4 | 0.99 to 1.02 | 1.4 to 1.5 | 1.1 to 1.2 | 0.99 to 1 |
|  | a tenth | 1.36e-7 | 0.98 to 1.02 | 1.7 to 1.8 | 1.2 to 1.3 | 0.99 to 1 |
| surface 7 | p = 1e-3 | 1.77e-5 | 0.98 to 1.08 | 2.1 to 2.3 | 1.4 to 1.7 | 0.95 to 1.1 |
|  | a tenth | 1.75e-9 | 0.94 to 1.17 | 3.7 to 4.2 | 2.1 to 2.8 | 0.97 to 1.3 |
| surface 9 | p = 1e-3 | 2.09e-6 | 0.80 to 1.15 | 3.4 to 3.7 | 2.5 to 3.9 | 0.94 to 1.8 |
|  | a tenth | 2.04e-11 | 0.85 to 1.08 | 12 to 13 | 8 to 14 | 1.3 to 4.8 |
| surface 11 | p = 1e-3 | 2.27e-7 | 0.99 to 1.29 | 4 to 4.4 | 4.8 to 8.4 | 0.033 to 2.7 |
|  | a tenth | 2.14e-13 | 0.96 to 1.07 | 34 to 36 | 43 to 88 | 5e-6 to 16 |
| surface 13 | p = 1e-3 | 2.35e-8 | 1.22 to 1.67 | 4.7 to 5.2 | 14 to 25 | 3e-4 to 2.3 |
|  | a tenth | 2.10e-15 | 1.40 to 1.54 | 91 to 98 | 420 to 980 | 1e-13 to 21 |
| surface 17 | p = 1e-3 | 2.30e-10 | 1.32 to 2.39 | 6.3 to 7.3 | 51 to 500 | 1e-14 to 15 |
|  | a tenth | 1.65e-19 | 1.71 to 2.02 | 530 to 620 | 1e4 to 5e5 | 4e-46 to 1300 |
| [[72,12,6]] | p = 1e-3 | 1.07e-4 | 0.61 to 1.07 | 2.1 to 4.6 | 0.8 to 0.89 | 0.57 to 1.5 |
|  | a tenth | 6.9e-8 | 0.085 to 1.23 | 0.8 to 13 | 0.2 to 0.84 | 0.083 to 5.1 |

## Time and memory

* `seconds` is the time of the whole call. The methods keep to it within about 10 %, also with several processes. If it is
  too short for a method, the exception says how much time it needs. That can take a few seconds, too: with `seconds=3`,
  `splitting` needed 9 s to say that it cannot treat a single fault of probability 1e-12.
* `rare.Experiment(circuit, workers=4)` distributes the work over four processes. The results are the same for the same
  seed and any number of processes, unless `seconds` ends the run. A script needs the line `if __name__ == "__main__":`
  for that only if the decoder is defined in the script itself. If you use threads of your own, give each its own `Experiment`:
  the methods count the calls of its decoder, so with a shared one the results are right, but a seed does not give the same
  numbers again.
* One process needs 110 MB for a surface code of distance 7, 310 MB for 17 and 1 GB for 25 with `min_weight`. Its tables take at
  most 1.5 GB, and several processes share them. With `seconds` they are made in a third of the time, or in 60 % if nothing
  works without them. With `ladder` a process has 170 MB for distance 21.
* The search for the smallest failure of matching is left out above 5,000 detectors that matter. `ladder` and
  `stratified` work without it, but sample more.

## References

1. M. E. Beverland, M. Carroll, A. W. Cross, T. J. Yoder, *Fail fast: techniques to probe rare events in quantum error
   correction*, arXiv:2511.15177.
2. P. Del Moral, A. Doucet, A. Jasra, *Sequential Monte Carlo samplers*, J. R. Stat. Soc. B 68, 411 (2006): the weights
   in `splitting`. S. Bravyi, A. Vargo, *Simulation of rare events in quantum error correction*, arXiv:1308.6270: the same
   path from strong to weak noise with Markov chains.
3. M. P. Fay, E. J. Feuer, *Confidence intervals for directly standardized rates*, Statistics in Medicine 16, 791 (1997):
   intervals for weighted counts.
4. R. Kleiss, R. Pittau, *Weight optimization in multichannel Monte Carlo*, Comput. Phys. Commun. 83, 141 (1994): the
   mixture in `min_weight`.
5. R. Y. Rubinstein, *Optimization of computer simulation models with rare events*, Eur. J. Oper. Res. 99, 89 (1997): the
   learning in `importance`.
6. S. Bravyi et al., *High-threshold and low-overhead fault-tolerant quantum memory*, arXiv:2308.07915: the [[72,12,6]]
   code.
