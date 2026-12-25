# The S-curve: measured down to the smallest dangerous faults

ScaLER splits the logical error rate into two factors,

$$
\mathrm{LER}(p) = \sum_n P(n \text{ faults at } p) \, f(n), \qquad f(n) = P(\text{failure} \mid n \text{ faults}).
$$

The first factor is known. The second one, the *S-curve*, does not depend on p, and must be found by sampling. At low noise only the first few numbers of faults matter, and there f(n) is tiny: for the bundled surface code of distance 7, f(4) is 4.4e-6 and f(3) is 3e-8.

Up to version 1.1.0, ScaLER sampled f(n) where failures are frequent enough to be counted, around the *sweet spot*, fitted a curve, and read the rest off the curve. **That was biased**, and since then the method has changed in two ways:

1. **The strata below the sweet spot are measured**, down to the smallest number of faults that can fail. This is the default, and it extrapolates nothing.
2. **The curve itself is better.** Where an extrapolation is all that can be had, its form now has the right behaviour at small n, and its interval is honest.

## What was wrong

![Left: failure probability against the number of faults for a distance-7 surface code. Measured points run from 3 to 24 faults. The new curve follows them down to 4 faults, the published curve falls below them as soon as it leaves the region that it was fitted to. Right: the logical error rates that follow from five fits of each curve, divided by the measured one. The new curve stays between 0.6 and 1.03 down to p = 1e-5, the published curve falls to between 0.001 and 0.014.](scurve.png)

The published curve is

$$
f(n) = \frac{0.5}{1 + \exp\left(-\frac{n - \mu}{\alpha} + \frac{\beta}{\sqrt{n - t}}\right)}, \qquad f(n) = 0 \text{ for } n \le t.
$$

It describes the strata near the sweet spot as well as one can ask for (χ² per degree of freedom is about 1), and it is zero where it should be. So the fit gives no warning. But nothing in the formula says how f(n) grows just above t. That is known, though: a shot with n faults fails if it contains one of the dangerous sets of t + 1 faults, and n faults contain $\binom{n}{t+1}$ sets of this size. So f(n) must grow like $\binom{n}{t+1}$ at first. The term $\beta / \sqrt{n - t}$ falls much faster, and the fit to the sweet spot cannot notice, because it has no data there.

## The better curve

The new curve has this growth built in:

$$
f(n) = a \left(1 + \left(\tfrac{a}{g(n)}\right)^r\right)^{-1/r}, \qquad g(n) = A \binom{n}{n_0} \left(\tfrac{n}{n_0}\right)^{b(n)}.
$$

* $n_0$ is the smallest number of faults that can fail, half the circuit distance, rounded up. $A$ is the probability that $n_0$ random faults fail. As long as g is small, f = g: the number of sets of $n_0$ faults, times the probability that such a set is dangerous.
* The *drift* b(n) allows for larger sets. In a large code, most of the failing sets have more than $n_0$ faults, so f rises faster than the binomial coefficient. The drift may change slowly with n (it is a smoothing spline), so that one curve fits from the first failures up to saturation.
* $a = 1 - 2^{-K}$ is the failure rate of guessing K observables, and the exponent r says how softly the curve saturates.

How much the drift changes, and how large r is, was not guessed. It comes from 61 circuits in which we measured f(n) down to the onset. They fall into two groups:

* *Codes that are like a graph*: surface, toric and repetition codes, 29 circuits with d = 5 to 17. Here $r = 2.2 / \sqrt{n_0}$, and soon after the onset the drift is about $0.1 \, (n_0 - 3)$.
* *Other codes*: bicycle codes, color codes, hypergraph products and Steane's code with BP+OSD, 32 circuits. Here $r = 3.2 / \sqrt{n_0}$, and the drift grows by 0.55 ± 0.7 per unit of ln n. Nobody knows $n_0$ beforehand for them, so the curve weighs all numbers that are possible by their probability.

ScaLER finds out to which group a circuit belongs: it counts how many single faults matching gets wrong. In a surface code there are none, in small color codes 2 to 8 %, and the errors of bicycle codes cannot be matched at all.

**Does it work?** We fitted the curve only where at least one shot in a hundred fails, and compared it with the measured strata below. Its 95 % intervals contained 99 % of them, for both groups. They also contained 99 % of the logical error rates of the first group at p = 1e-3 (138 fits), all of those at 1e-4 and 1e-5, and all 83 that we know for the second group. The result was the same when the constants for bicycle codes came from the other codes alone, and likewise for the color codes, the products and Steane's code. The intervals of the published curve contained 82 % of the strata of the first group.

The next table compares the two curves. **They were fitted to the same samples** (4 seconds each), so the difference is the form alone. The numbers are the logical error rate from the curve divided by the measured one: the median of five fits, and in brackets the smallest and the largest. The last column is the answer of `logical_error_rate` after the same 4 seconds. For the square and the hexagonal code of distance 7 this is too short at low noise. The answer then says "only the upper limit means something", and the table shows this limit. After a minute (three runs for each code) its values were right there, too: within 5 % at p = 1e-4, and within 21 % at 1e-5, where their standard error is 16 to 22 %.

| circuit | p | logical error rate | published curve | onset curve | `logical_error_rate` |
|---|---|---|---|---|---|
| surface5 | 1e-03 | 0.000549 ± 0.3 % | 1.03 (1.00 to 1.04) | 0.99 (0.98 to 1.00) | 1.00 (0.99 to 1.00) |
|  | 1e-04 | 5.62e-07 ± 0.07 % | 0.87 (0.84 to 0.89) | 1.00 (0.98 to 1.02) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 5.63e-10 ± 0.008 % | 0.83 (0.81 to 0.85) | 1.00 (0.98 to 1.03) | 1.00 (1.00 to 1.00) |
| surface7 | 1e-03 | 9.28e-05 ± 0.3 % | 0.71 (0.59 to 0.88) | 0.99 (0.95 to 1.03) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 9.54e-09 ± 0.2 % | 0.05 (0.02 to 0.11) | 0.97 (0.91 to 0.98) | 0.99 (0.99 to 1.00) |
|  | 1e-05 | 1.43e-12 ± 0.2 % | 0.004 (0.001 to 0.01) | 0.64 (0.61 to 0.66) | 1.00 (0.99 to 1.00) |
| surface9 | 1e-03 | 1.33e-05 ± 0.3 % | 0.64 (0.22 to 1.25) | 1.19 (0.82 to 1.35) | 0.98 (0.97 to 1.00) |
|  | 1e-04 | 1.32e-10 ± 0.2 % | 0.002 (0.0002 to 0.02) | 1.09 (0.68 to 1.27) | 1.00 (0.99 to 1.02) |
|  | 1e-05 | 2.66e-15 ± 0.2 % | 6e-06 (2e-07 to 0.0001) | 0.54 (0.33 to 0.63) | 1.01 (0.99 to 1.01) |
| square5 | 1e-03 | 0.00107 ± 0.5 % | 0.97 (0.94 to 1.03) | 1.00 (0.97 to 1.03) | 1.03 (0.99 to 1.08) |
|  | 1e-04 | 1.91e-06 ± 1 % | 0.35 (0.31 to 0.54) | 0.60 (0.57 to 0.62) | 1.11 (0.90 to 1.14) |
|  | 1e-05 | 1.02e-08 ± 3 % | 0.06 (0.05 to 0.10) | 0.11 (0.11 to 0.12) | 1.03 (0.65 to 1.18) |
| square7 | 1e-03 | 0.000192 ± 1 % | 0.67 (0.56 to 0.78) | 0.97 (0.85 to 1.01) | 1.01 (0.96 to 1.11) |
|  | 1e-04 | 2.27e-08 ± 3 % | 0.02 (0.01 to 0.03) | 0.76 (0.61 to 0.79) | 0.89 (0.68 to 1.21), 1 of 5 only upper limits |
|  | 1e-05 | 7.51e-12 ± 7 % | 0.0004 (0.0002 to 0.0006) | 0.23 (0.18 to 0.24) | 0.37 (0.31 to 1.47), 2 of 5 only upper limits |
| hexagon5 | 1e-03 | 0.0024 ± 0.5 % | 1.01 (1.00 to 1.06) | 1.01 (0.98 to 1.03) | 1.02 (0.98 to 1.06) |
|  | 1e-04 | 2.52e-06 ± 1 % | 0.52 (0.42 to 0.69) | 0.97 (0.88 to 0.99) | 1.03 (0.98 to 1.04) |
|  | 1e-05 | 3.96e-09 ± 5 % | 0.23 (0.17 to 0.34) | 0.61 (0.56 to 0.63) | 1.10 (0.74 to 1.34) |
| hexagon7 | 1e-03 | 0.00065 ± 1 % | 0.79 (0.72 to 1.21) | 1.01 (0.94 to 1.03) | 1.03 (0.94 to 1.26) |
|  | 1e-04 | 6.92e-08 ± 3 % | 0.02 (0.01 to 0.15) | 0.83 (0.74 to 0.88) | at most 95 in 3 of 5 runs |
|  | 1e-05 | 1.91e-11 ± 9 % | 0.0002 (7e-05 to 0.004) | 0.30 (0.27 to 0.32) | at most 5,000 in 3 of 5 runs |
| toric5 | 1e-03 | 0.00063 ± 0.3 % | 1.03 (1.00 to 1.06) | 1.01 (0.97 to 1.03) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 6.4e-07 ± 0.08 % | 0.85 (0.75 to 0.89) | 1.01 (0.95 to 1.04) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 6.41e-10 ± 0.009 % | 0.81 (0.69 to 0.85) | 1.01 (0.95 to 1.04) | 1.00 (1.00 to 1.00) |
| toric7 | 1e-03 | 0.000108 ± 0.3 % | 0.70 (0.54 to 1.03) | 0.99 (0.96 to 1.03) | 1.00 (0.99 to 1.01) |
|  | 1e-04 | 1.05e-08 ± 0.2 % | 0.04 (0.02 to 0.13) | 0.98 (0.92 to 1.04) | 1.00 (0.99 to 1.00) |
|  | 1e-05 | 1.3e-12 ± 0.2 % | 0.003 (0.0008 to 0.02) | 0.79 (0.74 to 0.84) | 1.00 (1.00 to 1.00) |
| repetition5 | 1e-03 | 1.18e-06 ± 0.3 % | 0.84 (0.78 to 0.94) | 1.00 (0.99 to 1.05) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 1.16e-09 ± 0.03 % | 0.79 (0.71 to 0.90) | 1.00 (0.99 to 1.06) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 1.16e-12 ± 0.003 % | 0.78 (0.71 to 0.89) | 1.00 (0.99 to 1.06) | 1.00 (1.00 to 1.00) |
| repetition9 | 1e-03 | 2.21e-10 ± 0.3 % | 0.01 (0.003 to 0.05) | 1.40 (1.20 to 1.62) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 2.12e-15 ± 0.2 % | 0.0002 (3e-05 to 0.002) | 1.45 (1.23 to 1.68) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 2.11e-20 ± 0.2 % | 2e-05 (2e-06 to 0.0003) | 1.45 (1.24 to 1.69) | 1.00 (1.00 to 1.00) |
| color5 | 1e-03 | 0.00205 ± 2 % | 0.70 (0.48 to 0.99) | 1.09 (0.95 to 1.26) | 0.99 (0.93 to 1.27) |
|  | 1e-04 | 1.49e-05 ± 3 % | 0.14 (0.04 to 0.60) | 1.34 (1.11 to 1.62) | 1.07 (0.91 to 1.42) |
|  | 1e-05 | 1.44e-07 ± 4 % | 0.07 (0.008 to 0.49) | 1.39 (1.14 to 1.68) | 1.09 (0.85 to 1.44) |
| SD6-5 | 1e-03 | 0.000522 ± 0.3 % | 1.00 (0.99 to 1.01) | 0.99 (0.97 to 1.00) | 1.00 (0.99 to 1.00) |
|  | 1e-04 | 5.5e-07 ± 0.04 % | 0.97 (0.96 to 1.00) | 0.98 (0.97 to 1.01) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 5.52e-10 ± 0.004 % | 0.97 (0.95 to 0.99) | 0.99 (0.97 to 1.01) | 1.00 (1.00 to 1.00) |
| SI1000-5 | 1e-03 | 0.000527 ± 0.3 % | 1.01 (1.01 to 1.04) | 0.99 (0.99 to 1.01) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 5.44e-07 ± 0.2 % | 0.93 (0.92 to 0.96) | 1.00 (0.99 to 1.02) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 6.21e-10 ± 0.2 % | 0.81 (0.80 to 0.83) | 1.00 (0.99 to 1.02) | 1.00 (1.00 to 1.00) |
| SD6-7 | 1e-03 | 9.76e-05 ± 0.2 % | 0.84 (0.70 to 0.95) | 1.01 (0.99 to 1.06) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 1.11e-08 ± 0.2 % | 0.23 (0.12 to 0.30) | 0.92 (0.90 to 0.97) | 1.00 (0.99 to 1.00) |
|  | 1e-05 | 2.35e-12 ± 0.1 % | 0.06 (0.03 to 0.09) | 0.44 (0.43 to 0.46) | 1.00 (1.00 to 1.00) |
| SI1000-7 | 1e-03 | 9.51e-05 ± 0.2 % | 0.76 (0.70 to 0.80) | 1.03 (1.01 to 1.05) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 9.42e-09 ± 0.2 % | 0.12 (0.09 to 0.15) | 1.04 (1.00 to 1.06) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 1.47e-12 ± 0.2 % | 0.03 (0.02 to 0.04) | 0.66 (0.64 to 0.68) | 1.00 (1.00 to 1.00) |

The noise becomes weaker from row to row, but the decoder stays the one for p = 1e-3, because that is what one S-curve describes.

Three rows show what no curve can know:

* **`surface7`, `SD6-7` and `SI1000-7` at p = 1e-5.** At distance 7 the decoder corrects any three faults, if all are equally likely. They are not: in `surface7`, 1,804 sets of three *rare* faults look like four common ones, and the decoder gets them wrong. (All of them were replayed with nothing but Stim and PyMatching.) They are a third of the logical error rate at p = 1e-5, but fewer than one in 30 million shots with three faults contains one, so the samples behind the fit had none. `min_weight` finds them all, because it searches the decoding graph instead of waiting for them. A decoder made for p = 1e-5 corrects them, and has a logical error rate of 8.5e-13 instead of 1.43e-12.
* **The square and hexagonal codes.** Some faults flip more than two detectors here. PyMatching sees them only in parts, as several errors, and so it fails for a few sets that are smaller than they should be: two faults at distance 5, three at distance 7. None of the fits saw one. At p = 1e-5 the new curve is 9 times too low for `square5`, 4 times for `square7`, 3 times for `hexagon7` and 1.6 times for `hexagon5`.
* **`repetition9`.** Failures can be counted from about 22 faults on, and the first dangerous sets have 5. At p = 1e-5 the new curve is 1.2 to 1.7 times too high, the published one 3,000 to 600,000 times too low.

`python benchmark/scurve_bias.py` makes this table and the figure.

## What ScaLER does now

* **By default nothing is extrapolated.** `Scaler` and `logical_error_rate` measure the strata between the sweet spot and the onset with the *ladder*: it deletes faults one by one from shots that fail, and the weights of the shots that still fail give f(n − 1) / f(n) without bias. For matching decoders there is also `min_weight`, which builds shots around the smallest dangerous sets of faults. [Rare events](rare_events.md) explains both.
* **The curve is there for the picture**, for an idea of f(n) between measured points, and for circuits so large that even the ladder cannot reach the onset in the time given. Such a result says "this is an extrapolation" and which share of it was never measured.
* **The interval of a fitted curve is honest, not narrow.** For codes that are like a graph, its ends differ by a factor of 4 at p = 1e-3, of 40 at 1e-4 and of 30,000 at 1e-5 (medians of the test above). Only a measurement of the strata helps.
* **Other forms are there to compare.** `method="ansatz"` gives the curve above, and its `details["forms"]` what three power laws from [arXiv:2511.15177](https://arxiv.org/abs/2511.15177) make of the same samples.

```python
import stim
from scalerqec import SI1000NoiseModel, logical_error_rate

ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
noise = SI1000NoiseModel(1e-4)

measured = logical_error_rate(ideal, noise=noise, seconds=10)
fitted = logical_error_rate(ideal, noise=noise, seconds=10, method="ansatz")
print(measured.ler, fitted.ler, fitted.warnings)
```

## If you have used the old curve

Logical error rates from `Scaler` in version 1.1.0 were wrong when a large part of them came from below the sweet spot, that is at low p or large distance, and the curve did not say so. At low p they were too low: for the bundled `surface5` at p = 1e-4 by a factor of 3 to 4, for `surface7` at p = 1e-4 by a factor of 9 to 12, and at p = 1e-5 by a factor of 150 to 200. At large distance they can also be too high. Near the sweet spot's own p the results were right. Please run them again. (The table above is kinder to the published curve for small codes. There, failures were counted down to three faults for `surface5`, but version 1.1.0 counted them only in a band around the sweet spot.)

To reproduce figures of the paper, ask for its form. The logical error rate that is printed is still the measured one, and the one from the curve is in `extrapolation`, with a warning if it contradicts the measurement:

```python
from scalerqec import ModelType, Scaler

scaler = Scaler(time_budget=10, model_type=ModelType.OUR_MODEL)
scaler.calculate_LER_from_file("stimprograms/surface/surface5", pvalue=1e-4, codedistance=5, figname="published")
print(scaler.extrapolation)                 # from the curve alone, as in version 1.1: here 0.3 to 0.5 times the measured value
for form, found in scaler.compare_models().items():
    print(form.value, found["ler"], found["miss"])   # miss: mean |log(curve / measured)| below the sweet spot
```
