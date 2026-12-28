# The S-curve

Sort the shots of a circuit by their number of faults n. Then the logical error rate has two factors,

$$
\mathrm{LER}(p) = \sum_n P(n \text{ faults at } p) \, f(n), \qquad f(n) = P(\text{failure} \mid n \text{ faults}).
$$

The first factor is known, and it is the only one that depends on the strength p of the noise. The second one, f(n), is a property of the circuit and its decoder. Drawn over n it has the shape of an S: zero for a few faults, which the decoder always corrects, and the failure rate of pure guessing for very many. This is the *S-curve*. At low noise only the first few numbers of faults matter, and there f(n) is tiny: for the bundled surface code of distance 7, f(4) is 4.4e-6 and f(3) is 3e-8.

`Scaler` draws this curve next to every logical error rate. **The logical error rate does not depend on the curve**: `Scaler` and `logical_error_rate` measure f(n) wherever it matters, down to the smallest number of faults that can fail, and extrapolate nothing. [Rare events](rare_events.md) explains how. The curve is there for

* the picture, and an idea of f(n) between measured points,
* a first guess for circuits so large that the smallest numbers of faults cannot be measured in the time given (`method="ansatz"`).

This page says what the curve is, and how far an extrapolation can be trusted.

## Use it

```python
from scalerqec import Scaler

scaler = Scaler(time_budget=10)
scaler.calculate_LER_from_file("stimprograms/surface/surface5", pvalue=0.001, codedistance=5)

curve = scaler.get_model()                  # a ScurveModel
print(curve.is_fitted, curve.t + 1)         # whether there is a curve, and the number of faults with which it begins
print(curve.predict(6), curve.interval(6))  # f(6), and its 95 % interval
print(scaler.extrapolation)                 # the logical error rate if only the strata with frequent failures were known
```

The sweet spot is the smallest n with which at least one shot in a hundred fails, so failures can be counted directly from there on. `Scaler(gamma=0.2)` moves it to 5 %, `gamma=2` to 0.5 %. The value in `scaler.extrapolation` comes from a curve that saw the strata from the sweet spot upwards only. It is printed for comparison, with a warning if it contradicts the measurement.

To get an extrapolated result on purpose:

```python
import stim
from scalerqec import SI1000NoiseModel, logical_error_rate

ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
noise = SI1000NoiseModel(1e-4)

measured = logical_error_rate(ideal, noise=noise, seconds=10)
fitted = logical_error_rate(ideal, noise=noise, seconds=10, method="ansatz")
print(measured.ler, fitted.ler, fitted.warnings)
```

## The formula

A shot fails if it contains one of the dangerous sets of $n_0$ faults, and n faults contain $\binom{n}{n_0}$ sets of this size. So f(n) must grow like $\binom{n}{n_0}$ at first. The curve has this growth built in:

$$
f(n) = a \left(1 + \left(\tfrac{a}{g(n)}\right)^r\right)^{-1/r}, \qquad g(n) = A \binom{n}{n_0} \left(\tfrac{n}{n_0}\right)^{b(n)}, \qquad f(n) = 0 \text{ for } n < n_0.
$$

* $n_0$ is the smallest number of faults that can fail, half the circuit distance, rounded up. $A$ is the probability that $n_0$ random faults fail. As long as g is small, f = g: the number of sets of $n_0$ faults, times the probability that such a set is dangerous.
* The *drift* b(n) allows for larger sets. In a large code, most of the failing sets have more than $n_0$ faults, so f rises faster than the binomial coefficient. The drift may change slowly with n (it is a smoothing spline), so that one curve fits from the first failures up to saturation.
* $a = 1 - 2^{-K}$ is the failure rate of guessing K observables, and the exponent r says how softly the curve saturates.

How much the drift changes, and how large r is, was not guessed. It comes from circuits in which we measured f(n) down to the onset. They fall into two groups:

* *Codes that are like a graph*: surface, toric and repetition codes, 109 circuits with d = 4 to 25. Here $r = 2.2 / \sqrt{n_0}$. The drift differs: at the onset it is -1 to 0.5 in rotated surface codes, up to 1.3 in unrotated ones, and up to 7 in repetition codes. These have few chains of $n_0$ faults that lead through the whole code, and many longer ones, so f(n) falls fast towards $n_0$.
* *Other codes*: bicycle codes, color codes, hypergraph products and Steane's code with BP+OSD, 32 circuits. Here $r = 3.2 / \sqrt{n_0}$, and the drift grows by 0.55 ± 0.7 per unit of ln n. Nobody knows $n_0$ beforehand for them, so the curve weighs all numbers that are possible by their probability.

Shots with many faults do not show how fast f(n) falls towards $n_0$. So for the first group, ScaLER counts the chains of $n_0$ faults with which matching can fail. That takes a second or less, and gives a number that $A$ cannot exceed. In the 109 circuits, $A$ was $0.5 \sqrt{5 / n_0}$ times this number, within a factor of 0.8 to 2.2, and the fit is told so. The count is not possible if some faults flip more than two detectors of the same kind, as in the square and hexagonal codes, or if qubits leak. Then the result has a warning, "the smallest sets of faults that can fail were not counted". For repetition codes, about half of the intervals without the count were wrong.

ScaLER finds out to which group a circuit belongs: it counts how many single faults matching gets wrong. In a surface code there are none, in small color codes 2 to 8 %, and the errors of bicycle codes cannot be matched at all.

## How far can an extrapolation be trusted?

![Left: failure probability against the number of faults for a distance-7 surface code. Measured points run from 3 to 24 faults. The curve was fitted to failures counted from 16 faults on, and follows the points down to 4 faults. The point for 3 faults lies far below, and no fit has seen it. Right: the logical error rates that follow from five fits, divided by the measured one. They stay between 0.6 and 1.1 down to p = 1e-5.](scurve.png)

We fitted the curve only where at least one shot in a hundred fails, and compared it with the measured strata below.

* *Codes that are like a graph*: 291 fits for 47 repetition codes, 33 rotated and 17 unrotated surface codes. The 95 % intervals contained 99 % of the strata, and 99 % of the logical error rates at p = 1e-3, 1e-4 and 1e-5. For 21 of these codes, which were measured after the constants of the curve had been chosen, it was 98 %. Two codes were missed: a repetition code of distance 13 with only 3 rounds, where the curve is 2 to 3 times too high and the interval begins up to 1.4 times above the truth, and an unrotated surface code of distance 6 with one round, where it is 1.6 times too high.
* *Other codes*: they contained 99 % of the strata, and all 83 logical error rates that we know. The result was the same when the constants for bicycle codes came from the other codes alone, and likewise for the color codes, the products and Steane's code.

These intervals are honest, not narrow. For codes that are like a graph, `high` is 5 times `low` at p = 1e-3 (median of this test). At lower p it is the same factor if it is known that fewer than $n_0$ faults never fail. If not, `high` allows for it, and at p = 1e-4 it can be 10,000 times `low`. Only a measurement of the strata helps.

In the next table the curve was fitted to samples of 4 seconds. `surface5` is the bundled circuit with uniform depolarizing noise, and `SD6-5` a `SurfaceCode(5)` with the noise model SD6. `repetition11` and `repetition15` come from Stim's generator. The numbers are logical error rates divided by the measured one: the median of five fits, and in brackets the smallest and the largest. The last column is the answer of `logical_error_rate` after the same 4 seconds. For the square and the hexagonal code of distance 7 this is too short at low noise. The answer then says that the rate is probably below `high`, and the table says "probably below" with this number. After a minute (three runs for each code) its values were right there, too: within 5 % at p = 1e-4, and within 21 % at 1e-5, where their standard error is 16 to 22 %.

| circuit | p | logical error rate | from the curve | `logical_error_rate` |
|---|---|---|---|---|
| surface5 | 1e-03 | 0.000549 ± 0.3 % | 1.00 (0.98 to 1.01) | 1.00 (0.99 to 1.00) |
|  | 1e-04 | 5.62e-07 ± 0.07 % | 1.00 (0.98 to 1.02) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 5.63e-10 ± 0.008 % | 1.00 (0.98 to 1.02) | 1.00 (1.00 to 1.01) |
| surface7 | 1e-03 | 9.28e-05 ± 0.3 % | 1.03 (0.98 to 1.11) | 1.00 (0.99 to 1.00) |
|  | 1e-04 | 9.54e-09 ± 0.2 % | 0.99 (0.95 to 1.07) | 1.00 (0.99 to 1.00) |
|  | 1e-05 | 1.43e-12 ± 0.2 % | 0.65 (0.63 to 0.72) | 1.00 (1.00 to 1.00) |
| surface9 | 1e-03 | 1.33e-05 ± 0.3 % | 1.22 (1.13 to 1.50) | 1.01 (0.99 to 1.01) |
|  | 1e-04 | 1.32e-10 ± 0.2 % | 1.15 (1.13 to 1.24) | 1.00 (0.98 to 1.02) |
|  | 1e-05 | 2.66e-15 ± 0.2 % | 0.57 (0.56 to 0.59) | 1.00 (0.97 to 1.02) |
| square5 | 1e-03 | 0.00107 ± 0.5 % | 0.98 (0.96 to 1.04) | 0.99 (0.93 to 1.16) |
|  | 1e-04 | 1.91e-06 ± 1 % | 0.60 (0.55 to 0.65) | 0.99 (0.81 to 1.20) |
|  | 1e-05 | 1.02e-08 ± 3 % | 0.11 (0.10 to 0.13) | 0.96 (0.70 to 1.22) |
| square7 | 1e-03 | 0.000192 ± 1 % | 0.90 (0.75 to 1.22) | 1.07 (0.93 to 1.38) |
|  | 1e-04 | 2.27e-08 ± 3 % | 0.67 (0.46 to 1.25) | 1.15 (0.90 to 1.28), 1 of 5 only "probably below" |
|  | 1e-05 | 7.51e-12 ± 7 % | 0.20 (0.14 to 0.38) | 1.13 (0.49 to 1.53), 1 of 5 only "probably below" |
| hexagon5 | 1e-03 | 0.0024 ± 0.5 % | 1.03 (1.00 to 1.06) | 1.02 (0.90 to 1.04) |
|  | 1e-04 | 2.52e-06 ± 1 % | 0.93 (0.86 to 0.96) | 0.99 (0.77 to 1.03) |
|  | 1e-05 | 3.96e-09 ± 5 % | 0.58 (0.54 to 0.61) | 0.79 (0.30 to 1.26) |
| hexagon7 | 1e-03 | 0.00065 ± 1 % | 1.06 (0.87 to 1.18) | 0.93 (0.82 to 1.19) |
|  | 1e-04 | 6.92e-08 ± 3 % | 0.93 (0.58 to 1.23) | probably below 110 in 4 of 5 runs |
|  | 1e-05 | 1.91e-11 ± 9 % | 0.34 (0.20 to 0.45) | probably below 5,800 |
| toric5 | 1e-03 | 0.00063 ± 0.3 % | 1.00 (0.96 to 1.02) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 6.4e-07 ± 0.08 % | 1.03 (0.93 to 1.07) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 6.41e-10 ± 0.009 % | 1.03 (0.92 to 1.08) | 1.00 (0.99 to 1.00) |
| toric7 | 1e-03 | 0.000108 ± 0.3 % | 1.01 (0.90 to 1.08) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 1.05e-08 ± 0.2 % | 1.00 (0.95 to 1.16) | 1.00 (1.00 to 1.01) |
|  | 1e-05 | 1.3e-12 ± 0.2 % | 0.81 (0.77 to 0.94) | 1.00 (0.99 to 1.01) |
| repetition5 | 1e-03 | 1.18e-06 ± 0.3 % | 1.00 (0.96 to 1.04) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 1.16e-09 ± 0.03 % | 1.00 (0.96 to 1.05) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 1.16e-12 ± 0.003 % | 1.00 (0.95 to 1.05) | 1.00 (1.00 to 1.00) |
| repetition9 | 1e-03 | 2.21e-10 ± 0.3 % | 0.59 (0.55 to 0.62) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 2.12e-15 ± 0.2 % | 0.56 (0.53 to 0.58) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 2.11e-20 ± 0.2 % | 0.55 (0.53 to 0.57) | 1.00 (1.00 to 1.00) |
| color5 | 1e-03 | 0.00205 ± 2 % | 1.01 (0.85 to 1.29) | 1.11 (1.07 to 1.17) |
|  | 1e-04 | 1.49e-05 ± 3 % | 1.15 (0.86 to 1.70) | 1.28 (1.10 to 1.77) |
|  | 1e-05 | 1.44e-07 ± 4 % | 1.19 (0.87 to 1.77) | 1.30 (1.07 to 1.90) |
| repetition11 | 1e-03 | 6.82e-13 ± 0.3 % | 0.69 (0.63 to 0.71) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 6.41e-19 ± 0.2 % | 0.65 (0.60 to 0.67) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 6.37e-25 ± 0.2 % | 0.65 (0.60 to 0.67) | 1.00 (1.00 to 1.00) |
| repetition15 | 1e-03 | 8.79e-17 ± 0.3 % | 0.61 (0.59 to 0.66) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 7.71e-25 ± 0.2 % | 0.54 (0.53 to 0.57) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 7.6e-33 ± 0.2 % | 0.54 (0.52 to 0.56) | 1.00 (1.00 to 1.00) |
| SD6-5 | 1e-03 | 0.000522 ± 0.3 % | 0.99 (0.98 to 1.00) | 1.00 (1.00 to 1.00) |
|  | 1e-04 | 5.5e-07 ± 0.04 % | 0.99 (0.96 to 1.03) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 5.52e-10 ± 0.004 % | 0.99 (0.96 to 1.03) | 1.00 (1.00 to 1.00) |
| SI1000-5 | 1e-03 | 0.000527 ± 0.3 % | 1.01 (1.00 to 1.02) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 5.44e-07 ± 0.2 % | 0.99 (0.98 to 1.02) | 1.00 (1.00 to 1.00) |
|  | 1e-05 | 6.21e-10 ± 0.2 % | 0.99 (0.98 to 1.01) | 1.00 (1.00 to 1.00) |
| SD6-7 | 1e-03 | 9.76e-05 ± 0.2 % | 0.99 (0.95 to 1.04) | 1.00 (0.98 to 1.00) |
|  | 1e-04 | 1.11e-08 ± 0.2 % | 0.88 (0.84 to 0.95) | 1.00 (0.99 to 1.00) |
|  | 1e-05 | 2.35e-12 ± 0.1 % | 0.42 (0.40 to 0.45) | 1.00 (0.99 to 1.00) |
| SI1000-7 | 1e-03 | 9.51e-05 ± 0.2 % | 1.00 (0.95 to 1.05) | 1.00 (1.00 to 1.01) |
|  | 1e-04 | 9.42e-09 ± 0.2 % | 1.03 (0.90 to 1.08) | 1.00 (1.00 to 1.02) |
|  | 1e-05 | 1.47e-12 ± 0.2 % | 0.66 (0.57 to 0.69) | 1.00 (1.00 to 1.01) |

The 95 % interval of the curve contained the measured value in 269 of these 270 cases, and that of `logical_error_rate` in 265.

The noise becomes weaker from row to row, but the decoder stays the one for p = 1e-3, because that is what one S-curve describes.

This is what no curve can know:

* **`surface7`, `SD6-7` and `SI1000-7` at p = 1e-5.** At distance 7 the decoder corrects any three faults, if all are equally likely. They are not: in `surface7`, 1,804 sets of three *rare* faults look like four common ones, and the decoder gets them wrong. (All of them were replayed with nothing but Stim and PyMatching.) They are a third of the logical error rate at p = 1e-5, but fewer than one in 30 million shots with three faults contains one, so the samples behind the fit had none. `min_weight` finds them all, because it searches the decoding graph instead of waiting for them. A decoder made for p = 1e-5 corrects them, and has a logical error rate of 8.5e-13 instead of 1.43e-12.
* **The square and hexagonal codes.** Some faults flip more than two detectors here. PyMatching sees them only in parts, as several errors, and so it fails for a few sets that are smaller than they should be: two faults at distance 5, three at distance 7. None of the fits saw one. At p = 1e-5 the curve is 9 times too low for `square5`, 5 times for `square7`, 3 times for `hexagon7` and 1.7 times for `hexagon5`.
* **A decoder that knows more or less than matching.** With `decoder="correlated"`, one of 24,000 pairs of faults is decoded wrongly in a surface code of distance 5, though any two should be corrected. At p = 1e-5 they are 90 % of the logical error rate. The samples behind the fit had none, so the curve is 10 times too low there. The warning then says that failures of 2 faults were not looked for, and only `high` allows for them.

`python benchmark/scurve_extrapolation.py` makes this table and the figure. For comparison, `method="ansatz"` also says in `details["forms"]` what three power laws from [arXiv:2511.15177](https://arxiv.org/abs/2511.15177) make of the same samples.
