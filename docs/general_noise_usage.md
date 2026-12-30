# General noise: one simulation for many p

In a real device, gates, measurements and waiting qubits fail with different probabilities. `LinearNoiseModel` is for
circuits in which all these probabilities are proportional to one number p: 5p for a measurement, p for a two-qubit gate, p/10 for a
waiting qubit, or whatever you choose. You give it the noisy Stim circuit at one p. Every shot is decoded once and gives information about all p. The
result is the logical error rate as a function of p, with error bars.

| | `sample_until_accuracy` | `sample_profile` |
|---|---|---|
| You choose | the values of p, the accuracy, the confidence | the number of shots for each number of errors |
| You get | measured intervals that hold together with this confidence, at these p | estimates with standard errors at every p, and a warning where they are not reliable |
| It ends | when the accuracy is reached, or at a limit | after the shots that you ordered |

## An example

```python
import numpy as np
from scalerqec import SI1000NoiseModel, SurfaceCode
from scalerqec.decoding import Decoder
from scalerqec.Stratified import LinearNoiseModel

code = SurfaceCode(distance=3, rounds=3)
code.noisemodel = SI1000NoiseModel(0.001)
model = LinearNoiseModel.from_stabcode(code)
decoder = Decoder(model.circuit_at(1e-4))   # for the smallest p; PyMatching if it suits the circuit, otherwise BP+OSD

result = model.sample_until_accuracy(decoder, [1e-4, 1e-3, 1e-2], relative_error=0.1, confidence=0.99, max_seconds=60, seed=1)
print(result.status, result.shots, "random shots")
for e in result.estimates:
    print(f"p = {e.p:<7g} {e.ler:.3e}  [{e.lower:.3e}, {e.upper:.3e}]")
```

```text
accuracy_met 10837 random shots
p = 0.0001  2.561e-05  [2.541e-05, 2.586e-05]
p = 0.001   2.463e-03  [2.304e-03, 2.650e-03]
p = 0.01    1.549e-01  [1.419e-01, 1.684e-01]
```

Any noisy Stim circuit will do: `LinearNoiseModel(circuit, reference_p)`. The number `reference_p` only says how to read the numbers in the circuit: an argument q
stands for (q / `reference_p`) * p. So pass the p for which you wrote the circuit. ([Noise models](noise_models.md) add the noise to a circuit of yours.)

**Read the status first.** `accuracy_met` means that all intervals hold together with 99 % probability, and that every estimate is within 10 % of
the logical error rate. `budget_exhausted` means that a limit was reached before: the intervals still hold, but they are wider. Then allow more time (`max_seconds`, `max_shots`), ask for fewer p
or a larger `relative_error`, or name an `absolute_error` that is small enough for you. What exactly the intervals say is written in [accuracy control](accuracy_control.md).

Quote the intervals. `e.standard_error` exists as well, but it does not know of failures that no shot has hit. Where those could add more than a tenth, it is `nan`: a rate without a single failure would have the standard error 0. It is also `nan` if no random shots were needed, unless the rate is exact.
The same `seed` gives the same numbers again if the time was long enough. `max_seconds=None` means no limit; then it is always so.

The same shots give estimates for all other p. They have standard errors, but the confidence does not hold for them:

```python
for e in result.curve(np.geomspace(1e-5, 0.03, 6)):
    print(f"p = {e.p:<9.3g} {e.ler:.3e} +- {e.standard_error:.1e}", "" if e.reliable else "  not reliable")
```

```text
p = 1e-05     2.571e-07 +- 4.7e-11
p = 4.96e-05  6.312e-06 +- 5.6e-09
p = 0.000246  1.540e-04 +- 6.4e-07
p = 0.00122   3.627e-03 +- 5.5e-05
p = 0.00605   6.995e-02 +- 1.4e-03
p = 0.03      7.299e-01 +- 3.2e-01   not reliable
```

## The result as a polynomial

The logical error rate is a polynomial in p, and the estimate is one too:

```python
if result.converged:
    polynomial = result.to_polynomial()
    low, high = polynomial.covered[-1]
    print(f"{polynomial.num_terms} terms up to degree {polynomial.degree}; the shots determine it for p from {low:.1g} to {high:.2g}")
    print(polynomial([5e-4, 2e-3]))
    polynomial.save("polynomial.npz")   # LERPolynomial.load reads it: no circuit and no decoder is needed
```

```text
304 terms up to degree 344; the shots determine it for p from 1e-12 to 0.024
[0.00062966 0.00939176]
```

Its terms are positive numbers times p^K (1 - c₁p)^m₁ (1 - c₂p)^m₂ ..., so no digits are lost. `polynomial.to_sympy()` gives a formula, and `power_coefficients()` the coefficients
of 1, p, p², ... for polynomials of moderate degree. Where the shots do not determine the polynomial, calling it raises a ValueError; `polynomial.covered` lists the good ranges. The polynomial has no error bars: keep
`result`, or its estimates, for those.

## Without a target: the same number of shots for every number of errors

```python
profile = model.sample_profile(decoder, shots_per_weight=2000, max_weight=25, seed=2)
for e in profile.curve([1e-4, 1e-3, 1e-2, 5e-2]):
    note = "" if e.reliable else f"  not reliable: {e.unseen_failure_bound:.0e} may be unseen, {e.missing_probability_mass:.0e} was not sampled"
    print(f"p = {e.p:<7g} {e.ler:.3e} +- {e.standard_error:.1e}{note}")
interval = profile.confidence_bounds(1e-3, confidence=0.95)
print(f"with 95 % confidence between {interval.lower:.3e} and {interval.upper:.3e}")
profile.save("profile.npz")             # GeneralNoiseProfile.load reads it
```

```text
p = 0.0001  2.570e-05 +- 4.2e-08
p = 0.001   2.537e-03 +- 3.1e-05
p = 0.01    1.440e-01 +- 6.3e-03
p = 0.05    1.218e-01 +- 7.0e-02  not reliable: 8e-01 may be unseen, 2e-01 was not sampled
with 95 % confidence between 2.371e-03 and 2.727e-03
```

Histories with few faults are all judged first, with at most as many calls of the decoder as the random shots take (`exact_budget`). Then the same number of shots is taken for each Pauli weight 0, 1, 2, ..., `max_weight`: at least 30, better 1,000 or more, because the standard errors from fewer shots are only guesses.
The Pauli weight is the number of Pauli errors in a shot: XX after a two-qubit gate counts 2, and a flipped record of a result counts 0. `model.weight_distribution(p)` gives the probabilities of the weights; look at it for your largest p to choose `max_weight`.
Without `max_weight` all weights up to 100 are sampled, and larger ones if they have a probability above 1e-12 at `reference_p`. For a p that is much larger than `reference_p` this can be too few; then the estimate says so.
Every estimate comes with two warnings. `missing_probability_mass` is the probability of the weights above `max_weight`, which are not extrapolated. `unseen_failure_bound` says how large the failures that no shot has hit
may be. The estimate is called `reliable` if both together are at most a tenth of it (and if it is not above 1.1, because no rate is). How accurate it is, only the standard error says. An estimate that is not reliable is often right all the same: the shots cannot tell. More shots
for each weight help, and above all a larger `exact_budget`, because then the failures with few faults are not left to chance. `confidence_bounds(p)` is an interval that includes both, for one p that you chose before looking.
For a p far from `reference_p` it is better to sample there: `LinearNoiseModel(model.circuit_at(p), p).sample_profile(...)`. Do not change `reference_p` alone. It says for which p the circuit was written, so another number gives p another meaning.

## Numbers for a table or a plot

```python
import csv
import matplotlib.pyplot as plt

with open("ler.csv", "w", newline="") as file:
    out = csv.writer(file)
    out.writerow(["p", "ler", "lower", "upper"])
    out.writerows([e.p, e.ler, e.lower, e.upper] for e in result.estimates)
with open("counts.csv", "w", newline="") as file:
    out = csv.writer(file)
    out.writerow(["K", "W", "shots", "failures"])   # random shots by number of faults and Pauli weight
    out.writerows(result.joint_counts)

fig, ax = plt.subplots()
p, ler, lower, upper = np.array([[e.p, e.ler, e.lower, e.upper] for e in result.estimates]).T
ax.vlines(p, lower, upper)
ax.loglog(p, ler, "o")
ps = np.geomspace(p[0], p[-1], 100)
ax.loglog(ps, [e.ler for e in result.curve(ps)])
ax.set(xlabel="p", ylabel="logical error rate")
fig.savefig("ler.png")
```

The counts are those of the random shots, which were drawn from a mixture of the requested p, given that there are more than `result.exact_faults` faults. So failures / shots in this table is not a logical error rate.

## What to watch out for

* **All noise is scaled together**, also the conditional probabilities of `ELSE_CORRELATED_ERROR`. A part of the noise that stays constant while p changes cannot be described. Then make one circuit for every p, and one model for each.
* **EM3 is not exactly proportional to p.** `EM3NoiseModel` writes the error of a pair measurement as 31 independent errors of probability (1 - (1-p)^(1/16)) / 2. With
  `reference_p=0.01`, the model's probabilities at 1e-3 are 0.4 % larger than those of EM3 at 1e-3. For exact numbers use `reference_p` = p. SD6, SI1000, SID and `NoiseModel` are proportional to p.
* **One decoder for all p: make it for the smallest one.** L(p) is the rate of the decoder that you pass, at every p. A matching decoder knows the error probabilities of the circuit from which it was made. At high p, three likely errors can be more
  probable than two unlikely ones, at low p they are not. So a decoder made for a high p fails too often at low p, while the other way round hardly anything is lost. Surface code of distance 5 with 5 rounds, SI1000 noise, PyMatching:

  | decoder made for | p = 1e-4 | p = 1e-3 | p = 0.01 |
  |---|---|---|---|
  | p = 1e-4 | 5.3e-07 | 5.3e-04 | 0.243 |
  | p = 0.01 | 3.0e-06 | 7.7e-04 | 0.236 |

  With SD6 noise it is the same (3.9e-06 instead of 5.4e-07 at p = 1e-4). If you want the best decoder for every p, make one run for every p.
* **The decoder must not guess.** It must give the same answer to the same syndrome every time. If a second look at a few failures shows that it does not, you get an error (with `exact_budget=0` a decoder that guesses is allowed). Besides
  `Decoder` you can pass any object with `decode_batch(detectors)`, or a function: they get a bool array [shots, detectors] and return 0 or 1 for [shots, observables].
* **A failure** is a shot in which the answer of the decoder differs from the measured value for any observable.
* **Supported noise:** all Pauli channels of Stim, noisy measurements of every kind, heralded errors, feedback, and `REPEAT` blocks, which are written out (up to 4 million targets in all). Refused, with an error: detectors and observables that are random without noise.
  Coherent errors and leakage are not Pauli noise ([leakage](leakage.md)).
* **Large codes at low p** need too many shots. The [validation](general_noise_validation.md#cost) has numbers. Use the methods for [rare events](rare_events.md) there.
* **High rates** are better done by plain Monte Carlo with Stim. If all logical error rates are above about 1e-4, it is several times faster, for several p, too.

More: [a complete example with 5p for the measurements](gate_scaled_noise_example.md), [the math](general_noise_math.md), [what the intervals say, and why](accuracy_control.md), [comparison with exact answers](general_noise_validation.md).
