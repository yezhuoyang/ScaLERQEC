# Logical error rates to a requested accuracy

`LinearNoiseModel.sample_until_accuracy` takes shots until the logical error rate is known to the accuracy that you
ask for, at every value of p that you name. This page says what the resulting intervals mean, and why. How to
use the method in a study is explained in the [guide to general noise](general_noise_usage.md).

**The rate is measured, not proved.** These are confidence intervals: with probability 1 - `confidence`, one of them misses the
truth. A bound that no chance can break needs [a derivation](claims.md#a-theorem).

```python
import stim
from scalerqec import SI1000NoiseModel
from scalerqec.decoding import Decoder
from scalerqec.Stratified import LinearNoiseModel

ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
circuit = SI1000NoiseModel(1e-4).apply(ideal)
model = LinearNoiseModel(circuit, reference_p=1e-4)
result = model.sample_until_accuracy(Decoder(circuit), [1e-4, 1e-3], relative_error=0.1, confidence=0.99, max_seconds=60, seed=1)
print(result.status)
for e in result.estimates:
    print(f"p = {e.p:g}: {e.ler:.3e}, between {e.lower:.3e} and {e.upper:.3e}")
```

```text
accuracy_met
p = 0.0001: 2.560e-05, between 2.541e-05 and 2.587e-05
p = 0.001: 2.474e-03, between 2.322e-03 and 2.683e-03
```

## What the result says

Let p_1, ..., p_M be the values that you asked for, and L(p) the logical error rate of this circuit with this decoder:
the probability that the answer of the decoder differs from the measured value for at least one observable. The noise is the p-family of the circuit: every
probability in it is multiplied by p / `reference_p`.

1. **All intervals hold together.** With probability at least `confidence`, L(p_j) lies between `lower` and `upper` for
   every j. This is so for every run, whatever its status is and whatever made it stop.
2. **A run that says `accuracy_met` is as accurate as you asked.** The probability that a run says so although
   |`ler` - L(p_j)| > `absolute_error` + `relative_error` * L(p_j) for some j is at most 1 - `confidence`.

"Probability" refers to the random numbers of the run. Nothing is assumed about the size of L, about a normal
distribution, or about failures that no shot has hit.

| `status` | Meaning |
|---|---|
| `accuracy_met` | statement 2 applies |
| `budget_exhausted` | `max_shots` or `max_seconds` was reached. The intervals hold, but are wider than you asked for |
| `numerical_limit` | L is perhaps below 1e-290, or the accuracy is below the resolution of floating-point numbers |
| `inconsistent_bounds` | two intervals for the same rate do not overlap. The usual reason is a decoder that changes during the run. The interval that is returned has both of them in it, but do not use the numbers |

`result.reason` says the same in a sentence. `to_polynomial()` refuses a run without `accuracy_met`, unless you pass
`allow_unconverged=True`.

## What it does not say

* **Nothing about other p.** `result.curve(ps)` and the polynomial give estimates everywhere, with standard errors
  and with a mark where they are of no use, but `confidence` does not hold for them. Ask for the p that you want to publish.
* **Nothing about parts of L**, such as the counts per number of faults or `weight_polynomial`.
* **Nothing if you choose after looking.** The circuit, the decoder, the p and the accuracy must be fixed before the run.
  A run that is repeated with other seeds until the answer looks right proves nothing. For m runs that shall all be
  right, use the confidence 1 - (1 - `confidence`) / m in each of them.
* **Not "99 % of the runs that finish are right".** Statement 2 is about all runs. If your limits let only one run in a
  hundred finish, this one may be the unlucky one.
* **Nothing about the input.** The noise model may not describe your hardware, and the decoder may have been built for
  another circuit. L(p) is the rate of the decoder that you pass, the same one for all p.
* **Nothing about bugs.** For that there is the [comparison with exact answers](general_noise_validation.md).

## How it works, and why it is right

A *history* h says what happened at every noise location of the circuit: nothing, or one of the possible errors, a
*fault*. K(h) is the number of faults. The circuit consists of Clifford operations and its detectors and observables are
fixed without noise. So the history determines which of them are flipped, and also F(h), which is 1 if the answer of
the decoder differs from the measured value for an observable, and 0 if not. With P_p(h) for the probability of the history at p,

```math
L(p) = \sum_h F(h)\,P_p(h).
```

How P_p(h) and the other probabilities below are calculated is explained in
[the math of general noise](general_noise_math.md).

### Step 1: judge all histories with few faults

For some number k₀, all histories with at most k₀ faults are given to the decoder, without any sampling. This splits

```math
L(p) = E(p) + R(p),\qquad E(p) = \sum_{K(h)\le k_0} F(h)\,P_p(h),\qquad R(p) = \sum_{K(h)>k_0} F(h)\,P_p(h).
```

E(p) is known, and 0 ≤ R(p) ≤ S(p), where S(p) is the probability of more than k₀ faults, which is known too.

The program finds k₀ step by step. The histories with one more fault are judged as long as this takes fewer calls of the decoder than
the random shots that they save, or if the accuracy needs more than `max_shots` shots without them. Before a step of more than 5,000 calls a *pilot* finds out: random histories, a tenth of the number that seems
to be necessary, but not many more than 10,000, and not longer than a tenth of the time. `exact_budget`, half of `max_seconds` and a million failing histories in one step are the limits. So k₀ may depend on chance and on the clock. That does no harm: it is
fixed before the first shot that counts below, and the shots of the pilot are thrown away. Everything that follows is true for any fixed k₀.

Here the decoder is asked only once for all histories in which the same effects come together. So it must always give the same answer to the same syndrome. As a test, up to 64 failures of every step are judged a second time, and another answer ends the run
with an error. With `exact_budget=0` this part is left out (k₀ = -1), and the proof also holds for a decoder that guesses: F(h) is then the probability that its answer differs from the measured value.

### Step 2: draw the other histories from one distribution for all p

Some of the requested p are chosen as *anchors* a_1, ..., a_J, with positive *shares* s_1, ..., s_J that add up to 1. A random history is drawn by
choosing an anchor, number i with probability s_i, and then a history from the noise at this anchor, given that there are more than k₀ faults. So its
probability is

```math
q(h) = \sum_{i=1}^J s_i\,\frac{P_{a_i}(h)}{S(a_i)}\qquad\text{for } K(h)>k_0 .
```

The largest requested p is always an anchor, because an anchor can only serve p that are not larger (step 3). Which others are needed, at most 100 in all, and
how often each of them is drawn, is estimated from a pilot, so that few shots are enough for all p together. This choice, too, is fixed before the first shot that counts.
Whether it is a good one decides only about the number of shots. Everything that follows is true for any anchors and shares of this kind.

### Step 3: count a failure with its likelihood ratio, and know the largest one

For every requested p the observation is

```math
Y_p(h) = F(h)\,\frac{P_p(h)}{q(h)}.
```

Its mean over the random histories is the sum of q(h) Y_p(h) over all h, which is R(p). It is never negative, and never
larger than a number B(p) that is known before the first shot. To see this, take an anchor a ≥ p with the share s. No term of q is negative, so
q(h) ≥ s P_a(h) / S(a), and therefore

```math
Y_p(h)\ \le\ \frac{S(a)}{s}\,\max_{K(h)>k_0}\frac{P_p(h)}{P_a(h)} .
```

The maximum is over all histories, not over those that were seen. It can be written down, because the ratio is a product over the *trials*. A trial is something that happens with a
probability c p: every noise location is one trial, except that a chain of `E` and `ELSE_CORRELATED_ERROR` has several, each of which is made only if none before it has happened.

* In the history without faults, every trial contributes the factor (1 - c p) / (1 - c a), which is at least 1.
* A fault at a trial of rate c has the factor p / a instead. So it multiplies the ratio by g(c) = (p / a) (1 - c a) / (1 - c p). This is at most 1, because p ≤ a, and it falls when c grows.
* In a chain, the trials after the fault are not made, so their factors are lost, too. Let c be the rate of the last trial of the chain. A fault there multiplies the ratio by g(c). A fault at an
  earlier trial brings p / a as well, and it takes away three kinds of factors: its own, that of the last trial, and those between them. So it multiplies the ratio by at most g(c).

So every fault makes the ratio smaller, or leaves it as it is. It is largest for exactly k₀ + 1 faults, each at the last trial of its location, at the k₀ + 1 locations where the rates of these trials
are smallest. The program calculates the ratio for this one history.

B(p) is the smallest of these bounds, for all anchors a ≥ p. If p is an anchor itself, the ratio is 1 for a = p, and B(p) ≤ S(p) / s.

If a trial is certain at a, which can only be so if a is the largest p that the circuit allows, then a history without this fault cannot be drawn there, and the bound for all smaller p is infinite. Such an
anchor serves only itself, and the largest of the other requested p is an anchor, too. Wherever B(p) is finite, every history that can happen at p can be drawn.

### Step 4: an interval after n shots

X = Y_p / B(p) lies between 0 and 1 and has the mean μ = R(p) / B(p). Let n be fixed, m be the average of n
independent values of X, and v their sample variance (with n - 1 in the denominator). There are two intervals for μ, and
each one misses with probability at most η.

**Chernoff.** The exponential function is convex, so exp(λx) ≤ 1 - x + x exp(λ) for 0 ≤ x ≤ 1. Therefore
the mean of exp(λX) is at most 1 - μ + μ exp(λ), as if X were 0 or 1. With Markov's inequality, for z ≥ μ,

```math
P(m\ge z)\ \le\ \min_{\lambda\ge0}\Big(e^{-\lambda z}(1-\mu+\mu e^{\lambda})\Big)^{n} = e^{-n D(z,\mu)},\qquad
D(z,\mu)=z\ln\frac z\mu+(1-z)\ln\frac{1-z}{1-\mu},
```

and the same for P(m ≤ z) with z ≤ μ. D(z, μ) is zero at z = μ and grows on both sides. So D(m, μ) > t means that m is
beyond one of two points z with D(z, μ) = t, and each of these two events has probability at most exp(-nt). With
t = ln(2/η) / n both together have probability at most η. The interval consists of all μ with

```math
D(m,\mu)\le\frac{\ln(2/\eta)}{n}.
```

If no shot fails, m = 0, and the interval ends at μ = 1 - (η/2)^(1/n): it says what "no failure in n shots" is worth.

**Bernstein with the measured variance** (Maurer and Pontil 2009, theorem 4, [arXiv:0907.3740](https://arxiv.org/abs/0907.3740)):

```math
|m-\mu|\ \le\ \sqrt{\frac{2v\ln(4/\eta)}{n}}+\frac{7\ln(4/\eta)}{3(n-1)} .
```

To check it, write V for the true variance and ℓ = ln(4/η). Bennett's inequality says that
μ - m ≤ √(2Vℓ/n) + ℓ/(3n), except with probability exp(-ℓ) = η/4. Theorem 10 of the same paper says that
√V ≤ √v + √(2ℓ/(n-1)), except with probability η/4. Put together, with n - 1 in place of n in the small terms,
μ - m ≤ √(2vℓ/n) + (2 + 1/3) ℓ/(n-1). The other side is the same for 1 - X. So the exceptions have at most the probability η together.

The first interval is the better one if hardly any shot fails, the second one if all observations are nearly alike. Each of them
gets η = δ/2, and the interval in use is where they overlap. It misses μ with probability at most δ.

### Step 5: look often, and stop whenever you like

An interval for a fixed n cannot be used to stop as soon as it looks good: who looks a hundred times, each time with
an error probability of 1 %, will be deceived sooner or later. So the numbers of shots at which the program looks are fixed beforehand:
32, 40, 50, 63, ..., each 1.25 times the one before, rounded up, and at last `max_shots`. Let T be the number of these looks (58 with the default limit of
10,000,000 shots), and M′ the number of requested p that need samples. Every single interval gets

```math
\delta=\frac{1-\text{confidence}}{T\,M'} .
```

There are T M′ intervals, one for every look and every p. Whether the interval of look i misses depends only on the first n_i shots,
so all of them are defined even if the run stops before. The probability that any of them misses is at most the sum of
their δ, which is 1 - `confidence`. If none of them misses, then it does not matter after which look the run stops, or
why: because the accuracy is reached, because the time is over, or because of anything else that depends on the shots.
(Shots after the last complete look are not used.)
It is also right to use the overlap of the intervals of all looks so far, which is what the program does.

### Step 6: from the interval for R to the result

Let [low, high] be this overlap for μ, times B(p), with `high` at most S(p). The program calculates

```text
estimate = E(p) + B(p) m
lower    = E(p) + low
upper    = E(p) + high
```

If none of the intervals misses, then lower ≤ L(p) ≤ upper for all requested p. That is statement 1. The run ends with
`accuracy_met` as soon as, for every requested p,

```text
max(estimate - lower, upper - estimate) <= absolute_error + relative_error * lower
```

Then |estimate - L(p)| is at most the left side, because L(p) lies between `lower` and `upper`, and the right side is at most
`absolute_error` + `relative_error` * L(p). That is statement 2.

`ler` is this estimate, with one exception. Now and then the estimate lies outside of the interval, which is the overlap of all looks, while m is the average at the last one. Then
`ler` is the nearer end of the interval, which cannot be farther away from L(p). The polynomial keeps the estimate itself. So statement 2 is true for both.

The argument does not need that the estimate is right on average. For a fixed number of shots it is.
For a run that stops when the accuracy is reached, the average can differ slightly from L(p).

### Rounding

All this is calculated with floating-point numbers of 16 digits, and not with interval arithmetic. Probabilities are sums of
positive terms, so errors stay small: compared with a calculation with 50 digits, they were below 2e-12 (relative) for circuits with up to 27,000 noise locations, and below 1e-11 for one with 175,000. To be safe, `lower` is
multiplied by 1 - 1e-11 and `upper` by 1 + 1e-11. (For still larger circuits the errors could be larger than that. But these need random shots, and then the intervals are wider by many orders of magnitude.) Numbers below 1e-290 are not told from zero: if E(p) or S(p) is so small but not zero, the interval is made 1e-290 wider on both sides. If that
is more than the error that you allow, the status is `numerical_limit` and the interval is [0, 1].

## What it costs

If hardly any observation is large, the Chernoff interval has the half-width √(2μ ln(4/δ)/n). So the relative error r needs at least

```math
n\ \approx\ \frac{2\ln(4/\delta)}{r^2}\cdot\frac{B(p)\,R(p)}{L(p)^2}
```

shots. With the default options and one requested p, 2 ln(4/δ) is 20 and B = S. So an error of 10 % needs 2,000 S(p) R(p) / L(p)² shots. Real runs take up to about 1.5 times as many, because the error is compared with 10 % of the
`lower`, and because a run can only end at a look. There are two cases:

* At high p every shot has many faults, and the exact part contributes nothing: S = 1 and R = L. This makes 2,000 / L(p) shots; real runs took 3,000 / L(p) on average at L = 0.01, and fewer at larger L. Plain Monte Carlo needs 664 / L(p) shots for a normal 99 % interval of ± 10 %, if you
  know the right number beforehand. So these intervals, which hold without any assumption, cost a factor of four to five with the default options, of about six with `relative_error=0.3`, and of about eight with `confidence=0.9`.
* At low p the exact part helps. Let t be the smallest number of faults that can cause a failure. Then L(p) goes like p^t and S(p) like p^(k₀+1). If the exact part reaches
  k₀ = t - 1, the number of shots stops growing when p goes down. If it reaches t, the number falls. If it does not get so far, the number of shots grows like p^(k₀+1-t), which is still slower than the p^(-t) of plain Monte Carlo.

If you ask for several p, neighbours share an anchor and its shots. In 14 tests with surface codes of distance 3 and 2 to 20 values of p, one run took 0.2 to 1.4 times as many shots as separate runs for every p together:
the more values, the greater the saving.

Measured numbers are in [the validation](general_noise_validation.md#cost). In short: where failures are frequent, plain Monte Carlo is cheaper, for several p, too. This method pays for low rates that the exact
part reaches, above all for many p at once, and where the interval must hold without any assumption about failures that were not seen. For codes of large distance at low p it takes too many shots: t is large, and k₀ stays small, because a large circuit has many possible faults. Then use one of the
methods for [rare events](rare_events.md), whose error bars are statistical.
