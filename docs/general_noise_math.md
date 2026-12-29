# The math of general noise

`LinearNoiseModel` takes a circuit whose noise probabilities are all proportional to one number p. It judges shots once
and gives the logical error rate L(p) for many p. This page derives the formulas. The [guide](general_noise_usage.md)
shows how to use the class, and [accuracy control](accuracy_control.md) says why the intervals of `sample_until_accuracy` hold.

## 1. Histories and their probabilities

The noise of a circuit is split into *locations*: one for every target of a noise instruction, or for every pair of targets
of a two-qubit channel, and one for every measurement with a noise argument. At each location one *outcome* happens:
nothing, or one of several errors. An error is called a *fault*. A *history* h says which outcome happened at every location.

| Instruction | Faults at one location |
|---|---|
| `X_ERROR(q)`, `Y_ERROR(q)`, `Z_ERROR(q)` | 1 |
| `DEPOLARIZE1(q)`, `DEPOLARIZE2(q)` | 3 or 15, equally likely |
| `PAULI_CHANNEL_1(...)`, `PAULI_CHANNEL_2(...)` | 3 or 15, with the given probabilities |
| `M(q)`, `MR(q)`, `MXX(q)`, `MPP(q)`, `MPAD(q)`, ... | 1: the record of the result is flipped |
| `HERALDED_ERASE(q)`, `HERALDED_PAULI_CHANNEL_1(...)` | 4: I, X, Y or Z, always with a herald |
| `E(q)` and the `ELSE_CORRELATED_ERROR(q)` after it | one for each of these instructions |

An argument q in the circuit stands for the probability c p with c = q / `reference_p`. A location that is not a chain of
E and ELSE has one *trial* of rate c, the sum of its arguments. With the shares f_1, f_2, ... of its faults,

```math
P(\text{nothing}) = 1 - c\,p,\qquad P(\text{fault } a) = c\,p\,f_a .
```

In a chain, trial r is made only if none of the trials before it has fired:

```math
P(\text{fault } r) = c_r\,p\,\prod_{s<r}(1-c_s\,p),\qquad P(\text{nothing})=\prod_s (1-c_s\,p).
```

The arguments of `ELSE_CORRELATED_ERROR` are conditional probabilities, and they are scaled with p like all others.

The locations are independent, so P_p(h) is the product over all of them. No probability c p may exceed 1. So p lies between 0 and `max_p`,
which is 1 divided by the largest c.

Two numbers describe the size of a history. K(h) is the number of faults. W(h) is the Pauli weight, the number of
Pauli errors that were inserted: XX from a `DEPOLARIZE2` is one fault of weight 2. A flipped record of a result and a heralded I have
weight 0.

## 2. What a history does

The circuit consists of Clifford operations. A Pauli error, wherever it happens, flips a fixed set of measurement results, and two
errors together flip what only one of them flips. `LinearNoiseModel` refuses circuits in which a detector or an observable is
random without noise. So every fault flips a fixed set of detectors and observables, its *effect*, and a history flips the
sum modulo 2 of the effects of its faults.

The decoder must give the same answer whenever it sees the same detectors. Then every history either fails, F(h) = 1, or not,
F(h) = 0, and

```math
L(p)=\sum_h F(h)\,P_p(h).
```

Since F does not depend on p, L(p) is a polynomial in p.

## 3. One set of shots for all p

Suppose that the histories h_1, ..., h_n are drawn at a reference p₀. Then for every other p

```math
L(p)=\sum_h P_{p_0}(h)\,F(h)\,\frac{P_p(h)}{P_{p_0}(h)}\ \approx\ \frac1n\sum_{i=1}^n F(h_i)\,\frac{P_p(h_i)}{P_{p_0}(h_i)} .
```

The shares f_a cancel in the ratio. What is left depends on few numbers:

```math
\frac{P_p(h)}{P_{p_0}(h)}=\Big(\frac{p}{p_0}\Big)^{K}\ \prod_{c}\Big(\frac{1-c\,p}{1-c\,p_0}\Big)^{m_c},
```

where the product is over the different rates c, and m_c is the number of trials of rate c that were made and did not fire.
So the program stores only K, W and the m_c of each history that it has judged, and how many of them failed.

**The number of errors alone is not enough.** If all rates are equal, the failing share among the histories of weight W does not depend on p,
and it is common to estimate it once and to multiply it by P_p(W). With different rates this is wrong. In the following circuit an
observable is lost if qubit 0 is flipped:

```python
import numpy as np
from scalerqec.Stratified import LinearNoiseModel

circuit = """
    DEPOLARIZE2(0.2) 0 1
    X_ERROR(0.4) 0
    X_ERROR(0.6) 1
    M 0
    OBSERVABLE_INCLUDE(0) rec[-1]
"""
model = LinearNoiseModel(circuit, reference_p=0.2)     # the rates are 1, 2 and 3
decoder = lambda detectors: np.zeros((len(detectors), 1))  # there are no detectors: it always says "not flipped"

p = 0.001
exact = model.enumerate_histories(decoder, p)["ler"]
at_reference = model.enumerate_histories(decoder, 0.2)["conditional_ler"]   # the failing share of every weight at p = 0.2
by_weight = at_reference @ model.weight_distribution(p)
print(f"exact {exact:.7f}, (38 p - 32 p^2) / 15 = {(38 * p - 32 * p**2) / 15:.7f}, by weight {by_weight:.7f}")
```

```text
exact 0.0025312, (38 p - 32 p^2) / 15 = 0.0025312, by weight 0.0021923
```

The second way is 13 % too low, and no number of shots would help.

## 4. All histories with few faults

At low p nearly every shot has few faults, and a good decoder corrects nearly all of them. To sample them is a waste. All histories with
K = 0, 1, 2, ... faults are judged instead, as long as the budget allows. They contribute without any statistical error:

```math
E(p)=\sum_{K(h)\le k_0} F(h)\,P_p(h).
```

Many faults have the same effect, and only the effect matters to the decoder. So it is asked once for every combination of k *effects*
(the same one may occur several times). For Stim's surface code memory of distance 5 with 5 rounds, the 7,049 faults have 1,677
different effects. This makes 1.4 million pairs of effects instead of 25 million pairs of faults. Only the combinations that fail are
written out as histories, with their K, W and m_c. Two faults at the same location exclude each other and are left out.

`exact_budget` is the largest number of decoder calls for this. `sample_until_accuracy` stops earlier if random shots are cheaper
([how it decides](accuracy_control.md#step-1-judge-all-histories-with-few-faults)). If more than a million histories with k faults fail, these are left to the random shots as well:
failures that are so frequent need no enumeration. `exact_faults` in the result is k₀.

## 5. Random histories with at least k faults

The other histories have at least k = k₀ + 1 faults. For `sample_profile` they must have a given weight w as well. Such histories are drawn exactly, without
rejection. For the locations j, j+1, ..., N at the end of the circuit let

```math
Z(j,w,k)=P(\text{their weight is } w \text{ and they have at least } k \text{ faults}).
```

This table is filled from the end of the circuit. With w_a for the weight of fault a,

```math
Z(j,w,k)=P_j(\text{nothing})\,Z(j{+}1,w,k)+\sum_a P_j(a)\,Z(j{+}1,\,w-w_a,\,\max(k-1,0)),
```

starting from Z(N+1, 0, 0) = 1 and Z(N+1, w, k) = 0 otherwise. Now walk through the circuit. Suppose that the locations from j on must still
contribute the weight w and at least k faults. The probability that none of j, ..., i-1 has a fault is

```math
S(i)=\frac{P(\text{nothing at } j,\dots,i-1)\;Z(i,w,k)}{Z(j,w,k)} .
```

S(i) falls from S(j) = 1 as i grows. So one random number u and a binary search for the last i with S(i) ≥ u find the location of
the next fault. (If this is i = N+1, there is no further fault.) The fault a itself is drawn with probabilities proportional to P_i(a) Z(i+1, w-w_a, max(k-1, 0)). Then the search goes on
from i+1 with what is left of w and k. The work grows with the number of faults, hardly with the number of locations. All these numbers
are kept as logarithms, so that weights of probability 1e-400 can be sampled too.

It would be wrong to choose W locations with equal probability. Take two flips with probabilities p and 2p, and ask for histories with
exactly one fault. It is the first one with probability

```math
\frac{p(1-2p)}{p(1-2p)+2p(1-p)}=\frac{1-2p}{3-4p},
```

which is about 1/3, not 1/2, and depends on p.

## 6. The largest likelihood ratio

An interval that holds without knowing the failures that were not seen needs the largest possible ratio P_p(h) / P_a(h), over all histories
with at least k faults, not over those that were drawn. Its logarithm is a sum over the locations. With

```math
r_j(x)=\ln\frac{P_{p,j}(x)}{P_{a,j}(x)}
```

for outcome x at location j, let M_j(m) be the largest sum over the locations 1, ..., j among histories with m faults, where the last value m = k stands
for "k or more". Then M_0(0) = 0, all other M_0(m) are -∞, and

```math
M_j(m)=\max\big\{M_{j-1}(m)+r_j(\text{nothing}),\ M_{j-1}(m-1)+\max_{a} r_j(a)\big\},
```

where for m = k also M_{j-1}(k) + max_a r_j(a) counts. This is the recursion for probabilities with "max" in place of "+" and "+" in place of "×".
M_N(k) is the exact maximum. The same recursion with one more index gives it for every Pauli weight.

If the weight does not matter, no recursion is needed. A fault at location j instead of "nothing" changes the sum by max_a r_j(a) - r_j(nothing), whatever happens elsewhere. So the k faults are where this gain is largest,
and there are more than k only where it is positive. For p ≤ a it never is, and the best history [can be written down](accuracy_control.md#step-3-count-a-failure-with-its-likelihood-ratio-and-know-the-largest-one).

## 7. Equal shots for every Pauli weight

`sample_profile` draws n_w histories for every weight w at the reference p₀, given K > k₀. With Z_w for the probability of this class at p₀,

```math
\hat L(p)=E(p)+\sum_w Z_w\,\frac1{n_w}\sum_{i=1}^{n_w}F(h_i)\,\frac{P_p(h_i)}{P_{p_0}(h_i)} .
```

Every term is right on average, for every p. `standard_error` is the square root of the sum of Z_w² s_w² / n_w, where s_w² is the sample variance of the
terms with this w. Weights above `max_weight` are not extrapolated: `missing_probability_mass` is their probability at p.

**Failures that no shot has hit** are not in the standard error. Suppose that no failure was seen among the histories of weight w with k faults, and that a share q of
the n_w shots should have been such failures. All n_w shots miss them with probability (1 - q)^n_w, which is below exp(-3) = 5 % if q > 3 / n_w. So with 95 %
confidence q is at most 3 / n_w, and their probability at p₀ is at most 3 Z_w / n_w. Let R_k(p) be the largest ratio P_p(h) / P_{p₀}(h) of all histories with k faults (section 6). Then at p these failures add at most

```math
R_k(p)\,\min\Big\{P_{p_0}(W{=}w,K{=}k),\ \frac{3}{n_w}\,Z_w\Big\} .
```

`unseen_failure_bound` is the sum of these over all classes (w, k) without a seen failure. (All k that are larger than in any shot are one class, and for no weight more than its probability at p is counted.) A class also belongs to them if its failures were seen, but count less than a third of the largest possible
ratio on average: then those that count most may be missing. If all n_w shots of a weight have failed, its standard error is 0, although a share of up to 3 / n_w of its histories may not fail; then this share of its
contribution is added as well. An estimate is `reliable` if `unseen_failure_bound` and
`missing_probability_mass` together are at most a tenth of it, and if it is not above 1.1. (Its standard error may still be large. A single shot that hardly ever happens at p₀, but often at p, can make the estimate larger than any probability.) This is a warning light, not a proof: the 95 % are for each class, and in the other classes the standard error is trusted. `confidence_bounds(p)` gives an interval without such gaps. It applies step 4 of [accuracy control](accuracy_control.md) to every weight, with the largest ratio of section 6, divides the
error probability among the weights, and adds the probability of the weights that were not sampled.

`sample_until_accuracy` uses the same ideas with one distribution for all weights and its own shot numbers. For p that were not requested, its `curve` gives a standard error and
the same kind of `reliable`. The `standard_error` of a requested p is given only if 3 / n times the largest possible observation is at most a tenth of the estimate, and is `nan` otherwise.

## 8. The polynomial

Each failing history contributes a positive number times p^K times the product of the (1 - c p)^m_c. Histories with equal K and m_c are added up. So
the estimate is a sum of few positive terms, and `to_polynomial()` returns exactly this sum. It can be evaluated without loss of digits. The powers of p have large coefficients of
alternating sign instead: `power_coefficients(precision=50)` calculates them with as many digits as you want, for polynomials of moderate degree.

The polynomial goes through the whole range from 0 to `max_p`, but the shots determine it only in a part of it: where the estimate is `reliable` and
its standard error is at most a quarter, and at the p for which `sample_until_accuracy` has reached the accuracy. These ranges are `polynomial.covered`. For other p, `polynomial(p)` raises a ValueError, unless you pass `extrapolate=True`.

## 9. Work and memory

* The table of section 5 has (N + 1)(w_max + 1)(k + 1) numbers for `sample_profile`. It is refused above 100 million; use a smaller `max_weight`. For
  `sample_until_accuracy` the number of anchors, at most 100, takes the place of w_max + 1.
* The effects of all faults are read off the fault table of the package's compiled engine. `compile_responses(method="forced")` finds them by one simulation
  with Stim for every fault, which is slow but independent. The tests compare both.
* For every fault only the numbers of the detectors and observables that it flips are stored. With SD6 noise the model of a surface code of distance 13 with 13 rounds takes 90 MB and 3 s of processor time, that of distance 25
  with 25 rounds 600 MB and 12 s. The largest circuit that was run had 340,000 noise locations, and took 1.3 GB. A circuit with more than 4 million targets is refused, and so is one with too long chains
  of `ELSE_CORRELATED_ERROR`: the number of different faults (equal locations count once) times the length of the longest chain can be 50 million.
* Shots with the same weight, the same number of faults and faults of the same rates share one record. If many places have rates of their own, nearly every shot has its own one. So `curve` and `to_polynomial` use all
  records with a failure, but at most 10,000 of the others for every weight. Of the results only `minimum_ess` depends on each of those; for the others it matters only how many shots there were. `sample_until_accuracy`
  does not even keep more than 10,000 records without a failure in all. So ten million shots of a surface code of distance 5 with 959 different rates take 0.4 GB.
* The decoder takes most of the time in nearly all runs.
