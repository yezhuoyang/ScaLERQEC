# Claims about a number, and when they hold

A logical error rate is an answer. A paper, a design review or a test suite needs more: what was claimed, what exactly was tested, and whether the numbers
decide it. `Test` puts these together: a program with its noise and its decoder, and what is claimed about them.

```python
from scalerqec import SD6NoiseModel, Test, codes

circuit = codes.surface_code(5).memory(rounds=5)
test = Test("Memory", circuit, SD6NoiseModel(0.0003), claims="P[fail] <= 1e-5 by measure")
test.measure(seconds=30)
print(repr(test))
```
```text
test Memory ⊨ ℙ[fail] ≤ 10⁻⁵ by measure
-- ℙ[fail] ≤ 10⁻⁵ by measure   CONFIRMED: ℙ[fail] ≈ 8.5·10⁻⁶ (7.7 to 9.4)
-- .review says what was tested, print(…) shows the program
```

`measure` takes the options of [`logical_error_rate`](automatic.md) and returns its answer, which stays in `test.answer`: `test.answer.diagnose()` shows why the
circuit fails. `=` before a number means that it was computed, without a statistical error, and `≈` that it was measured, with its 95 % interval.

## The review

`test.review` is one page for a person who has to decide whether to believe the number.

```text
Memory
1. The program      a circuit with 120 detectors and 1 observable. No specification yet
2. The code         not named: nothing here says which one it is
3. The noise        SD6NoiseModel, p = 0.0003. Faults do not depend on each other. No specification yet
4. The decoder      PyMatching 2.4.0. It uses 72 of the 120 detectors. It knows the noise of the test. No
                    specification yet
5. A failure is     a wrong value of the observable after the correction. Nobody has proved that this is what the
                    program is for
6. ℙ[accept]        = 1: nothing is discarded
7. ℙ[fail]          ≈ 8.5·10⁻⁶ (7.7 to 9.4), measured with stratified sampling: 116,593 shots, seed 0, 2026-12-27,
                    ScaLERQEC 1.4.0. Checked by Monte Carlo: ≈ 8.3·10⁻⁶ (5.3 to 12.9). Checked by the ladder: ≈
                    8.2·10⁻⁶ (6.9 to 9.9). Checked by min_weight: ≈ 7.8·10⁻⁶ (6.8 to 9.1). Checked by Monte Carlo at
                    5.85 times the noise: ≈ 1.44·10⁻³ (1.25 to 1.65)
8. The claims       ℙ[fail] ≤ 10⁻⁵ by measure   CONFIRMED: ℙ[fail] ≈ 8.5·10⁻⁶ (7.7 to 9.4)
                    A claim is decided with the 99.9 % interval. Those shown here are of 95 %
Proved in Lean      the formulas for the rates of the noise; the law of the shots, and the C code of the inner loops
                    that draws them; that stratified sampling is unbiased
Only tested         what every error flips in this circuit (verified/tools/certify.py in the repository can prove
                    it); the C++ and Python around it; the random numbers; the error bars
Compared            every answer of the decoder with the true values: it needs no trust
Assumed             a machine has this noise
```

The last lines depend on the method and on the kind of program: they say which part of [what is verified](how_it_works.md#what-is-proved-and-what-is-only-tested)
this number rests on. If shots are discarded, line 6 says how many are kept with the noise and without it: a test that discards everything can claim anything.

## What can be claimed

| Claim | About |
|---|---|
| `P[fail] <= 1/100 by measure` | the probability that a shot fails, among those that are not discarded: the logical error rate |
| `P[accept] >= 1/2 by measure` | the share of the shots that are not discarded |
| `P[given up] <= 1e-6 by measure` | the share of the shots in which a `while` has reached its limit |
| `E[attempts] <= 1.02 by measure` | the mean of what the program counts with `c.count("attempts")`, over all shots, also the discarded ones |
| `1e-3 <= P[fail] <= 2e-3 by measure` | two limits |
| `P[fail] = 3.1e-3 +- 4% by measure` | a published number, and how far from it the truth may be. `+- 1/10000` is an absolute error |

On a page the signs are `ℙ`, `𝔼`, `≤`, `≥` and `±`; both spellings can be typed. Several claims stand in one text with commas, or in a list. `by measure` says that a
measurement is enough for this claim. Without it, only a proof is, and the claim stays OPEN.

```python
print(test.claim("P[fail] <= 5e-6 by measure"))
print(test.claim("P[fail] <= 8.5e-6 by measure"))
```
```text
ℙ[fail] ≤ 5·10⁻⁶ by measure   REFUTED: ℙ[fail] ≈ 8.5·10⁻⁶ (7.7 to 9.4)
ℙ[fail] ≤ 8.5·10⁻⁶ by measure   OPEN: ℙ[fail] ≈ 8.5·10⁻⁶ (7.7 to 9.4). This does not decide it: a longer run can
```

`assert test.confirmed` is a line for a test suite: all claims are CONFIRMED.

## When a claim gets its word

| Word | When |
|---|---|
| CONFIRMED | the 99.9 % interval is inside of the limits, or the computed number is |
| REFUTED | the 99.9 % interval is outside of the limits, or the computed number is |
| OPEN | everything else, and the text says why |

The interval for this is wider than the one that you see, for two reasons.

- **Many claims.** All claims about one number are decided with the same interval. It contains the truth in 999 of 1000 tests, and then none of them has a wrong word, however many there
  are, and also if somebody writes them after a look at the number.
- **Many runs.** Who measures again until a claim has the word that he wants would find it some day. So run k of the same `Test` leaves only the part 1/(k (k + 1)) of the
  probability 1/1000 for each side: the second run decides with 99.97 %, the third with 99.98 %. If a limit is exactly the truth, then *all* runs together say CONFIRMED with a probability of at most
  1/1000, and the same is true of REFUTED. A new `Test` begins to count again, so say in a paper how often you have looked.

For Monte Carlo and rare failures the interval is that of Poisson's law. Other methods have a standard error, and the interval counts as if so many equal events had been seen as give this
error. We have tried it on a surface code whose logical error rate can be computed: the 99.9 % interval of plain Monte Carlo has missed it in 18 of 20,000 runs, that of stratified sampling in 3 of
4000, and that of the ladder in 0 of 3000.

## Programs with `if` and `while`

```python
from scalerqec import dynamic

@dynamic(most=20)
def cat(c):                                  # a cat state, prepared again until its check passes
    bad = True
    while bad:
        c.count("attempts")
        bad = c("R 0 1 2 3 4\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nCX 1 2\nTICK\nCX 2 3 0 4\nTICK\nCX 3 4\nTICK\nM 4")
    c.fail(when=c("MPP[ideal] X0*X1*X2*X3"))

claims = ["E[attempts] <= 1.02 by measure", "P[given up] <= 1e-9 by measure", "P[fail] <= 0.01"]
test = Test("Cat", cat, SD6NoiseModel(0.001), claims=claims)
test.measure(seconds=5)
print(repr(test))
```
```text
test Cat ⊨ 𝔼[attempts] ≤ 1.02 by measure,
        ℙ[given up] ≤ 10⁻⁹ by measure,
        ℙ[fail] ≤ 0.01
-- 𝔼[attempts] ≤ 1.02 by measure   CONFIRMED: 𝔼[attempts] = 1.014
-- ℙ[given up] ≤ 10⁻⁹ by measure   CONFIRMED: ℙ[given up] = 1.02·10⁻³⁷
-- ℙ[fail] ≤ 0.01   OPEN: ℙ[fail] = 8.62·10⁻³, which is no proof, and the claim does not say 'by measure'
-- .review says what was tested, print(…) shows the program
```

For a small program all paths, results and faults are added up, so all its numbers are computed. For a larger one they are measured, and the means get a tenth of the time more.
[Circuits that decide](dynamic.md) says how such programs are written.
