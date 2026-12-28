# Claims about a number, and when they hold

A logical error rate can be **proved**, without a single sample, or **measured** and compared with a claim. A small code first, where you can follow every step by
hand.

## A theorem about the final state

```python
from scalerqec import theorem

three = theorem("""
code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

def Wait (q : Rep3) : (q : Rep3, d : 𝔹^2)
     ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
  for i ∈ {0..1} { d[i] ← M(S[i](q)) } ;
  return q, d

noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {X : p} ; joint ↦ nothing

-- For a repetition code: detector d compares the qubits d and d + 1, and the logical operator is read on
-- qubit 0. T[i] is 1 if qubit i has flipped.
decoder Majority (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = g.detectors + 1               -- G(g) says which code this is
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0) ≔ {
  x ← 0 ; w ← 0 ;
  for d < g.detectors
      invariant x = T[0] ⊕ T[d]                          -- whether qubit d differs from qubit 0
      invariant w = Σ 1 ≤ i < d + 1, (T[0] ⊕ T[i]) {     -- how many of the qubits up to d do
    x ← x ⊕ s[d] ; w ← w + x
  } ;
  return w > g.detectors − w                             -- most of them do: then qubit 0 has flipped
}

theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
""")
print(three.proof)
```
```text
theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
  ○ proof for every x and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-27), not checked here

  E ≔ Z̄(q) ≠ (−1)^(x ⊕ c)
  T ≔ the errors that happen, out of X(q[0]), X(q[1]), X(q[2]), each with probability p, independent
  |T| ≔ the number of errors in T
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes the sign of Z̄(q), otherwise 0
  g ≔ the graph of these errors: a vertex for each bit of d, an edge for each error that flips something

  1  { q : Rep3, Z̄(q) = (−1)^x }
       q, d ← Wait(q) with errors T
     { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) }                           by H-flow, computed by the kernel
  2  ∀ T, |T| ≤ 1: { s = ∂T } Majority { c = L(T) }               by H-decoder, the proof of Majority
  3  ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³                             by H-sum
  4  ℙ[E] ≤ ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³                      by H-promise, lines 1, 2 and 3
  5  A ≔ X(q[0])·X(q[1])·X(q[2]) = X̄(q);
     for every T: ∂(T·A) = ∂T, L(T·A) ≠ L(T), |T·A| = 3 − |T|     by H-opposite, computed by the kernel
  6  for every decoder: ℙ[E] ≥ ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³   by H-twins, lines 1, 3 and 5: the smaller one of ℙ[T] and ℙ[T·A]
  7  ℙ[E] = 3·p² − 2·p³                                           by H-both, lines 4 and 6
  ∴  { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }                   by Born's rule, line 7

  Wait       ○ proved   used: its lines, not its specification
  Flip       ○ proved   used: its places and rates
  Majority   ○ proved   used: ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }; not used: total
```

The last line is the theorem: for every state with Z̄(q) = (−1)^x at the beginning and every p up to 1/2, this is the probability of the event at the end. The
decoder is used only in line 2, through its specification. So any other decoder with this specification has the same theorem, and line 6 is true for every decoder.

Two checks beside it, which are no proofs: `three.table` shows all 8 cases, and `logical_error_rate` measures the event. Each shot runs the program with the noise,
gives d to the decoder, and compares at the end.

```python
from scalerqec import logical_error_rate

print(logical_error_rate(three, p=0.1, x=1, rel_err=0.005))
```
```text
ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] for p = 0.1 and x = 1
  measured  0.0281, 95 % interval 0.0278 to 0.0283, 2,080,768 shots
  proved    0.028 = 3·p² − 2·p³
```

## The same for five qubits

Now the input is any state: q is entangled with a qubit r that has no noise. The event says both bases, and the rate lies between two ends.

```python
five = theorem("""
code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩

def Wait (q : Five) : (q : Five, d : 𝔹^4)
     ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..3} ≔
  for i ∈ {0..3} { d[i] ← M(S[i](q)) } ;
  return q, d

noise Depolarize (p : ℝ) ⊨ p ≤ 3/4, independent, local, Pauli, at round = p ≔
  at round ↦ depolarize(p) ; joint ↦ nothing

-- For a code that corrects one error, with up to 32 checks. Each edge of the graph is an error, such as
-- X on qubit 2, and g.ends has the checks that see it.
decoder Lookup (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, |T| ≤ 1 ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.detectors ≤ 32 ∧ ∀ e < g.edges, g.ends[e] ≠ ∅ ∧ ∀ f < e, g.ends[e] ≠ g.ends[f] ≔ {
  out ← 0 ; seen ← 0 ;
  for d < g.detectors
      invariant seen = Σ i < d, (s[i] << i) { seen ← seen + (s[d] << d) } ;
  for e < g.edges
      invariant out = ⊕ f < e, T[f]·g.flips[f] {
    own ← 0 ;
    for d ∈ g.ends[e]
        invariant own + (Σ i ∈ rest, (1 << i)) = Σ i ∈ g.ends[e], (1 << i) { own ← own + (1 << d) } ;
    if own = seen { out ← g.flips[e] }
  } ;
  return out
}

theorem FiveMemory (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/3, { q : Five, r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) }
    ↦ { 10·p²·(1 − p)³ ≤ ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 10·p² }
  ≔ q, d ← Wait(q) ∥ Depolarize(p) ∥ c ← Lookup(d)
""")
print(five.proof)
```
```text
theorem FiveMemory (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/3, { q : Five, r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) }
    ↦ { 10·p²·(1 − p)³ ≤ ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 10·p² }
  ≔ q, d ← Wait(q) ∥ Depolarize(p) ∥ c ← Lookup(d)
  ○ proof for every p with 0 ≤ p ≤ 1/3 recorded (Lean 4.29.1, 2026-12-27), not checked here

  E ≔ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r)
  T ≔ the errors that happen, at most one of X, Y, Z on each of q[0], …, q[4], each with probability p/3, independent on different qubits
  |T| ≔ the number of errors in T
  ∂T ≔ the bits of d that T flips
  L(T)[0] ≔ 1 if T changes the sign of X̄(q)·X(r), otherwise 0
  L(T)[1] ≔ 1 if T changes the sign of Z̄(q)·Z(r), otherwise 0
  g ≔ the graph of these errors: a vertex for each bit of d, an edge for each error that flips something

  1  { q : Five, r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) }
       q, d ← Wait(q) with errors T
     { d = ∂T, X̄(q) = (−1)^L(T)[0]·X(r), Z̄(q) = (−1)^L(T)[1]·Z(r) }                    by H-flow, computed by the kernel
  2  ∀ T, |T| ≤ 1: { s = ∂T } Lookup { c = L(T) }                                      by H-decoder, the proof of Lookup
  3  ℙ[ |T| > 1 ] = 10·p²·(1 − p)³ + 10·p³·(1 − p)² + 5·p⁴·(1 − p) + p⁵                by H-sum
  4  ℙ[E] ≤ ℙ[ |T| > 1 ] = 10·p²·(1 − p)³ + 10·p³·(1 − p)² + 5·p⁴·(1 − p) + p⁵         by H-promise, lines 1, 2 and 3
  5  ℙ[E] ≤ 10·p²                                                                      by H-weaken, line 4
  6  ∀ T, |T| = 2: ∃ T', |T'| = 1, ∂T' = ∂T, L(T') ≠ L(T);
     at most 6 such T have the same ∂T                                                 by H-groups, computed by the kernel
  7  ℙ[ |T| = 2 ] = 10·p²·(1 − p)³                                                     by H-sum
  8  for every decoder: ℙ[E] ≥ ℙ[ |T| = 2 ] = 10·p²·(1 − p)³                           by H-twins, lines 1, 6 and 7: for each ∂T, together at most ℙ[T']
  ∴  { 10·p²·(1 − p)³ ≤ ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 10·p² }   by Born's rule, lines 5 and 8

  Wait         ○ proved   used: its lines, not its specification
  Depolarize   ○ proved   used: its places and rates
  Lookup       ○ proved   used: ∀ T, |T| ≤ 1 ∧ G(g): { s = ∂T } ↦ { c = L(T) }; not used: total
```

:::{dropdown} Details: other claims, and what you have to trust
**How to find such a proof.** Run the decoder, look at the table, search for errors with the same ∂T: everything is allowed while you look for the specification
and for the two ends. The proof is the derivation, and nothing in it comes from a run or from a search.

**What else a text can say.** `ℙ[ … ] ≤ …`, `≥ …`, or both. An event compares operators or bits with `=` and `≠`, and joins such comparisons with ∧, ∨ and ¬. `let E ≔ …`
gives it a short name. In this version the program only measures operators whose value the first part `{ … }` fixes, the noise is the same at every place, and
the decoder promises something about |T|. For everything else the answer is that there are no proof rules yet.

**The status.** `✓ proved`: your Lean has checked it. `○ proof … recorded`: Lean has checked this very text before, and the record came with the package.
`✗ NOT PROVED` gives the reason. `✗ REFUTED` gives a p for which the exact sum over all cases is another number.

**What you have to trust.** The kernel of Lean 4.29.1, and the definitions in `verified/prob/LogicalQ/Experiment.lean`: what the final state is, and what ℙ of an event is
(Born's rule). Lean prints the theorem and the lines 1, 2, … from these definitions, and compares them with the text above. The three lines about the parts, and the
reasons on the right, are written by Python. That a machine has this noise is an assumption.

**Complete.** For every finite list of independent errors, every value of p and every decoder that always answers, each true statement ℙ[E] ≤ q, ≥ q or = q has a
derivation with these rules (`Derives.complete`).
:::

## A claim that is measured

A paper, a design review or a test suite needs more: what was claimed, what exactly was tested, and whether the numbers
decide it. `Test` puts these together: a program with its noise and its decoder, and what is claimed about them.

```python
from scalerqec import SD6NoiseModel, Test, codes

circuit = codes.surface_code(5).memory(rounds=5)
test = Test("Memory", circuit, SD6NoiseModel(0.0003), claims="P[fail] <= 1e-5 by measure")
test.measure(seconds=30)
print(test.brief)
```
```text
test Memory ⊨ ℙ[fail] ≤ 10⁻⁵ by measure   -- CONFIRMED: ≈ 8.5·10⁻⁶ (7.7 to 9.4)
-- fail ≔ L ≠ c: an observable L at the end is not what the decoder answers, c
-- .review says what was tested, print(…) shows the program
```

`measure` takes the options of [`logical_error_rate`](automatic.md). What it has found is in `test.answer`: `test.answer.diagnose()` shows why the circuit
fails. `=` before a number means that it was computed, without a statistical error, and `≈` that it was measured, with its 95 % interval. In Python and Jupyter the
name `test` alone shows these lines, too, and `print(test)` shows the whole test.

## The review

`test.review` is one page for a person who has to decide whether to believe the number.

```text
Memory
1. The program      a circuit with 120 detectors and 1 observable. No specification yet
2. The code         not named: nothing here says which one it is
3. The noise        SD6NoiseModel, p = 0.0003. Faults do not depend on each other. No specification yet
4. The decoder      PyMatching 2.4.0. It uses 72 of the 120 detectors. It knows the noise of the test. No
                    specification yet
5. A failure is     L ≠ c: the observable L at the end is not what the decoder answers, c. Nobody has proved that
                    this is what the program is for
6. ℙ[accept]        = 1: nothing is discarded
7. ℙ[fail]          ≈ 8.5·10⁻⁶ (7.7 to 9.4), measured with stratified sampling: 116,593 shots, seed 0, 2026-12-27
                    04:37, ScaLERQEC 1.4.0. Checked by Monte Carlo: ≈ 7.7·10⁻⁶ (4.9 to 12.0). Checked by the ladder:
                    ≈ 9.6·10⁻⁶ (8.0 to 11.7). Checked by min_weight: ≈ 7.7·10⁻⁶ (6.6 to 9.0). Checked by Monte Carlo
                    at 5.56 times the noise: ≈ 1.12·10⁻³ (0.98 to 1.29)
8. The claims       ℙ[fail] ≤ 10⁻⁵ by measure   CONFIRMED: ≈ 8.5·10⁻⁶ (7.7 to 9.4)
                    A claim is decided with the 99.9 % interval. Those shown here are of 95 %
Proved in Lean      the formulas for the rates of the noise; the law of the shots, and the C code of the inner loops
                    that draws them; that stratified sampling is unbiased
Only tested         what every error flips in this circuit (verified/tools/certify.py in the repository can prove
                    it); the C++ and Python around it; the random numbers; the error bars
Compared            every answer of the decoder with the true values: it needs no trust
Assumed             a machine has this noise
```

If the program is one of [LogicalQ](language.md), the review shows its specification and that of its code, and whether each is proved. Then line 5 is about this specification: L ≠ c says that one of its lines does not hold at the end.

Codes, programs, noise models and decoders can be [Python functions](language.md#write-it-in-python). Lean checks the text that `print` shows. The step from the function to this
text is compared there and back and tested, and is not proved, because Python has no formal definition.

The last lines depend on the method and on the kind of program: they say which part of [what is verified](how_it_works.md#what-is-proved-and-what-is-only-tested)
this number rests on. If shots are discarded, line 6 says how many are kept with the noise and without it: a test that discards everything can claim anything.

## What can be claimed

| Claim | About |
|---|---|
| `P[fail] <= 1/100 by measure` | the probability that a shot fails, among those that are not discarded: the logical error rate |
| `P[L != x] <= 1/100 by measure` | the same for a [program with a specification](language.md) in which `(−1)^x ↦ (−1)^L` is the only line that can fail: the result L, after the correction, is not the bit x that went in |
| `P[accept] >= 1/2 by measure` | the share of the shots that are not discarded |
| `P[given up] <= 1e-6 by measure` | the share of the shots in which a `while` has reached its limit |
| `E[attempts] <= 1.02 by measure` | the mean of what the program counts with `c.count("attempts")`, over all shots, also the discarded ones |
| `1e-3 <= P[fail] <= 2e-3 by measure` | two limits |
| `P[fail] = 3.1e-3 +- 4% by measure` | a number, and how far from it the truth may be. `+- 1/10000` is an absolute error |
| `P[fail] = 2/3·p at p = 4e-4 +- 10% by measure` | a pseudothreshold: at this p, the logical error rate is as large as that of an unprotected qubit |
| `… for d in {3, 5}, p = 1/1000 by measure` | [several distances and rates](#many-distances-and-rates) |
| `… by paper [2208.05601, Table I]` | [a number that was published](#the-number-of-a-paper) |

On a page the signs are `ℙ`, `𝔼`, `≤`, `≥`, `±` and `∈`; both spellings can be typed. Several claims stand in one text with commas, or in a list. `by measure` says that a
measurement is enough for this claim. Without it, only a proof is, and the claim stays OPEN.

```python
print(test.claim("P[fail] <= 5e-6 by measure"))
print(test.claim("P[fail] <= 9e-6 by measure"))
```
```text
ℙ[fail] ≤ 5·10⁻⁶ by measure   REFUTED: ≈ 8.5·10⁻⁶ (7.7 to 9.4)
ℙ[fail] ≤ 9·10⁻⁶ by measure   OPEN: ≈ 8.5·10⁻⁶ (7.7 to 9.4). The interval that decides is wider, (7.2 to 10.0): about 10 times more shots can decide it
```

An OPEN claim says how many more shots it needs. If these are very many, the limit is close to the true value.

`assert test.confirmed` is a line for a test suite: all claims are CONFIRMED.

## A test is a text

`print(test)` shows the claims, the program, its noise and its decoder, and `test(...)` reads this again. A test can also begin as a text:

```python
from scalerqec import test

memory = test("""
test Memory (d : Nat) (p : Real) |=
  P[fail] <= 1/100 for d in {3, 5}, p = 1/1000 by measure :=
  memory(surface_code(d), d) | SI1000(p) | pymatching
""")
memory.measure(seconds=20)
print(memory)
```
```text
test Memory (d : ℕ) (p : ℝ) ⊨
  ℙ[fail] ≤ 1/100 for d ∈ {3, 5}, p = 1/1000 by measure ≔
      -- CONFIRMED: for d = 3, p = 1/1000: = 7.89·10⁻³; for d = 5, p = 1/1000: ≈ 3.94·10⁻³ (3.57 to 4.34)
  memory(surface_code(d), d)  |  SI1000(p)  |  pymatching
```

What is behind `--` is no part of the test: it is what was found. The four parts of the last line are the program, its noise, its decoder, and what is discarded:

| Part | What can stand there |
|---|---|
| the program | `memory(surface_code(d), d)` and every other name of [codes](codes.md); a program with a specification, such as `memory(SurfaceRound(d), d)`, see [LogicalQ](language.md#how-often-a-program-fails); a circuit in Stim's language in braces, also with [`IF` and `WHILE`](dynamic.md); or a name of yours |
| the noise | `SD6(p)`, `SI1000(p)`, `EM3(p)`, or `own noise`: the circuit has its errors already |
| the decoder | `pymatching`, `bposd` and the other names of [the decoders](automatic.md), or `no decoder`. Without this part it is chosen for the circuit |
| `discard if …` | the [condition for discarded shots](automatic.md), such as `discard if D0 or gap_below(6)` |

A Python function or a decoder of yours has no text. It is a name in the text, and is given again to whoever reads it: `test(text, cat=cat)`.

## Many distances and rates

A test with parameters is a family, and `for` says for which of them something is claimed. `measure` measures each once, with the same time for each, and a claim is
CONFIRMED if it is for all of them. `memory.at(d=3, p=1/1000)` is the test for one of them, with its own `review` and `answer`. The same family from Python:

```python
from scalerqec import SI1000NoiseModel

Test(
    "Memory (d : Nat) (p : Real)",
    lambda d: codes.surface_code(d).memory(rounds=d),
    SI1000NoiseModel,
    claims="P[fail] <= 1/100 for d in {3..5}, p = 1/1000 by measure",
)
```

`{3..5}` is 3, 4 and 5. No measurement can decide a claim for infinitely many numbers, such as `for p <= 1/1000`: it stays OPEN.

## The number of a paper

`by paper [source]` says that a number was published, and where. Its `±` is then the error that the paper gives, that of 95 %. `within` is a difference that is allowed besides,
such as `within 1 %` for a paper that gives no errors, or for another version of the decoder.

```text
ℙ[fail] = 2/3·p at p = 4.12·10⁻⁴ ± 0.9·10⁻⁴ for d = 3 by paper [2208.05601, Table I]
    -- CONFIRMED: p ≈ 3.689·10⁻⁴ (3.649 to 3.730)
𝔼[rounds] = 2.17 for d = 3, p = 0.001 by paper [2208.05601, Table I] within 1 %
    -- CONFIRMED: ≈ 2.17186 (2.17163 to 2.17210)
```

Now two measurements are compared, that of the paper and yours. The claim is CONFIRMED if your interval is within the error of the paper, and REFUTED if the two are farther apart than both
errors together explain. It does not say who is right: the circuits can differ, too. For this, the error of the paper is made as wide as yours: from 95 % to 99.9 % or more. If it is OPEN, the text says how many
more shots can decide it, or that the number in the paper is not exact enough.

A paper with few failures has no `±`, because its interval is longer above. Then write the interval: `P[fail] = 3e-5 (0.62e-5 to 8.77e-5) for d = 3 by paper [Fig. 1]` is what 3 failures in 100,000 shots say.

`python reproductions/claims.py 2208.05601` shows a whole paper in this way: the 72 numbers of its Table I, what ScaLERQEC finds, and what the paper leaves open.
`python reproductions/papers.py --show` opens the pages of all papers that ScaLERQEC measures again.

## When a claim gets its word

| Word | When |
|---|---|
| CONFIRMED | the 99.9 % interval is inside of the limits, or the computed number is |
| REFUTED | the 99.9 % interval is outside of the limits, or the computed number is |
| OPEN | everything else, and the text says why |

The interval for this is wider than the one that you see, for three reasons.

- **Many claims.** All claims about one number are decided with the same interval. It contains the truth in 999 of 1000 tests, and then none of them has a wrong word, however many there
  are, and also if somebody writes them after a look at the number.
- **Many numbers.** A test with n numbers, such as the logical error rates for n distances, leaves only the part 1/n of the probability 1/1000 for each. So in 999 of 1000 tests *all* its
  intervals contain the truth.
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
print(test.measure(seconds=5))
```
```text
test Cat ⊨
  𝔼[attempts] ≤ 1.02 by measure,   -- CONFIRMED: = 1.014
  ℙ[given up] ≤ 10⁻⁹ by measure,   -- CONFIRMED: = 1.02·10⁻³⁷
  ℙ[fail] ≤ 0.01 ≔                 -- OPEN: = 8.62·10⁻³, which is no proof, and the claim does not say 'by measure'
  cat  |  SD6(0.001)
-- cat is this:
--   @dynamic(most=20)
--   def cat(c):                                  # a cat state, prepared again until its check passes
--       bad = True
--       while bad:
--           c.count("attempts")
--           bad = c("R 0 1 2 3 4\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nCX 1 2\nTICK\nCX 2 3 0 4\nTICK\nCX 3 4\nTICK\nM 4")
--       c.fail(when=c("MPP[ideal] X0*X1*X2*X3"))
```

For a small program all paths, results and faults are added up, so all its numbers are computed. For a larger one they are measured, and the means get a tenth of the time more.
[Circuits that decide](dynamic.md) says how such programs are written.
