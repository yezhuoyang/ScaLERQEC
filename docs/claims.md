# Claims about a logical error rate

A number can be **proved**, without a single sample, or **measured** and compared with a claim. Only a proof gives a bound. Both say what the number is about: which program, which noise, which decoder, and which event.

## A theorem

```py
@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)
```

`print` shows it in mathematical notation, with the status of its proof:

```text
theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
  ○ proof for every x and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-27), not checked here
```

| It names | |
|---|---|
| the input | one block `q` of the code `Rep3`, and Z̄(q) has the sign (−1)^x: both values of x are meant |
| the run | the circuit `Wait` with the noise `Flip(p)`, then `Majority`, which gets only d |
| the event | at the end, the sign of Z̄(q) is not (−1)^(x ⊕ c), where c is the answer of the decoder |
| how often | with the probability 3p² − 2p³, for every p up to 1/2 |

- [One example, from paper to proof](one_example.md) has all parts of it, the derivation, and a theorem about five qubits and both bases with a lower and an upper end.
- [What a theorem can say, and what you have to trust](claims_reference.md#theorems)
- [Proved error rates of surface codes and lattice surgery](certify.md)

## A claim that is measured

`Test` puts together a program with its noise and its decoder, and what is claimed about them:

```python
from scalerqec import SD6NoiseModel, Test, codes

circuit = codes.surface_code(5).memory(rounds=5)
test = Test("Memory", circuit, SD6NoiseModel(0.0003), claims="P[fail] <= 1e-5 by measure")
test.measure(seconds=30)
print(test.brief)
```

```text
test Memory ⊨ ℙ[fail] ≤ 10⁻⁵ by measure   -- CONFIRMED: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4)
-- fail ≔ L ≠ c: the observable L0 is not what the decoder answers, c
-- .review says what was tested, print(…) shows the program
```

`=` before a number means that it was computed, without a statistical error, and `≈` that it was measured, with its 95 % interval. `test.answer.diagnose()` shows why the circuit fails.

**`test.review`** is [one page](claims_reference.md#the-review) for a person who has to decide whether to believe the number: what was tested, how the number was found and checked, what is proved
about it, and what is assumed.

| Word | What was measured |
|---|---|
| CONFIRMED | the claim is true for every number in the 99.9 % interval, or for the computed number |
| REFUTED | it is true for none of them |
| OPEN | everything else, and the text says why |

These words are not about a proof. A proved number has ✓ or ○, as above.

```python
print(test.claim("P[fail] <= 5e-6 by measure"))
print(test.claim("P[fail] <= 9e-6 by measure"))
```

```text
ℙ[fail] ≤ 5·10⁻⁶ by measure   REFUTED: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4)
ℙ[fail] ≤ 9·10⁻⁶ by measure   OPEN: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4). The interval that decides is wider, (7.2 to 10.0): about 10 times more shots can decide it
```

`by measure` says that a measurement is enough for this claim. Without it only a proof is, and the claim stays OPEN. `assert test.confirmed` is a line for a test suite.

## More

- [Everything that can be claimed](claims_reference.md#what-can-be-claimed): `≤` and `≥`, a value with an error, a pseudothreshold, discarded shots, a mean
- [Many distances and rates](claims_reference.md#many-distances-and-rates) in one test
- [The number of a paper](claims_reference.md#the-number-of-a-paper), and whether yours agrees with it
- [Programs with `if` and `while`](claims_reference.md#programs-with-if-and-while)
- [A test as a text](claims_reference.md#a-test-is-a-text), and [why many claims about one number are allowed](claims_reference.md#when-a-claim-gets-its-word)

```{toctree}
:hidden:

claims_reference
```
