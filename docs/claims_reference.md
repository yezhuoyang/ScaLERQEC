# Claims: the reference

The first steps are on [the page about claims](claims.md).

## Theorems

**How to find such a proof.** Run the decoder, look at the table, search for errors with the same ∂T: everything is allowed while you look for the specification
and for the two ends. The proof is the derivation, and nothing in it comes from a run or from a search.

**What else a text can say.** `ℙ[ … ] ≤ …`, `≥ …`, or both. An event compares operators or bits with `=` and `≠`, and joins such comparisons with ∧, ∨ and ¬. `let E ≔ …`
gives it a short name, and `let u ≔ 2·p·(1 − p)` gives one to a number. In this version the program only measures operators whose value the first part `{ … }` fixes, the noise is the same at every place that has it, and
the decoder promises something about |T|. For everything else the answer is that there are no proof rules yet.

**Many logical qubits.** `{ q : Bicycle, ∀ i ∈ {0..11}, Z̄[i](q) = 1 }` says what each of them is at the beginning, and the event `∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i]` is that
one or more have another sign than the decoder says. In Python, these are `all(Z̄[i](q) == 1 for i in range(12))` and `any(Z̄[i](q) != (-1) ** c[i] for i in range(12))`.
The same written out, `Z̄[0](q) ≠ (−1)^c[0] ∨ Z̄[1](q) ≠ (−1)^c[1] ∨ …`, is the same theorem.
With the parameter `(x : 𝔹^12)`, in Python `x: 𝔹**12`, each of them has a bit: `∀ i ∈ {0..11}, Z̄[i](q) = (−1)^x[i]`. The theorem is about every value of these bits.

**Noise on some of the qubits.** `Flip(p) on {q[0], q[1]}` in a text, and `with Flip(p).on(q[0], q[1]):` in Python: nothing happens to the other qubits. The decoder does not
know the set. Its graph is the one of `Flip(p)` on all qubits, and the proof says so in the row of `g`.

**A noise model with sets of qubits.** The theorem says which qubits they are: `let left ≔ {q[i] | i ∈ {0..35}}, let right ≔ {q[36], q[40]}` in a text, and in Python, above the noise,

```py
    left = {q[i] for i in range(36)}
    right = {q[36], q[40]}
    with Flips(p, left, right):
        q, d = Wait(q)
```

An empty set is `{}`, in Python `set()`. In the proof, both lines stand below the noise. Lean has no proof of an assertion that does not say which qubits are in a set.

**A decoder for one case.** Its condition can name an edge of the graph. This one promises something only if nothing has happened to `q[2]`:

```py
@decoder
def FirstOfTwo(g: Graph, s: Syndrome, T: Errors):
    requires(s == boundary(T), T[2] == 0, G(g))
    ensures(total, answer == L(T))
    return s[0] ^ s[1]
```

The proof then has the line `∀ T: T[2] = 0`, which comes from the noise. With `Flip(p) on {q[0], q[1]}` the event never happens, `ℙ[E] = 0`. For `Majority` it is `p²`.
With noise on `q[2]`, too, there is no proof.

**Several rounds.** Programs can run one after the other. Each one stands with its own noise, or with `nothing`, so the text says where a round begins and what has no noise:

```py
@theorem
def TwoRounds(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    a = bits(2, 2)                # two rounds with two results each
    for t in range(2):
        with Flip(p):             # a round: Flip acts at its beginning
            q, a[t] = Wait(q)
    with nothing:                 # the checks once more, without noise
        q, d = Checks(q, a)       # d: what has changed from round to round
    c = Fewest(d)                 # the fewest errors with these changes
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 6 * p**2 - 4 * p**3 - 18 * p**4 + 24 * p**5 - 8 * p**6)
```

The same as a text:

```
  ≔ for t ∈ {0..1} { (q, a[t] ← Wait(q)) ∥ Flip(p) } ;
    (q, d ← Checks(q, a)) ∥ nothing ;
    c ← Fewest(d)
```

Noise on some of the qubits stands at each program: `(q, a[t] ← Wait(q)) ∥ Flip(p) on {q[0]}`. For a proof it has to be the same set in each one that has noise.

The event is about `q` at the end, after all runs. **By hand:** the changes d tell the decoder about each round alone. If one of the three qubits flips, it finds it. If two or three flip, it takes the
others, and Z̄ changes its sign: u = 3p²(1 − p) + p³. The event needs this in just one of the two rounds, so ℙ = 2u(1 − u). **The derivation** counts the same sets of flips:

| two rounds of three qubits, 0 ≤ p ≤ 1/2 | places | proved for `Fewest` |
|---|---|---|
| only qubits flip | 6 | ℙ = 6p²(1 − p)⁴ + 20p³(1 − p)³ + 6p⁴(1 − p)² = 2u(1 − u) |
| results flip, too: `joint ↦ flip_result(p)` | 10 | ℙ = 3u² − 2u³ with u = 2p(1 − p) |

In the second case two smallest sets can have the same d and another sign of Z̄. `Fewest` promises which one it takes: the first one, and flipped results come before errors on qubits. So Z̄ changes its sign
if two or three of the three qubits have an odd number of flips, and u is the probability of this for one qubit. The theorem gives this number a name, in the text and in Python:

```
  ⊨ 0 ≤ p ≤ 1/2, let u ≔ 2·p·(1 − p), { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·u² − 2·u³ }
```

```py
    u = 2 * p * (1 - p)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * u**2 - 2 * u**3)
```

`Blossom = decoders.blossom()`, minimum-weight matching, does not promise which one. If all errors weigh the same, the lightest errors are the fewest, so it has the same rate in the first case, and two ends
in the second: 12p²(1 − p)⁸ ≤ ℙ ≤ 14p²(1 − p)⁸ + 120p³.
`Lookup`, a table that knows each single error, has 15·p² and 45·p² as upper ends: C(6, 2) and C(10, 2) sets of two errors.

**Codes with few checks.** The checks are measured once, and each qubit flips with probability p. The kernel holds what all sets of flips do in one long number, with a place for each syndrome. So it knows what the smallest sets
with each syndrome flip, and counts for how many sets of 0, 1, 2, … flips this is something else. If two smallest sets with one syndrome always flip the same, the rate is a polynomial:

| one round, 0 ≤ p ≤ 1/2 | qubits | proved for `Fewest` |
|---|---|---|
| [color code on squares and octagons, d = 3](../reproductions/p1108_5738.py) | 7 | ℙ = p⁷ + 7p⁶(1 − p) + 28p⁴(1 − p)³ + 7p³(1 − p)⁴ + 21p²(1 − p)⁵ |
| the same, d = 5 | 17 | a polynomial with 15 terms: 332p³ + … for small p |
| the same, d = 7 | 31 | a polynomial with 28 terms: 5807p⁴ + … for small p |
| toric code, d = 3, one of the 2 logical qubits or both, p ≤ 1/100 | 18 | 18p² + 100p³ ≤ ℙ ≤ 18p² + 700p³ |

The first three are the polynomials that [arXiv:1108.5738](https://arxiv.org/abs/1108.5738) prints, coefficient by coefficient. On the torus two smallest sets can flip another logical qubit, and then there are two ends.

**Sets of errors that no decoder can correct.** On the torus with d = 4 there are 24 sets of two flips that are lost for every decoder, and with d = 6 there are 120 sets of three: two halves of the same loop have the same
syndrome. These are the numbers of table 2 in [arXiv:2511.15177](https://arxiv.org/abs/2511.15177), and the first terms of both ends:

| [toric code, one round, 0 ≤ p ≤ 1/2](../reproductions/p2511_15177.py) | every decoder | `Fewest` |
|---|---|---|
| d = 4 | ℙ ≥ 24p²(1 − p)³⁰ | ℙ ≤ 24p² + 960p³ + 35960p⁴ |
| d = 6 | ℙ ≥ 120p³(1 − p)⁶⁹ | ℙ ≤ 120p³ + 12600p⁴ + 13991544p⁵ |

<a id="given-k-errors"></a>
**Given k errors.** How often are k errors too many? `ℙ[ E | |T| = k ]` is the answer, where T is the set of places where the noise puts an error. If each place has one kind of error, with the same probability p, all sets of
k places are equally likely. So this number is a share of these sets, the same for every p, and not an error rate of a circuit. Here it is for the code ⟦4, 2, 2⟧, where each qubit flips with probability p, and one check
Z₀Z₁Z₂Z₃ is measured. E: one of the two logical qubits, or both, has another sign than the decoder says.

| errors | why | proved for every decoder that takes a smallest set |
|---|---|---|
| 1 | the check does not say which qubit it is, and each one flips something else | ℙ[ E \| \|T\| = 1 ] = 3/4 |
| 2 | the check is silent, and every pair flips a logical qubit | ℙ[ E \| \|T\| = 2 ] = 6/6 |
| 3 | the same as the one qubit that did not flip | ℙ[ E \| \|T\| = 3 ] = 3/4 |

If the answer depends on which smallest set the decoder takes, there are two ends. These theorems stand below the derivation of the rate, for a decoder of which only this is known: it takes a smallest set.

For larger codes there is one number, for the first k that is too many. The smallest sets of errors that no check sees and that flip a logical operator have 2·k errors, and T and the answer of the decoder are two halves of such a set. The halves
with the same ∂T are a family, and a decoder has one answer for a family: E happens for all sets of the family but one.

| code, each qubit flips with probability p | sets that no check sees | families of halves | proved for every decoder that takes a smallest set |
|---|---|---|---|
| toric code, d = 4 | 8 of 4 errors | 24 with 2 sets | ℙ[ E \| \|T\| = 2 ] = 24/496 |
| toric code, d = 6 | 12 of 6 errors | 120 with 2 sets | ℙ[ E \| \|T\| = 3 ] = 120/59640 |
| ⟦72, 12, 6⟧ | 84 of 6 errors | 648, with 1392 sets together | ℙ[ E \| \|T\| = 3 ] = 744/59640 |

<a id="both-ends-for-bposd"></a>
**BP+OSD with one turn.** `one_turn_sweep()` does not find a smallest set for every syndrome. For up to three errors in the code ⟦72, 12, 6⟧ it does, and the reason is short: **the errors come first, because more of
their checks have fired.** Each qubit is in three checks, and two qubits share at most one. So each of three errors is alone at a check at least once, and only a qubit that meets all three can come before one of them. The elimination takes the
errors into its basis, all but at most one, and the sweep tries that one. The theorem has the same first term at both ends:

| ⟦72, 12, 6⟧, each qubit flips with probability p, 0 ≤ p ≤ 1/2, checks without errors, `Z̄[i](q) = 1` for i ∈ {0..11} | proved |
|---|---|
| `ℙ[ ∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i] ]` for `c ← OneTurnSweep(d)` | at least 744p³(1 − p)⁶⁹, for every decoder that reads d |
| the same | at most 744p³(1 − p)⁶⁹ + 1028790p⁴ |

The kernel checks two facts about the 72 qubits and 36 checks, counts the 84 sets of 6 errors, and groups their halves by ∂T. All this is about the code. It computes nothing that the decoder computes, neither its order nor an answer. `python verified/prob/bicycle72.py sweep` prints the derivation.
With four errors the argument ends: the upper end counts all sets of four, and is 2.5 times the lower one for p = 1/1000.

For more errors than the first k, the kernel lists the small sets z of errors that no check sees and that flip a logical operator. If E happens, at least half of some z is in T. So the sets T can be counted by hand, for z with 2h of the n places:

| T has k errors | sets T | how many of them count |
|---|---|---|
| half of z | C(2h, h)·C(n − 2h, k − h) | one of T and T ⊕ z: half of them |
| more than half of z | the sum of C(2h, j)·C(n − 2h, k − j) over j > h | all |

The sum over all z is an upper end. If some of the smallest z have no place in common, T has half of at most one of them, and the first row alone is a lower end for every decoder. The toric code with d = 6 has 72 qubits, and 12 z with 6 errors, no
two of them with a place in common, 360 with 8 and 2880 with 10:

| k | at least | at most | sets of k errors |
|---|---|---|---|
| 3 | 12·10 = 120 | 12·10 = 120 | 59640 |
| 4 | 12·10·66 = 7920 | 12·(10·66 + 15) + 360·35 = 20700 | 1028790 |
| 5 | 12·10·C(66, 2) = 257400 | 1458792 | 13991544 |

The same numbers are the ends of the rate: 120·p³·(1 − p)⁶⁹ + 7920·p⁴·(1 − p)⁶⁸ + 257400·p⁵·(1 − p)⁶⁷ ≤ ℙ[E] ≤ 120·p³·(1 − p)⁶⁹ + 20700·p⁴·(1 − p)⁶⁸ + 1458792·p⁵·(1 − p)⁶⁷ + 156238908·p⁶. In Python, `Toric6.proof.given[4]` has
both ends for k = 4.

**X, Y and Z.** Let each qubit have X, Y or Z, with probability p/3 each. A decoder that reads only the Z checks sees no difference between X and Y, and nothing of a Z, and the same is true for Z̄. So for them each qubit has one error, with
probability u = 2·p/3. The lines of the derivation are about u, and the last one, H-noise, says this about the noise.

| code, 0 ≤ p ≤ 1/2 | E | proved for a decoder that takes a smallest set |
|---|---|---|
| seven qubits, d = 3 | Z̄ has another sign than the decoder says | ℙ[E] = 21·u²·(1 − u)⁵ + 7·u³·(1 − u)⁴ + 28·u⁴·(1 − u)³ + 7·u⁶·(1 − u) + u⁷ |
| a bicycle code with 30 qubits, d = 5 | one of four Z̄[i], or more of them, has another sign | 1240·u³·(1 − u)²⁷ + 19900·u⁴·(1 − u)²⁶ + 127110·u⁵·(1 − u)²⁵ ≤ ℙ[E] ≤ 1240·u³·(1 − u)²⁷ + 20880·u⁴·(1 − u)²⁶ + 133885·u⁵·(1 − u)²⁵ + 593775·u⁶ |

By hand, for seven qubits: the three Z checks say the number of one qubit, and the decoder flips it. Two flips look like a third one, so all 21 pairs count. With three flips, only the 7 sets that are a line of the code count.
For the code with 30 qubits, the ends are 3.647·10⁻⁷ and 3.649·10⁻⁷ at p = 0.001, and 3.41·10⁻⁴ and 3.43·10⁻⁴ at p = 0.01.

For many rounds, the kernel goes back through one round and then uses the loop. Here are six rounds of the bicycle code [[72,12,6]]. E: one of the 12 logical qubits, or more of them, has another sign than
the decoder says.

| six rounds of [[72,12,6]], 0 ≤ p ≤ 1/4 | input | d | proved for `Fewest` |
|---|---|---|---|
| [X with p, flipped results with p](../verified/prob/BicycleSix.lean) | Z̄[j] = 1 | changes of the Z checks | 4464·p³ − 110160·p⁴ − 1300000·p⁵ ≤ ℙ[E] ≤ 4464·p³ + 225828·p⁴ + 3·10⁸·p⁵ + 7·10¹⁹·p⁹ |
| [X, Y, Z with p/3 each, flipped results with p](../verified/prob/BicycleSixZ.lean) | Z̄[j] = 1 | changes of the Z checks | 3968/3·p³ − 21760·p⁴ − 170000·p⁵ ≤ ℙ[E] ≤ 3968/3·p³ + 44608·p⁴ + 35000000·p⁵ + 10¹⁹·p⁹ |
| [the same noise](../verified/prob/BicycleSixX.lean) | X̄[j] = 1 | changes of the X checks | the same ends |

No state has both Z̄[j] = 1 and X̄[j] = 1, so there are two theorems. X and Y flip the same Z checks, so there they are one error with probability 2·p/3.

The lower ends hold for every decoder that reads d, the changes of 36 checks. A Y changes checks of both kinds, so a decoder that reads all 72 checks can do better:

| for small p, one of the two inputs | the best decoder has |
|---|---|
| reads 36 checks | 1322.7·p³ (proved, 3968/3) |
| reads all 72 checks | 192·p³ (counted by a search, not proved) |

<a id="noise-at-every-operation"></a>
**Noise at every operation.** Here all operations of the round have errors: 3,888 places in the first experiment, and most of them are gates on two qubits. Before the first round and after the last one there is no noise.
E: one of the 12 logical qubits, or more of them, has another sign than the decoder says.

| six rounds of [[72,12,6]], 0 ≤ p ≤ 1/100 | input | for every decoder that reads d, 252 bits | p = 1/1000 | more than 0 for |
|---|---|---|---|---|
| `SD6(p)`: gates, preparations, measurements and resting qubits | X̄[j] = 1 | ℙ[E] ≥ 113334·p³ − 11000000·p⁴ − 1380000000·p⁵ − 36200000000·p⁶ | 1.009e-4 | p ≤ 0.0056 |
| [one error on each resting data qubit in a round](../reproductions/p2403_18901.py), with preparation and measurements | \|0⟩ on all qubits | ℙ[E] ≥ 58968·p³ − 4710000·p⁴ − 359000000·p⁵ − 9410000000·p⁶ | 5.388e-5 | p ≤ 0.0074 |

If two sets of three errors have the same d and another logical operator, E happens for one of them, whatever the decoder answers. The kernel checks 10,728 families of such sets, and that the errors at the places are those of the
program, one round after the other. There is no upper end. [`least_rate`](claims.md#a-lower-end-for-every-decoder) finds the families in some seconds and writes the file for Lean:
[2308.07915](../reproductions/p2308_07915.py), [2403.18901](../reproductions/p2403_18901.py) and [2406.18655](../reproductions/p2406_18655.py).

**Every decoder.** A theorem is about its own decoder, and both ends can use what it promises. `Rep3Memory.proof.every_decoder` is another proof, of the lower end alone. It uses no promise:
`for every decoder that reads d: ℙ[E] ≥ …`. No decoder that reads d gets below this end.

**The status.** `✓ proved`: your Lean has checked it. `○ proof … recorded`: Lean has checked this very text before, and the record came with the package.
`✗ NOT PROVED` gives the reason. `✗ REFUTED` gives a p for which the exact sum over all cases is another number.

**The rules.** [One page](rules.md) has every name that can stand behind `by`: what the line says, why, and what it rests on.

**What you have to trust.** The kernel of Lean 4.29.1, and the definitions in `verified/prob/LogicalQ/Experiment.lean`: what the final state is, and what ℙ of an event is
(Born's rule). Lean prints the theorem and the lines 1, 2, … from these definitions, and they are compared with what Python prints. The three lines about the parts, and the
reasons on the right, are written by Python. That a machine has this noise is an assumption.

**Complete.** For every finite list of independent errors, every value of p and every decoder that always ends, with an answer or with ⊥, each true statement ℙ[E] ≤ q, ≥ q or = q has a
derivation with these rules (`Derives.complete`).

**As a text.** What `print` shows can be read again. The parts are in the same text, or are given by their names:

```py
theorem("""
theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
""", Wait=Wait, Flip=Flip, Majority=Majority)
```

## What can be claimed

| Claim | About |
|---|---|
| `P[fail] <= 1/100 by measure` | the probability that a shot fails, among those that are not discarded: the logical error rate |
| `P[L != x] <= 1/100 by measure` | the same for a [program with a specification](language.md) in which `(−1)^x ↦ (−1)^L` is the only line that can fail: the result L, after the correction, is not the bit x that went in |
| `P[kept] >= 1/2 by measure` | the share of the shots that are not discarded |
| `P[given up] <= 1e-6 by measure` | the share of the shots in which a `while` has reached its limit |
| `E[attempts] <= 1.02 by measure` | the mean of what the program counts with `c.count("attempts")`, over all shots, also the discarded ones |
| `1e-3 <= P[fail] <= 2e-3 by measure` | between two numbers |
| `P[fail] = 3.1e-3 +- 4% by measure` | a number, and how far from it the truth may be. `+- 1/10000` is an absolute error |
| `P[fail] = 2/3·p at p = 4e-4 +- 10% by measure` | a pseudothreshold: at this p, the logical error rate is as large as that of an unprotected qubit |
| `… for d in {3, 5}, p = 1/1000 by measure` | [several distances and rates](#many-distances-and-rates) |
| `… by paper [2208.05601, Table I]` | [a number that was published](#the-number-of-a-paper) |

On a page the signs are `ℙ`, `𝔼`, `≤`, `≥`, `±` and `∈`; both spellings can be typed. Several claims stand in one text with commas, or in a list.

An OPEN claim says how many more shots it needs. If these are very many, the claimed number is close to the true value.

## The review

```python
from scalerqec import SD6NoiseModel, Test, codes

circuit = codes.surface_code(5).memory(rounds=5)
test = Test("Memory", circuit, SD6NoiseModel(0.0003), claims="P[fail] <= 1e-5 by measure")
test.measure(seconds=30)
print(test.review)
```

```text
Memory
1. The program      a circuit with 120 detectors and 1 observable. No specification yet
2. The code         not named: nothing here says which one it is
3. The noise        SD6NoiseModel, p = 0.0003. Faults do not depend on each other. No specification yet
4. The decoder      PyMatching 2.4.0. It uses 72 of the 120 detectors. It knows the noise of the test. No
                    specification yet
5. A failure is     L ≠ c: the observable L0 is not what the decoder answers, c. Nobody has proved that this is what
                    the program is for
6. ℙ[kept]        = 1: nothing is discarded
7. ℙ[fail]          ≈ 8.5·10⁻⁶ (7.7 to 9.4), measured with stratified sampling: 116,593 shots, seed 0, 2026-12-27
                    04:37, ScaLERQEC 1.4.0. Checked by Monte Carlo: ≈ 7.7·10⁻⁶ (4.9 to 12.0). Checked by the ladder:
                    ≈ 9.6·10⁻⁶ (8.0 to 11.7). Checked by min_weight: ≈ 7.7·10⁻⁶ (6.6 to 9.0). Checked by Monte Carlo
                    at 5.56 times the noise: ≈ 1.12·10⁻³ (0.98 to 1.29)
8. The claims       ℙ[fail] ≤ 10⁻⁵ by measure   CONFIRMED: measured ≈ 8.5·10⁻⁶ (7.7 to 9.4)
                    These words come from the measurement, not from a proof. It decides with the 99.9 % interval. Those
                    shown here are of 95 %
Proved in Lean      the formulas for the rates of the noise; the law of the shots, and the C code of the inner loops
                    that draws them; that stratified sampling is unbiased
Only tested         what every error flips in this circuit (verified/tools/certify.py in the repository can prove
                    it); the C++ and Python around it; the random numbers; the error bars
Compared            every answer of the decoder with the true values: it needs no trust
Assumed             a machine has this noise
```

If the program is one of [LogicalQ](language.md), the review shows its specification and that of its code, and whether each is proved. Then line 5 names the lines of this specification that L ≠ c is about.

Codes, programs, noise models and decoders can be [Python functions](language.md#write-it-in-python). Lean checks the text that `print` shows. The step from the function to this
text is compared there and back and tested, and is not proved, because Python has no formal definition.

The last lines depend on the method and on the kind of program: they say which part of [what is verified](how_it_works.md#what-is-proved-and-what-is-only-tested)
this number rests on. If shots are discarded, line 6 says how many are kept with the noise and without it: a test that discards everything can claim anything.

`measure` takes the options of [`logical_error_rate`](automatic.md), and what it has found is in `test.answer`.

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
      -- CONFIRMED: for d = 3, p = 1/1000: computed = 7.89·10⁻³; for d = 5, p = 1/1000: measured ≈ 3.94·10⁻³ (3.57 to 4.34)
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
    -- CONFIRMED: measured p ≈ 3.689·10⁻⁴ (3.649 to 3.730)
𝔼[rounds] = 2.17 for d = 3, p = 0.001 by paper [2208.05601, Table I] within 1 %
    -- CONFIRMED: measured ≈ 2.17186 (2.17163 to 2.17210)
```

Now two measurements are compared, that of the paper and yours. The claim is CONFIRMED if your interval is within the error of the paper, and REFUTED if the two are farther apart than both
errors together explain. It does not say who is right: the circuits can differ, too. For this, the error of the paper is made as wide as yours: from 95 % to 99.9 % or more. If it is OPEN, the text says how many
more shots can decide it, or that the number in the paper is not exact enough.

A paper with few failures has no `±`, because its interval is longer above. Then write the interval: `P[fail] = 3e-5 (0.62e-5 to 8.77e-5) for d = 3 by paper [Fig. 1]` is what 3 failures in 100,000 shots say.

`python reproductions/claims.py 2208.05601` shows a whole paper in this way: the 72 numbers of its Table I, what ScaLERQEC finds, and what the paper leaves open.
`python reproductions/papers.py --show` opens the pages of all papers that ScaLERQEC measures again.

## When a claim gets its word

CONFIRMED and REFUTED are decided with a measured 99.9 % interval, and OPEN is everything between. None of them is a proof. The interval for this is wider than the one that you see, for three reasons.

- **Many claims.** All claims about one number are decided with the same interval. It contains the truth in 999 of 1000 tests, and then none of them has a wrong word, however many there
  are, and also if somebody writes them after a look at the number.
- **Many numbers.** A test with n numbers, such as the logical error rates for n distances, leaves only the part 1/n of the probability 1/1000 for each. So in 999 of 1000 tests *all* its
  intervals contain the truth.
- **Many runs.** Who measures again until a claim has the word that he wants would find it some day. So run k of the same `Test` leaves only the part 1/(k (k + 1)) of the
  probability 1/1000 for each side: the second run decides with 99.97 %, the third with 99.98 %. If the claimed number is exactly the truth, then *all* runs together say CONFIRMED with a probability of at most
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
  𝔼[attempts] ≤ 1.02 by measure,   -- CONFIRMED: computed = 1.014
  ℙ[given up] ≤ 10⁻⁹ by measure,   -- CONFIRMED: computed = 1.02·10⁻³⁷
  ℙ[fail] ≤ 0.01 ≔                 -- OPEN: computed = 8.62·10⁻³, which is no proof, and the claim does not say 'by measure'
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
