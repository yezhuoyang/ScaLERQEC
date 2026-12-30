# Noise models with a proved specification

A logical error rate depends on the noise that somebody wrote into the circuit. One wrong factor in a table of rates is hard to see, and nobody checks it. In [LogicalQ](language.md), a noise model has the same shape as a program or a code: after `⊨` stands its **specification**, which is proved for every circuit, and after `≔` stand its rules.

The simplest noise flips every qubit of a block once in a round, with probability p. The measurements of its checks have no noise:

```python
from scalerqec import logical_error_rate
from scalerqec.logicalq import *

@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {
        at.round: {X: p},
        joint: nothing,
    }

print(Flip)
```

```text
noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {X : p} ;
  joint ↦ nothing
-- ○ proof for every circuit and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-29), not checked here
```

The function is [read, not called](language.md#write-it-in-python). `print` shows the text, and Lean checks what stands there:

```python
print(Flip.proof)
```

```text
Flip   ○ proof for every circuit and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-29), not checked here

  at         something happens with probability
  ────────────────────────────────────────────────────────────
  at round   p
  joint      0
  ────────────────────────────────────────────────────────────
  1  p ≤ 1/2        then every number is a probability
  2  independent    every channel belongs to one place, and no rule asks for results
  3  local          every channel acts on qubits of its place only
  4  Pauli          every channel is made of Pauli operators, flipped results and reports
  5  at round = p   this is the probability above, at every such place

  No promise says how much noise there is at: joint.
  These promises do not say which error happens: the rules say it.
  Some errors change nothing, such as Z after R or before M.
```

Now the smallest code. `Wait` is one round: it measures the two checks, and does nothing else to the block:

```python
@code
def Rep3():
    ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0])
    return Z[0] * Z[1], Z[1] * Z[2]

@program
def Wait(q: Rep3):
    d = bits(2)
    for i in range(2):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(2)))
    return q, d

answer = logical_error_rate(Wait, noise=Flip(p=0.1))
print(f"{answer.ler:.3f}, {answer.method}")
```

```text
0.028, exact
```

At the start, let Z̄(q) = (−1)^x. This is the probability that Z̄(q) ≠ (−1)^(x ⊕ c) at the end, where the bit c is the decoder's answer. By hand: this happens if two or three qubits are flipped, with probability 3·p²·(1 − p) + p³ = 3·p² − 2·p³. For p = 0.1 it is 0.028.

A qubit can have phase errors, too. For them, take the five-qubit code. `depolarize(p)` is X, Y or Z, each with probability p/3:

```python
@code
def Five():
    ensures(parameters(5, 1, 3), X̄ == "XXXXX", Z̄ == "ZZZZZ")
    return "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"

@program
def WaitFive(q: Five):
    d = bits(4)
    for i in range(4):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(4)))
    return q, d

@noise
def Depolarize(p: ℝ):
    requires(p <= 3 / 4)
    ensures(independent, local, Pauli, at.round == p)
    return {
        at.round: depolarize(p),
        joint: nothing,
    }

for p in (0.1, 0.01, 0.001):
    print(p, f"{logical_error_rate(WaitFive, noise=Depolarize(p=p)).ler:.3g}")
```

```text
0.1 0.0795
0.01 0.000978
0.001 9.98e-06
```

This is the probability that X̄(q) or Z̄(q), multiplied by the decoder's answer, differs from what it was before. No error on one qubit does this, and every error on two qubits does. There are 10 pairs of qubits, so for small p it is 10·p².

○ is the [status, as for programs](language.md#with-and-without-lean).

`diagram(Flip)` draws where the errors strike: [SI1000](https://yezhuoyang.github.io/ScaLERQEC/diagrams/si1000.html), [all noise models](https://yezhuoyang.github.io/ScaLERQEC/diagrams/).

## Read a specification

`review` says every promise in words. It also says what the model leaves open: operations without a rule, and when a qubit counts as idle.

```python
print(Flip.review)
```

```text
Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p
○ proof for every circuit and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-29), not checked here

• For all values ≥ 0 with p ≤ 1/2, every number is a probability.
• independent: what happens at one place says nothing about the others, and does not depend on results.
• local: what happens at a place acts only on the qubits of its operation.
• Pauli: whatever happens is a Pauli operator or a flipped result.
• at round = p: at every place with the mark round, something happens with probability p, not more and not less.

No promise says how much noise there is at: joint.
These promises do not say which error happens: the rules say it.
Some errors change nothing, such as Z after R or before M.

No rule: gate₁, gate₂, reset and measure. A circuit with one of them is refused.
A qubit without an operation has no noise.
The circuit has to say where the noise at 'round' is, with I_ERROR[round].
A measurement that also resets counts as two operations.
That a machine has this noise is an assumption. No proof is about that.
```

These are the promises:

| Promise | Meaning, for every circuit whose operations all have a rule, and for all values in the range |
|---|---|
| `p ≤ 1/5` | the range of a parameter. There, every number of the model is a probability. Parameters are never negative |
| `independent` | what happens at one place says nothing about the other places, and does not depend on results |
| `local` | what happens at a place acts only on the qubits of its operation |
| `each ≤ e` | at every place, something happens with probability `e` at most. `w` is the number of qubits of the place |
| `gate₂ = e` | at every gate on two qubits, something happens with probability `e`, not more and not less. On the left stands what a [rule](#the-rules) can have there, without `if` and `during`: see [promises from both sides](#promises-from-both-sides) |
| `unreported ≤ e` | at every place, something happens without a report with probability `e` at most: see [errors that report themselves](#errors-that-report-themselves) |
| `Pauli` | whatever happens is a Pauli operator, a flipped result (the recorded bit of a measurement) or a report |
| `ideal if p = 0` | with p = 0, nothing happens anywhere |
| `total ≤ e` | the sum over all places of a circuit. This depends on the circuit, so it can only be assumed: `assume total ≤ 100·p` |

A **place** is one operation on its qubits, a qubit that rests in one time step, or a mark. A measurement that also resets, such as `MR`, counts as two operations.

A model without `⊨` promises nothing.

## Models that many papers share

You do not have to write these. Each one is a `@noise` function in `scalerqec.logicalq.noises`, and its promises are proved for every circuit and every p:

```python
from scalerqec.logicalq.noises import SI1000

print(SI1000)              # its promises and its rules
model = SI1000(p=0.001)    # for logical_error_rate(..., noise=model)
```

| | |
|---|---|
| `SD6(p)` | every step fails with the probability p: gates, resets, measurements, waiting qubits |
| `SI1000(p)` | superconducting qubits: measurements with 5·p, resets and waiting for them with 2·p, gates on one qubit with p/10 |
| `SI1000M(p)` | SI1000, and the qubit is depolarized after its measurement |
| `Uniform(p)` | every step fails with p, and a measurement gives a flipped result and leaves an error |
| `WithoutIdle(p)` | SD6 without errors of waiting qubits |
| `Depolarizing(p)` | depolarized qubits after two-qubit gates and resets and before measurements |
| `Phenomenological(p, q)` | each qubit is depolarized once in a round with p, and each result is flipped with q |
| `BitFlips(p, q)`, `PhaseFlips(p, q)`, `BitAndPhaseFlips(p, q)` | the same with X, with Z, or with both, each with p |

Theorems take the function itself, because p stays open there: `memory_rate(memory, SI1000, p="1/1000")`.

## See the proof

In a real circuit, every operation has noise. This is SI1000, a model of superconducting qubits:

```python
si1000 = noise("""
    noise SI1000 (p : ℝ) ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal if p = 0 ≔
      gate₂   ↦ depolarize₂(p) after ;
      gate₁   ↦ depolarize(p/10) after ;
      reset   ↦ flip(2·p) after ;
      measure ↦ flip(5·p) before ;
      idle    ↦ depolarize(p/10) ;
      wait    ↦ depolarize(2·p)
""")
print(si1000.proof)
```

```text
SI1000   ○ proof for every circuit and every p with 0 ≤ p ≤ 1/5 recorded (Lean 4.29.1, 2026-12-29), not checked here

  at              something happens with probability
  ────────────────────────────────────────────────────────────
  gate₂           p
  gate₁, idle     p/10
  reset, wait     2·p
  measure         5·p
  idle and wait   1 − (1 − p/10)·(1 − 2·p)
  ────────────────────────────────────────────────────────────
  1  p ≤ 1/5          then every number is a probability
  2  independent      every channel belongs to one place, and no rule asks for results
  3  local            every channel acts on qubits of its place only
  4  each ≤ 5·p       none of the probabilities above is larger
  5  Pauli            every channel is made of Pauli operators, flipped results and reports
  6  ideal if p = 0   then all probabilities above are 0

  These promises are upper bounds: they do not say that there is enough noise.
```

Lean computes this table, proves one inequality for every row, and compares its table with the one that you see. A second theorem says that the table is complete: every place of every circuit is in one of its rows, with exactly this probability. The words beside the promises are no part of the proof.

If a number is longer than necessary, the table can show both: `p   (= z/3 + z/3 + z/3 + 12·(o/12))`. Lean proves that they are equal for all values in the range.

A promise that does not hold is refused, if possible with a circuit that shows it. Lean checks the example, too:

```python
text = str(si1000.definition).replace("each ≤ 5·p", "each ≤ 4·p")
print(noise(text).proof)
```

```text
SI1000   ✗ NOT PROVED: each ≤ 4·p does not hold: for p = 1/5, something happens with probability 1 at M 0, and 4·p is 4/5. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here
```

A model without a proof can still be used: with `unproved=True` in `apply`, `logical_error_rate` and all other functions that take a noise model, or once for all of them with `model.compile(unproved=True)`. The results say that its specification is not proved:

```python
from scalerqec import codes, logical_error_rate

memory = codes.surface_code(3).memory(rounds=3)
doubtful = noise(text)(p=0.001).compile(unproved=True)
print(logical_error_rate(memory, noise=doubtful).noise)
```

```text
SI1000(p = 0.001), SPECIFICATION NOT PROVED: each ≤ 4·p does not hold: for p = 1/5, something happens with probability 1 at M 0, and 4·p is 4/5. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here
```

## Check a model that an agent wrote

An AI agent or a colleague can write a noise model for you, and you do not have to trust them. Read three things, in this order:

1. **The line after `⊨`.** Is it what you asked for? An author may write a weaker promise, such as `each ≤ 5·p` in place of `each ≤ p`, or none. No proof notices that.
2. **The status.** `✓` and `○` stand for a proof for every circuit. A sentence with the word `ASSUMED` is not proved.
3. **The last lines of `proof`.** A promise with `≤` says "at most". If the page says "Only an upper bound at: …", look at the table above it, or ask for a promise with `=`.

Each sentence excludes one kind of mistake:

| Sentence | What it excludes | A mistake of this kind |
|---|---|---|
| `p ≤ 1/2` | numbers that are no probabilities | `{X : p, Y : p, Z : p}`, where each should be p/3 |
| `each ≤ p` | more noise at one place than promised | `depolarize(p)` for a gate on two qubits. It acts on each of them, and `depolarize₂(p)` was meant |
| `gate₂ = p` | also less noise than promised | `CX ↦ nothing` before the rule for all gates |
| `unreported ≤ (1 − R)·p` | more errors without a report than promised | R and 1 − R are exchanged |
| `ideal if p = 0` | noise that stays if p is 0 | a fixed number, such as 1/1000 |
| `independent` | errors that depend on what happens at another place, or on a result | crosstalk between two gates |
| `local` | errors on qubits of another operation | an error on a neighbour |
| `Pauli` | rotations by a small angle, and leakage | `rotate(p)` |

The first five are refused, each with an example that Lean has checked. The one for `gate₂ = p` comes below:

```python
def answer(promises, rules):
    print(noise(f"noise Ours {promises} ≔ {rules}").proof.status, end="\n\n")

answer("(p : ℝ) ⊨ p ≤ 1/2", "gate₁ ↦ {X : p, Y : p, Z : p} after")
answer("(p : ℝ) ⊨ p ≤ 1/2, each ≤ p", "gate₂ ↦ depolarize(p) after")
answer("(p R : ℝ) ⊨ p ≤ 1, R ≤ 1, each ≤ p, unreported ≤ (1 − R)·p",
       "gate₁ ↦ {erased : (1 − R)·p, others : R·p/3} after")
answer("(p : ℝ) ⊨ p ≤ 1/2, each ≤ p + 1/100, ideal if p = 0",
       "gate₁ ↦ depolarize(p) after ; idle ↦ depolarize(1/1000)")
```

```text
✗ NOT PROVED: for p = 1/2, the probabilities in 'gate₁ ↦ {X : p, Y : p, Z : p} after' have the sum 3/2. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here

✗ NOT PROVED: each ≤ p does not hold: for p = 1/2, something happens with probability 3/4 at CX 0 1, and p is 1/2. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here

✗ NOT PROVED: unreported ≤ (1 − R)·p does not hold: for p = 1 and R = 1, something happens without a report with probability 1 at H 0, and (1 − R)·p is 0. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here

✗ NOT PROVED: ideal if p = 0 does not hold: for p = 0, something happens with probability 1/1000 at qubit 0 during H 1, and it should be 0. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here

```

`each ≤ p` already contains `ideal if p = 0`. The second sentence only says something new if the bound is not 0 there, as in the last example.

Lean never refuses `independent`, `local` and `Pauli`: a rule is about one place, and it can only name errors on the qubits of this place. So every model that Lean can read has these three properties. Others are refused before that:

```python
answer("(p : ℝ) ⊨ p ≤ 1/2, independent", "gate₂(a, b) with gate₂(c, d) ↦ {Z(b)·Z(c) : p}")
for rule in "gate₂(a, b) ↦ {Z(c) : p} after", "gate₁ ↦ rotate(p) after":
    try:
        answer("(p : ℝ) ⊨ p ≤ 1/2, local, Pauli", rule)
    except ValueError as error:
        print(error, end="\n\n")
```

```text
✗ NOT PROVED: Lean does not know yet what this means: rules for two operations of one time step, with the word 'with'

line 1, column 61: 'Z(c)' names c, and the rule does not

line 1, column 54: a coherent rotation is no channel of Stim. scalerqec.leakage simulates R_X(a) in a circuit

```

The three sentences still tell a reader what is not in the model: no crosstalk, no small rotations and no leakage.

### Promises from both sides

**A promise with `≤` does not say that there is enough noise.** A model in which nothing ever happens keeps it, and then a logical error rate looks better than it is. Somebody asked for the probability p at every operation, and got this:

```python
quiet = noise("""
    noise Quiet (p : ℝ) ⊨ p ≤ 1/2, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
      CX ↦ nothing ;
      gate₂ ↦ depolarize₂(p) after ;
      gate₁ ↦ {Z : p} after ;
      reset ↦ flip(p) after ;
      measure ↦ flip(p/10) before
""")
print(quiet.proof)
```

```text
Quiet   ○ proof for every circuit and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-29), not checked here

  at                    something happens with probability
  ────────────────────────────────────────────────────────────
  CX                    0
  gate₂, gate₁, reset   p
  measure               p/10
  ────────────────────────────────────────────────────────────
  1  p ≤ 1/2          then every number is a probability
  2  independent      every channel belongs to one place, and no rule asks for results
  3  local            every channel acts on qubits of its place only
  4  each ≤ p         none of the probabilities above is larger
  5  Pauli            every channel is made of Pauli operators, flipped results and reports
  6  ideal if p = 0   then all probabilities above are 0

  These promises are upper bounds: they do not say that there is enough noise.
```

All promises are kept, but `CX` has no noise, because the first rule that fits counts, and the measurement has p/10. If the promises use `=`, the same rules are refused:

```python
rules = str(quiet.program)
answer("(p : ℝ) ⊨ p ≤ 1/2, gate₁, gate₂, reset, measure = p", rules)
answer("(p : ℝ) ⊨ p ≤ 1/2, CX = 0, gate₁, gate₂, reset, measure = p", rules)
answer("(p : ℝ) ⊨ p ≤ 1/2, CX = 0, gate₁, gate₂, reset = p, measure = p/10", rules)
```

```text
✗ NOT PROVED: gate₁, gate₂, reset, measure = p does not hold: for p = 1/2, something happens with probability 0 at CX 0 1, and p is 1/2. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here

✗ NOT PROVED: gate₁, gate₂, reset, measure = p does not hold: for p = 1/2, something happens with probability 1/20 at M 0, and p is 1/2. This example is recorded (Lean 4.29.1, 2026-12-29), not checked here

○ proof for every circuit and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-29), not checked here

```

Some rules for such equations:

- `idle` is about every qubit that rests, also while others are measured or reset. Such a qubit also has the noise of `wait`, so it needs an equation of its own: `idle and wait = …`.
- If several equations are about a place, the first one counts, as for rules. So the special one stands first, and the page writes `all other idle = p/10` for the later one. An equation that can never count, as in `gate₂ = p, CX = 2·p`, is refused.
- The page names the places that have a rule and no equation, such as "Only an upper bound at: joint, wait". Lean finds them, and proves that there are no others.
- An equation about operations without a rule says nothing, so it is refused: `joint = p` needs a rule for `joint`.
- The number can depend on the qubits, as in `gate₂(a, b) = g(a, b)`, and on their number: `joint = 1 − (1 − p)^w`. The letters do not matter: `measure(b) = m(b)` is true for the rule `measure(a) ↦ flip_result(m(a))`.

The models of this package have such promises for all their places: `print(SI1000NoiseModel(0.001).written)`.

**What the numbers do not say.** `{Z : p}` and `depolarize(p)` have the same number, and are different noise. For example, `measure ↦ {Z : p} before` keeps `measure = p`, and no result of `M` is flipped because of it. Which error happens is in the rules, and what it does is in [the table of a circuit](#what-the-noise-does-to-the-detectors). The number is for errors with and without a report together. `unreported ≤ e` is an upper bound for the second part.

Then read `review` for what is left open. It names the operations without a rule, and says what happens to qubits that rest. For `quiet` it says "A qubit without an operation has no noise."

## The rules

The first rule that fits an operation counts, so special rules come before general ones. An operation without a rule is refused, so that none is forgotten. `nothing` is a rule for operations without noise.

| In Python | In the text | The places |
|---|---|---|
| `gate1`, `gate2` | `gate₁`, `gate₂` | gates on one qubit and on two |
| `reset`, `measure`, `joint` | the same | resets, measurements of one qubit, and measurements of a product, such as `MPP X0*X1` and `MZZ` |
| `CX`, `MRX`, … | the same | one instruction of Stim. `MRX` is for both of its halves |
| `gate1 \| reset` | `gate₁, reset` | both |
| `a, b = qubits(2)`, then `gate2(a, b)` | `gate₂(a, b)` | the same, with names for the qubits |
| `idle` | `idle` | a qubit without an operation in a time step. Time steps end with `TICK` |
| `idle(during=measure \| reset)` | `idle during measure, reset` | the same, in time steps with one of these operations |
| `wait` | `wait` | a qubit that is not measured or reset while another one is. It adds to `idle` |
| `at.round` | `at round` | the marks `I_ERROR[round] 0 1 2` of the circuit, one for each qubit. `code.memory(5, marks=True)` writes them. `at.round(a, b)` is for marks with two qubits, `II_ERROR[round] 0 1` |

| In Python | In the text | What happens |
|---|---|---|
| `after(depolarize(p))` | `depolarize(p) after` | with probability p one of the errors X, Y, Z, on each qubit |
| `after(depolarize2(p))` | `depolarize₂(p) after` | with probability p one of the 15 errors on two qubits |
| `before(flip(p))` | `flip(p) before` | the error that the measurement or the reset notices: Z in the X basis, else X |
| `flip_result(p)` | the same | the other result is reported |
| `uniform(p)` | `uniform(p)` | for `joint`: one of all pairs of an error and a result that is flipped or not, all equally likely |
| `{X: p, Z: 2 * p}` | `{X : p, Z : 2·p}` | at most one of these operators happens. `others: q` is for each of the operators that are not in the list |
| `after(erase(p))` | `erase(p) after` | with probability p, all qubits of the operation become completely mixed, and there is one report for them |
| `{erased: p, Z: q}` | `{erased : p, Z : q}` | the same, and other errors that have no report |

In Python, `return` has the rules in this order, `z = p * eta / (1 + eta)` is `let z ≔ …`, a condition is `gate1(q, when=q in data)`, and `ensures` has `each <= 5 * p`, `gate1 | reset == p`, `idle & wait == p` and `implies(p == 0, ideal)`. `print(model.python)` shows every model as such a function.

Rates are numbers with + − · / ^, `√`, `exp`, `max` and `min`. `let z ≔ p·η/(1 + η) ;` gives a name to one. A name can have a subscript, such as `T₁`. You can also type `T1`: both are the same name. `gate₁(q) if q ∈ data ↦ …` is a rule with a condition.

A rate can be another one for every qubit and every pair. Then the parameter is a table, and the promises hold for all tables in the range:

```python
measured = noise("""
    noise Device (g : 𝒬 × 𝒬 → ℝ) (m : 𝒬 → ℝ) ⊨ g ≤ 1/50, m ≤ 1/20, independent, local, each ≤ 1/20 ≔
      gate₂(a, b) ↦ depolarize₂(g(a, b)) after ; gate₁, reset ↦ nothing ; measure(a) ↦ flip_result(m(a))
""")
print(measured.proof)
```

```text
Device   ○ proof for every circuit and every g and m with 0 ≤ g ≤ 1/50 and 0 ≤ m ≤ 1/20 recorded (Lean 4.29.1, 2026-12-29), not checked here

  at             something happens with probability
  ────────────────────────────────────────────────────────────
  gate₂(a, b)    g(a, b)
  gate₁, reset   0
  measure(a)     m(a)
  ────────────────────────────────────────────────────────────
  1  g ≤ 1/50      then every number is a probability
  2  m ≤ 1/20      then every number is a probability
  3  independent   every channel belongs to one place, and no rule asks for results
  4  local         every channel acts on qubits of its place only
  5  each ≤ 1/20   none of the probabilities above is larger

  These promises are upper bounds: they do not say that there is enough noise.
```

`measured(g={(0, 1): 0.004}, m=[0.01, 0.02])` puts numbers in. They have to be in the range.

If the names of the places have to be computed, build the model step by step. It is the same tree:

```python
p = Rate("p")
own = Noise("Own", p)
own.after("gate2", depolarize2(p))
own.after("gate1", depolarize(p / 10))
own.after("reset", flip(p))
own.before("measure", flip(p))
own.promise("p <= 3/4", "independent", "each <= p")
print(own)
```

```text
noise Own (p : ℝ) ⊨ p ≤ 3/4, independent, each ≤ p ≔
  gate₂ ↦ depolarize₂(p) after ;
  gate₁ ↦ depolarize(p/10) after ;
  reset ↦ flip(p) after ;
  measure ↦ flip(p) before
-- ○ proof for every circuit and every p with 0 ≤ p ≤ 3/4 recorded (Lean 4.29.1, 2026-12-29), not checked here
```

### Errors that report themselves

Some machines notice that a qubit is lost. Such an error is much easier to correct, because the decoder knows its place. `erase(p)` is an erasure: with probability p, all qubits of the operation become completely mixed, and there is one report for them. `erased : …` is an erasure among other errors, which have no report. Here a gate fails with probability p, and people see a share R of these failures:

```python
lossy = noise("""
    noise Lossy (p R : ℝ) ⊨ p ≤ 1, R ≤ 1, independent, local, each ≤ p, unreported ≤ (1 − R)·p, Pauli, ideal if p = 0 ≔
      gate₂(a, b) ↦ {erased : R·p, others : (1 − R)·p/15} after ;
      gate₁, reset, measure ↦ nothing
""")
print(lossy.review)
```

```text
Lossy (p R : ℝ)
      ⊨ p ≤ 1,
        R ≤ 1,
        independent,
        local,
        each ≤ p,
        unreported ≤ (1 − R)·p,
        Pauli,
        ideal if p = 0
○ proof for every circuit and every p and R with 0 ≤ p ≤ 1 and 0 ≤ R ≤ 1 recorded (Lean 4.29.1, 2026-12-29), not checked here

• For all values ≥ 0 with p ≤ 1 and R ≤ 1, every number is a probability.
• independent: what happens at one place says nothing about the others, and does not depend on results.
• local: what happens at a place acts only on the qubits of its operation.
• each ≤ p: at each operation, and at each qubit that rests in a time step, something happens with probability p at most. An erasure counts as one event.
• unreported ≤ (1 − R)·p: at each operation, and at each qubit that rests in a time step, something happens without a report with probability (1 − R)·p at most.
• Pauli: whatever happens is a Pauli operator or a flipped result, and there can be a report.
• ideal if p = 0: then nothing happens anywhere.

These promises are upper bounds: they do not say that there is enough noise.

An erasure leaves all qubits of its operation completely mixed, and there is one report for them. The report is one more result of the circuit, with a detector that has the tag 'herald'.
No rule: joint (MPP, MXX, MYY, MZZ). A circuit with one of them is refused.
A qubit without an operation has no noise.
A measurement that also resets counts as two operations.
That a machine has this noise is an assumption. No proof is about that.
```

`unreported ≤ e` bounds what nobody sees: at most the probability e for each operation. It is not a share of the errors. If a model with reports does not promise it, the review says so.

Reports help a lot. For a rotated surface code with d = 3 and 3 rounds and p = 0.02, `logical_error_rate` gives 6.5 % for R = 0 (exact), and 1.0 to 1.3 % for R = 0.98 (Monte Carlo, 95 % interval).

A report is one more result in the circuit. A detector with the tag `herald` stands behind it, so that the decoder sees it. Your other detectors look at the same results as before: `apply` changes numbers such as `rec[-3]` if a report lies between. If the first rounds of a loop need other numbers than the later ones, they stand before the loop.

This holds for programs with decisions, too ([dynamic.md](dynamic.md)): `c(...)` returns the results of your text, without the reports, and the decoder of each path sees the reports. If the program itself has to know about a loss, write it into its text: `c("HERALDED_ERASE(0.01) 3")` returns whether it has happened.

```python
import stim

copies = stim.Circuit("R 0 1 2\nCX 0 1\nM 1\nCX 0 2\nM 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]")
print(lossy.on(copies).program)
```

```text
R 0 1 2
CX 0 1
HERALDED_ERASE2[others : (1 − R)·p/15](R·p) 0 1
DETECTOR[herald] rec[-1]
M 1
CX 0 2
HERALDED_ERASE2[others : (1 − R)·p/15](R·p) 0 2
DETECTOR[herald] rec[-1]
M 2
DETECTOR rec[-1]
DETECTOR rec[-3]
```

`DETECTOR rec[-2]` has become `rec[-3]`, because the report of the second gate is between the two measurements. Stim has no line such as `HERALDED_ERASE2`. In the circuit that you get, one more qubit is flipped together with the errors that are reported, and measured. A detector that is only a report does not count for "discard the shot if any detector fires".

One report is for all qubits of an operation. So `{erased : p, Z : q}` for a gate on two qubits has to say on which qubit the Z is: `gate₂(a, b) ↦ {erased : p, Z(a) : q} after`. If every qubit has its own report, write a rule for one-qubit places, such as `idle ↦ erase(p)`.

## A circuit with this noise

`apply` writes the noise into a circuit of Stim. The result works with every function of this package.

```python
import stim

circuit = stim.Circuit("""
    R 0 1
    TICK
    H 0
    TICK
    CX 0 1
    TICK
    M 0 1
    DETECTOR rec[-1] rec[-2]
""")
print(si1000(p=0.001).apply(circuit))
```

```text
R 0 1
X_ERROR(0.002) 0 1
TICK
H 0
DEPOLARIZE1(0.0001) 0 1
TICK
CX 0 1
DEPOLARIZE2(0.001) 0 1
TICK
X_ERROR(0.005) 0 1
M 0 1
DETECTOR rec[-1] rec[-2]
```

`on` gives the same circuit with a proof of its own: Lean finds the rule for every place of the circuit, and compares the law of all errors with the lines. The rates stay as they are written, so one proof is for all values of p. A loop needs one proof for all of its rounds.

```python
made = si1000.on(circuit)
print(made.proof)
```

```text
a circuit on 2 qubits ⊨ noise = SI1000 (p : ℝ)   ○ proof for every p with 0 ≤ p ≤ 1/5 recorded (Lean 4.29.1, 2026-12-29), not checked here

  R 0 1
  X_ERROR(2·p) 0 1      reset ↦ flip(2·p) after
  TICK
  H 0
  DEPOLARIZE1(p/10) 0   gate₁ ↦ depolarize(p/10) after
  DEPOLARIZE1(p/10) 1   idle ↦ depolarize(p/10)
  TICK
  CX 0 1
  DEPOLARIZE2(p) 0 1    gate₂ ↦ depolarize₂(p) after
  TICK
  X_ERROR(5·p) 0 1      measure ↦ flip(5·p) before
  M 0 1
  DETECTOR rec[-1] rec[-2]
  ────────────────────────────────────────────────────────────
  SI1000   ○ proof for every circuit and every p with 0 ≤ p ≤ 1/5 recorded (Lean 4.29.1, 2026-12-29), not checked here
```

`si1000(p=0.001).on(circuit).circuit` is the circuit with numbers.

## What the noise does to the detectors

An experiment does not show the errors. It shows detectors and observables. `outcomes` is the exact law that they have with this noise, for all values of p at once.

```python
print(made.outcomes.table)
```

```text
X_ERROR 0         2·p: nothing
X_ERROR 1         2·p: D0
DEPOLARIZE1 0     (p/10)/3 each: nothing (×3)
DEPOLARIZE1 1     (p/10)/3 each: D0 (×2), nothing
DEPOLARIZE2 0 1   p/15 each: D0 (×8), nothing (×7)
X_ERROR 0         5·p: D0
X_ERROR 1         5·p: D0
```

One row is one line of noise at one place. It picks at most one of its sets: `D0 (×8)` are eight different errors that flip the detector 0, each with the probability p/15. The rows are independent. A detector differs from its value without noise if an odd number of the picked sets contain it. A decoder and a sampler need no more than this.

```python
print(made.outcomes.review)
```

```text
1 detector of a circuit on 2 qubits ⊨ law = 7 rows of SI1000 (p : ℝ)
○ proof for every p with 0 ≤ p ≤ 1/5 recorded (Lean 4.29.1, 2026-12-29), not checked here

• Without noise, every detector and observable has one certain value.
• With the noise SI1000, quantum mechanics (Born's rule) gives them this law: every row picks at most one of its sets, with the probability that stands there, and no row knows of the others. An output differs from its value without noise if an odd number of the picked sets contain it.
• The rows follow from the rules of SI1000: ○ proof for every p with 0 ≤ p ≤ 1/5 recorded (Lean 4.29.1, 2026-12-29), not checked here
• SI1000 itself: ○ proof for every circuit and every p with 0 ≤ p ≤ 1/5 recorded (Lean 4.29.1, 2026-12-29), not checked here

That each detector and observable has a certain value without noise is proved. Which value it is, is taken from Stim.
All qubits start in the state 0. The definitions are in NoiseResults.lean: Model.Sees says what is proved.
That a machine has this noise is an assumption. No proof is about that.
```

The proof starts from quantum mechanics. One side of Lean's statement (`Model.Sees`) has the probabilities of Born's rule, for the circuit with every error that the model allows. The other side has the table.

For a rotated surface code with d = 3 and 3 rounds, the table has 344 rows, and Lean needs about 45 seconds. For d = 5 and 5 rounds it has 1584 rows, and Lean needs about 80 seconds. For d = 7 and 7 rounds, the proof reaches the number of steps that Lean allows for one command: the table is printed, but not proved, and its status says so. The proof of `on` needs much less: about 40 seconds for d = 7.

Reports of erasures are outputs, too. This is the law of the reports and of the detectors together, so it also says how likely an error is after a report:

```python
bell = stim.Circuit("""
    R 0 1
    TICK
    CX 0 1
    TICK
    M 0 1
    DETECTOR rec[-1]
    DETECTOR rec[-2]
""")
print(lossy.on(bell).outcomes.table)
```

```text
HERALDED_ERASE 0 1   R·p/16 each: R0 (×4), R0 D0 (×4), R0 D1 (×4), R0 D0 D1 (×4); (1 − R)·p/15 each: D0 (×4), nothing (×3), D1 (×4), D0 D1 (×4)
```

`R0` is the first report. After it, the four values of the two detectors are equally likely. `D0` and `D1` have the numbers of your circuit. In the circuit for Stim, the reports are detectors as well: `R0` is the first one with the tag `herald`.

Not every circuit has such a table yet. If a detector or an observable is random without noise, there is none, and the status names it, such as `D3 is random without noise`. This can be a mistake in the circuit. Inverted results such as `M !0`, observables with Pauli operators and sweep bits are refused, too. The review says why.

## What is proved, and what you have to trust

Proved in Lean, in [`verified/prob/LogicalQ`](../verified/prob/LogicalQ):

- the promises of every model with ✓ or ○, for every circuit and all values in the range. What a model and a promise mean stands in [`Noise.lean`](../verified/prob/LogicalQ/Noise.lean), one page that people have to read. There, noise is a law for what happens at all places together, and nothing in it speaks of rules;
- the promises with `=`: at every such place of every circuit, something happens with exactly this probability. What they mean stands at the beginning of [`NoiseEquations.lean`](../verified/prob/LogicalQ/NoiseEquations.lean), which people have to read, too. Which places have a rule and no such promise is computed by Lean, and there are no others (`Model.loose_right`);
- the table of a model: every place is in a row, and the probability of the row is right;
- that a promise does not hold, if the status shows an example that Lean has checked;
- the noise of a circuit from `on`. What a line such as `DEPOLARIZE1(p) 0` does stands in [`NoiseStim.lean`](../verified/prob/LogicalQ/NoiseStim.lean), the second page that people have to read;
- that every report of an erasure in a circuit from `on` has exactly one detector with the tag `herald`: none is missing, none is there twice, and no two reports are for the same place (`Reported`);
- the law of the reports, detectors and observables of a circuit, if `on(circuit).outcomes` has a table: Born's rule on one side, the table on the other (`Model.Sees`);
- a promise that does not hold has a small example: three lines and one resting qubit are enough (`Model.small`, for all promises but those with `=`). So none of these promises is true for small circuits and untrue for large ones. Only `total` is about the size of a circuit, and it is never proved.

There is also a way from the errors to the results. If the [checker for circuits](../verified/README.md#check-your-own-circuit) passes for a circuit, its detectors and observables have the law that quantum mechanics gives to the errors of the model, and so has the table of faults that ScaLERQEC samples (`Model.outputs_right`, `Model.table_outputs`). These are theorems about every circuit. For your circuit, `on(circuit).outcomes` has such a table with its proof. What it says stands in [`NoiseResults.lean`](../verified/prob/LogicalQ/NoiseResults.lean), up to `Model.Sees`: the third page that people have to read.

The model for Lean is written from the text, sign by sign: a rate such as `p·η/(1 + η)` gets there as it stands. Lean prints the model back, and compares it with the text that you see.

To be trusted, because it is only tested:

- **Python reads the text**, and writes the circuit in Lean.
- **`apply`.** Its engine is the one that writes the lines for `on`. The tests compare it with a second program that does not use this package.
- **Numbers.** The circuit has the double that is nearest to the exact number.
- **One more qubit for a report.** Lean knows the line `HERALDED_ERASE2[others : q](p) 0 1`. That the lines for Stim have the same law is tested, for one qubit also against Stim's own instruction.
- **Which detector is which report.** The table says `R0`, `R1`, …. That these are the detectors with the tag `herald`, in the same order, is tested with samples of Stim.
- **The numbers of other results** behind a report, such as `rec[-3]`. Python counts them again. The tests compare every line with the circuit without noise, for random circuits with loops in loops.
- **Models that have no proof yet**: rules for two operations of one time step (`gate₂(a, b) with gate₂(c, d) …`).
- **One more qubit for `uniform`.** Stim has no instruction for an error that comes together with a flipped result. Lean knows the line `MXX[uniform(p)] 0 1`. In Stim, the circuit measures one more qubit with the others. Lean proves that independent errors can have this law, with which rates (`uniform_spread`). That Python writes these errors is tested.

That a machine has this noise is an assumption. No proof is about that.

**Which promises are found without help?** Lean finds the proof if the inequalities are about sums, products, quotients, powers and roots of the parameters, `exp`, `max` and `min`, and not too hard for its standard methods (`linarith`, `nlinarith`, `positivity`). For example, `depolarize(3/4·(1 − exp(−t/T)))` with the promise `each ≤ t/T` is no problem. If it finds none, and there is no example either, the status says so. For a promise with `=`, both sides have to be the same by the rules of arithmetic. An exponent with a sum is not taken apart: write `(1 − p)^w·(1 − p)` and not `(1 − p)^(w + 1)`.
