# One example, from paper to proof

Three qubits, bit flips, and a majority vote: small enough to check every step by hand. Then the same for five qubits, and [for your own case](#your-own-case).

## On paper

<img src="../tutorials/figures/rep3.svg" alt="Left: the code Rep3, three data qubits in a row with a Z check between neighbours. Middle: the circuit that measures the first check with one more qubit and two CNOTs. Right: the results of the two checks name the flipped qubit" width="820">

A bit x is stored as 000 or 111, so Z̄ = (−1)^x. Then each qubit flips with probability p, and the decoder sees only the two checks:

| Flipped qubits | d₀ d₁ | The decoder flips | Z̄ at the end | Probability |
|---|---|---|---|---|
| none | 0 0 | nothing | (−1)^x | (1 − p)³ |
| 0 | 1 0 | 0 | (−1)^x | p·(1 − p)² |
| 1 | 1 1 | 1 | (−1)^x | p·(1 − p)² |
| 2 | 0 1 | 2 | (−1)^x | p·(1 − p)² |
| 0, 1 | 0 1 | 2 | **−(−1)^x** | p²·(1 − p) |
| 1, 2 | 1 0 | 0 | **−(−1)^x** | p²·(1 − p) |
| 0, 2 | 1 1 | 1 | **−(−1)^x** | p²·(1 − p) |
| 0, 1, 2 | 0 0 | nothing | **−(−1)^x** | p³ |

The last four rows together: Z̄ ≠ (−1)^x with probability 3p²(1 − p) + p³ = 3p² − 2p³. For p = 0.1 this is 0.028.

## The five parts

Each part is a Python function that says what it promises: `requires` holds before, `ensures` after. It is read, not called, and `print` shows it in mathematical notation: the
promise after ⊨, the program after ≔, and below it whether it is proved.

**The code.** Three qubits, one logical qubit, and distance 1, because nothing sees a Z error:

```python
from scalerqec.logicalq import *

@code
def Rep3():
    ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0])
    return Z[0] * Z[1], Z[1] * Z[2]

print(Rep3)
```

```text
code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = X[0]·X[1]·X[2], Z̄ = Z[0] ≔
  ⟨Z[0]·Z[1], Z[1]·Z[2]⟩
-- ○ proof checked by Lean 4.29.1 (recorded 2026-12-27), and every line checked again here by Python
```

**The circuit** measures both checks. X̄ and Z̄ stay as they are, and without noise each result is 0:

```python
@program
def Wait(q: Rep3):
    d = bits(2)
    for i in range(2):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(2)))
    return q, d

print(Wait)
```

```text
def Wait (q : Rep3) : (q : Rep3, d : 𝔹^2)
     ⊨ X̄(q) ↦ X̄(q),
       Z̄(q) ↦ Z̄(q),
       1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
  for i ∈ {0..1} { d[i] ← M(S[i](q)) } ;
  return q, d
-- ○ proof checked by Lean 4.29.1 (recorded 2026-12-27), and every line checked again here by Python
```

**The noise** flips each qubit with probability p, and the measurements are ideal:

```python
@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}

print(Flip)
```

```text
noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {X : p} ;
  joint ↦ nothing
-- ○ proof for every circuit and every p with 0 ≤ p ≤ 1/2 recorded (Lean 4.29.1, 2026-12-27), not checked here
```

**The decoder** promises: if fewer than half of the qubits have flipped, the answer is whether qubit 0 has. T is the set of flipped qubits, ∂T what the checks see of it, and L(T)
is 1 if it changes the sign of Z̄. The two invariants prove the promise, [line by line](decoders.md):

```python
def G(g):  # a chain: check d compares the qubits d and d + 1
    return (
        g.edges == g.detectors + 1
        and all(g.near[d] == {d, d + 1} for d in range(g.detectors))
        and all(g.flips[e] == (e == 0) for e in range(g.edges))
    )

@decoder
def Majority(g: Graph, s: Syndrome, T: Errors):
    requires(s == boundary(T), 2 * size(T) < g.edges, G(g))
    ensures(total, answer == L(T))
    x = 0
    w = 0
    for d in range(g.detectors):
        invariant(x == T[0] ^ T[d])
        invariant(w == sum(T[0] ^ T[i] for i in range(1, d + 1)))
        x ^= s[d]
        w += x
    return w > g.detectors - w

print(Majority)
```

```text
decoder Majority (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = g.detectors + 1
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0) ≔ {
  x ← 0 ; w ← 0 ;
  for d < g.detectors
      invariant x = T[0] ⊕ T[d]
      invariant w = Σ 1 ≤ i < d + 1, T[0] ⊕ T[i] {
    x ← x ⊕ s[d] ; w ← w + x
  } ;
  return w > g.detectors − w
}
-- ○ proof for every graph recorded (Lean 4.33.1, 2026-12-27), not checked here
-- (∂T)[v] = ⊕ e ∈ g.near[v], T[e]; L(T) = ⊕ e < g.edges, T[e]·g.flips[e]; |T| = Σ e < g.edges, T[e]
-- c is what the program returns, ⊥ if nothing
```

**The theorem** runs the circuit with the noise, gives d to the decoder, and says which operator of which block has which sign at the end, and how often:

```python
@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)
```

## The proof

```python
print(Rep3Memory.proof)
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
     { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) }                         by H-flow, computed by the kernel
  2  ∀ T, |T| ≤ 1: { s = ∂T } Majority { c = L(T) }             by H-decoder, the proof of Majority
  3  A ≔ X(q[0])·X(q[1])·X(q[2]) = X̄(q);
     for every T: ∂(T·A) = ∂T, L(T·A) ≠ L(T), |T·A| = 3 − |T|   by the kernel
  4  ∀ T: { s = ∂T } Majority { E ⇔ |T| > 1 }                   by H-weaken, lines 1, 2 and 3: |T·A| ≤ 1 if |T| > 1
  5  ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³                           by H-sum
  6  ℙ[E] = ℙ[ |T| > 1 ] = 3·p² − 2·p³                          by H-promise, lines 4 and 5
  ∴  { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }                 by Born's rule, line 6

  Wait       ○ proved   used: its lines, not its specification
  Flip       ○ proved   used: its places and rates
  Majority   ○ proved   used: ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }; not used: total
```

- **Line 2 uses what the decoder promises**, not how it works. Every decoder with this promise has the same theorem.
- **Line 4 says when E happens.** T and T·A look the same to the checks. If more than one qubit flips, T·A is what Majority promises to find, and L(T·A) is not L(T).

<details><summary>No decoder that reads d has a lower rate</summary>

This is another proof. It uses no promise of `Majority`: T and T·A look the same to the checks, so each decoder gives both the same answer, and it fits only one of them.

```python
print(Rep3Memory.proof.every_decoder)
```

```text
theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] ≥ 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
  ✗ NOT PROVED: the proof is written down, but there is no Lean here to check it, and there is no record that it was checked

  E ≔ Z̄(q) ≠ (−1)^(x ⊕ c)
  T ≔ the errors that happen, out of X(q[0]), X(q[1]), X(q[2]), each with probability p, independent
  |T| ≔ the number of errors in T
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes the sign of Z̄(q), otherwise 0
  g ≔ the graph of these errors: a vertex for each bit of d, an edge for each error that flips something

  1  { q : Rep3, Z̄(q) = (−1)^x }
       q, d ← Wait(q) with errors T
     { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) }                                        by H-flow, computed by the kernel
  2  A ≔ X(q[0])·X(q[1])·X(q[2]) = X̄(q);
     for every T: ∂(T·A) = ∂T, L(T·A) ≠ L(T), |T·A| = 3 − |T|                  by the kernel
  3  ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³                                          by H-sum
  4  for every decoder that reads d: ℙ[E] ≥ ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³   by H-twins, lines 1, 2 and 3: the smaller one of ℙ[T] and ℙ[T·A]
  5  for every decoder that reads d: ℙ[E] ≥ 3·p² − 2·p³                        by H-weaken, line 4
  ∴  { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] ≥ 3·p² − 2·p³ }                                by Born's rule, line 5

  Wait       ○ proved       used: its lines, not its specification
  Flip       ○ proved       used: its places and rates
  Majority   ✗ not proved   not used: total, ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
```

</details>

No line comes from a run of the decoder. A measurement is a cross-check beside the proof:

```python
from scalerqec import logical_error_rate

print(logical_error_rate(Rep3Memory, p=0.1))
```

```text
ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] for p = 0.1 and x = 0
  proved: 0.028 = 3·p² − 2·p³
  cross-check by measurement: 0.028, 95 % interval 0.026 to 0.031, 16,384 shots
```

## Five qubits: two ends

The five-qubit code sees X, Y and Z. So the input is any state: q begins entangled with a qubit r that has no noise, and the event is about both bases. The exact rate would be a long sum. The
theorem says between which two ends it lies:

```python
@code
def Five():
    ensures(parameters(5, 1, 3), X̄ == "XXXXX", Z̄ == "ZZZZZ")
    return "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"
```

```python
@program
def Wait(q: Five):
    d = bits(4)
    for i in range(4):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(4)))
    return q, d
```

```python
@noise
def Depolarize(p: ℝ):
    requires(p <= 3 / 4)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: depolarize(p), joint: nothing}
```

```python
def G(g):  # at most 32 checks, and no two errors look the same
    return (
        g.detectors <= 32
        and all(
            g.ends[e] != set() and all(g.ends[e] != g.ends[f] for f in range(e))
            for e in range(g.edges)
        )
    )

@decoder
def Lookup(g: Graph, s: Syndrome, T: Errors):
    requires(s == boundary(T), size(T) <= 1, G(g))
    ensures(total, answer == L(T))
    out = 0
    seen = 0
    for d in range(g.detectors):
        invariant(seen == sum(s[i] << i for i in range(d)))
        seen += s[d] << d
    for e in range(g.edges):
        invariant(out == xor(T[f] * g.flips[f] for f in range(e)))
        own = 0
        for d in g.ends[e]:
            invariant(own + sum(1 << i for i in rest) == sum(1 << i for i in g.ends[e]))
            own += 1 << d
        if own == seen:
            out = g.flips[e]
    return out
```

```python
@theorem
def FiveMemory(p: ℝ, q: Five, r: 𝒬):
    requires(p <= 1 / 3, X̄(q) == X(r), Z̄(q) == Z(r))
    with Depolarize(p):
        q, d = Wait(q)
    c = Lookup(d)
    ensures(
        10 * p**2 * (1 - p) ** 3
        <= ℙ(X̄(q) != (-1) ** c[0] * X(r) or Z̄(q) != (-1) ** c[1] * Z(r))
        <= 10 * p**2
    )

print(FiveMemory.proof)
```

```text
theorem FiveMemory (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/3, { q : Five, r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) }
    ↦ { 10·p²·(1 − p)³ ≤ ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 10·p² }
  ≔ q, d ← Wait(q) ∥ Depolarize(p) ∥ c ← Lookup(d)
  ○ proof for every p with 0 ≤ p ≤ 1/3 recorded (Lean 4.29.1, 2026-12-27), not checked here

  E ≔ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r)
  T ≔ the errors that happen, at most one of X, Y, Z on each of q[0], …, q[4], each with probability p/3, independent
      on different qubits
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
  6  ∀ T, |T| = 2: ∃ T', |T'| ≤ 1, ∂T' = ∂T, L(T') ≠ L(T)                              by the kernel
  7  ∀ T, |T| = 2: { s = ∂T } Lookup { E }                                             by H-weaken, lines 1, 2 and 6
  8  ℙ[ |T| = 2 ] = 10·p²·(1 − p)³                                                     by H-sum
  9  ℙ[E] ≥ ℙ[ |T| = 2 ] = 10·p²·(1 − p)³                                              by H-promise, lines 7 and 8
  ∴  { 10·p²·(1 − p)³ ≤ ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 10·p² }   by Born's rule, lines 5 and 9

  Wait         ○ proved   used: its lines, not its specification
  Depolarize   ○ proved   used: its places and rates
  Lookup       ○ proved   used: ∀ T, |T| ≤ 1 ∧ G(g): { s = ∂T } ↦ { c = L(T) }; not used: total
```

## Your own case

If the code, the circuit, the noise or the logical operation changes, the specification and its proof are made again for this case, even if the decoder stays the same. Only the rules
stay. This is how the theorem about five qubits was found:

1. **Measure the rate.** For p = 0.1 the event happens with probability 0.0795.
2. **Search** for the errors after which it happens. `print(FiveMemory.table)` counts them: all 90 errors on two qubits are among them. Each looks to the checks like one error on one qubit, for which `Lookup` promises
   its answer, and they differ by X̄, Ȳ or Z̄.
3. **Write the specification** that this case needs: which block, which operators, which input, which p. The event with Z̄ alone is another number: it begins with (20/3)·p².
4. **Derive it**, line by line, with the same rules. Steps 1 and 2 only show what to write. They are no part of the proof.
5. **Compare both ends**, and refine where the bound is lost. For p = 0.1 they are 0.0729 and 0.1. All of the difference comes from errors on three or more qubits.

<img src="../tutorials/figures/bounds.svg" alt="The exact rate of the five-qubit code for p from 0 to 0.2, between the lower end 10 p² (1 − p)³ and the upper end 10 p². For small p the three curves meet" width="520">

`theorem` works for small codes with one parameter p for now. For a code that only detects errors, such as ⟦4, 2, 2⟧, the rules give no useful end yet: the errors on its four qubits look the same. For surface codes and lattice surgery, [larger derivations](certify.md) give both ends. Every other rate is [measured](automatic.md), and a measured rate is no bound.
