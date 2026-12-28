# Decoders that say what they promise

A decoder of ScaLERQEC is one text: what it promises, the whole program, and the invariants that prove the promises with the rules of
Hoare logic. [Lean 4](https://lean-lang.org) checks this proof for every graph and every syndrome, and a proved compiler turns the program into
the machine code that runs. This is a whole one:

```python
import stim
from scalerqec import logical_error_rate
from scalerqec.decoder_language import decoder

majority = decoder("""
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
""")
three = stim.Circuit("""
X_ERROR(0.1) 0 1 2
MZZ 0 1 1 2
DETECTOR rec[-2]
DETECTOR rec[-1]
M 0
OBSERVABLE_INCLUDE(0) rec[-1]
""")
print(logical_error_rate(three, decoder=majority))      # 0.028, which is 3p² − 2p³
```

`c` is what the program returns, `∂T` is the syndrome of a set `T` of errors, and `L(T)` says whether `T` flips the logical operator. So the
promise reads: for every number of qubits, whenever errors on less than half of them have happened, `Majority` returns what they flip.
`print(majority.proof)` shows why, line by line. In front of a command stands what is known before it, so the invariants stand there with 0,
`d + 1` and `g.detectors` in the place of `d`:

```text
s = ∂T  ∀ v < g.detectors, s[v] = ⊕ e ∈ g.near[v], T[e]
|T|     Σ e < g.edges, T[e]
L(T)    ⊕ e < g.edges, T[e]·g.flips[e]
c       w > g.detectors − w

1    { s = ∂T }
         x ← 0 ; w ← 0                by H-assign and H-weaken
2    { s = ∂T ∧ x = T[0] ⊕ T[0] ∧ w = 0 }
         for d < g.detectors          by H-for, line 2.1
2.1    { s = ∂T ∧ d < g.detectors ∧ x = T[0] ⊕ T[d] ∧ w = Σ 1 ≤ i < d + 1, T[0] ⊕ T[i] }
           x ← x ⊕ s[d] ; w ← w + x   by H-assign and H-weaken
       { s = ∂T ∧ x = T[0] ⊕ T[d + 1] ∧ w = Σ 1 ≤ i < d + 2, T[0] ⊕ T[i] }
     { s = ∂T ∧ x = T[0] ⊕ T[g.detectors] ∧ w = Σ 1 ≤ i < g.detectors + 1, T[0] ⊕ T[i] }
∴  { s = ∂T ∧ 2·|T| < g.edges ∧ G(g) } Majority { c = L(T) }   by H-seq, lines 1 to 2, and H-weaken
2·|T| < g.edges and G(g) hold at every line: they say nothing about a variable of the program.
Each loop has one more invariant: enough turns are left for the rest of the program. So c ≠ ⊥.
```

At the end, `w` is the number of qubits that differ from qubit 0. If qubit 0 has not flipped, these are the `|T|` qubits that have, less than half
of all. If it has, they are the others, more than half.

**One changed line, and Lean refuses the proof.** `w ← w + s[d]` counts the detectors that fired. Without a proof no function takes this decoder,
and [if you insist](#without-a-proof), the first circuit shows a set `T` for which the promise is false:

```text
PromiseBroken: Majority promises ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }, but for the set T of the edges with the
detectors {D0}, with s = {D0}, it returns c = 0, and L(T) = 1 (as bits)
```

Lean also refuses `2·w > g.detectors`, which looks the same: numbers have 32 bits, and `2·w` is too large for them from more than 2³¹ qubits on.

## A table for the five-qubit code

In the five-qubit code each error on one qubit has a syndrome of its own. This decoder looks for the edge that has the syndrome:

```python
lookup = decoder("""
-- For a code in which each error on one qubit has a syndrome of its own, with up to 32 checks. Each edge of
-- the graph is an error, such as X on qubit 2, and g.ends has the checks that see it.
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
""")
look = "X0*Z1*Z2*X3 X1*Z2*Z3*X4 X0*X2*Z3*Z4 Z0*X1*X3*Z4 X0*X1*X2*X3*X4*X5 Z0*Z1*Z2*Z3*Z4*Z5"     # qubit 5 has no errors
five = stim.Circuit(f"""
MPP {look}
DEPOLARIZE1(0.1) 0 1 2 3 4
MPP {look}
DETECTOR rec[-6] rec[-12]
DETECTOR rec[-5] rec[-11]
DETECTOR rec[-4] rec[-10]
DETECTOR rec[-3] rec[-9]
OBSERVABLE_INCLUDE(0) rec[-2] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-1] rec[-7]
""")
print(logical_error_rate(five, decoder=lookup))         # 0.0795
here = lookup(five.detector_error_model()).proof
print(here)                                             # what is proved for these 15 errors
```

What it answers for the 16 syndromes, first bits on the left: the error, and which of X̄ and Z̄ it flips.

| | ··00 | ··01 | ··10 | ··11 |
|---|---|---|---|---|
| **00··** | none → 00 | X₁ → 01 | Z₃ → 10 | X₅ → 01 |
| **01··** | Z₅ → 10 | Z₂ → 10 | X₄ → 01 | Y₅ → 11 |
| **10··** | X₂ → 01 | Z₄ → 10 | Z₁ → 10 | Y₁ → 11 |
| **11··** | X₃ → 01 | Y₂ → 11 | Y₃ → 11 | Y₄ → 11 |

The table is only for you to read. The proof does not use it: it is about the program, for every graph in which no two errors have the same
syndrome. That the graph of this circuit is such a graph is a fact about a table, and there the kernel of Lean compares all pairs.

## The decoders of the package

```python
from scalerqec import SD6NoiseModel, decoders

circuit = SD6NoiseModel(0.003).apply(stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3))
ours = decoders.matching()
print(ours)               # the whole text: what it promises, the program, and how the promises are known
print(ours.spec)          # what it promises
print(ours.review)        # the promises in words, how each one is known, and what is left open
print(ours.proof)         # the same as a list, with the names of the theorems
print(ours.compiled)      # the machine code
print(ours.check())       # asks Lean now
print(logical_error_rate(circuit, decoder=ours))
```

If you only type `ours`, Python and Jupyter show the specification and how it is known. What `print` shows is the decoder:
`decoders.decoder(str(ours)) == ours`. Options, as in `decoders.bp_osd(iterations=10)`, stand in a comment under the program.

| Function | What it does | What it promises | Instructions |
| --- | --- | --- | --- |
| `matching()` | minimum-weight matching, the same as `decoder="certified"` | `total`, and no set with this syndrome weighs less than `C` | 208 |
| `two_passes()` | matching in two passes, for errors that both kinds of checks see | `total`, and this is so in each pass, for its weights | 482 |
| `search()` | the fewest errors, for errors that flip any number of detectors | the same as `matching()` | 476 |
| `bp_osd()` | belief propagation with ordered statistics, the decoder `"bposd"`, and its variants (`osd="osd_cs"`, `"osd_e"`, `"osd_0"`, or `None` for belief propagation alone) | `total` | 3,563 |
| `blossom()` | minimum-weight matching, all of it in [one program](#matching-as-one-program) | `total`, `lightest`, there is an answer if at most 64 detectors fired, and `c = L(T)` for errors below half of the distance | 1,984 |
| `union_find()` | clusters that grow, with weights | `total`, `steps ≤ 300·(g.edges + g.detectors + 10)²`, there is a set `C`, and [`c = L(T)` for all errors below half of the distance](#errors-below-half-of-the-distance) | 763 |
| `elimination()` | ordered statistics decoding of order 0, the last part of BP+OSD, with the edges in the order of their weights | `total`, `lowest`, and there is an answer | 606 |
| `one_turn()` | BP+OSD with one turn of belief propagation, for errors that are equally likely | `total`, there is an answer, and `c = L(T)` for every single error, if no two errors flip the same detectors | 667 |
| `lightest()` | the lightest set of errors, from a table for all syndromes. For small codes | `total`, `lightest`, there is an answer, and `c = L(T)` for all errors below half of the distance | 288 |
| `likeliest()` | the most likely answer, from a table of probabilities. For small codes | `total`, `likeliest(g.edges)`, and there is an answer | 323 |

## What a promise means

A promise is a proposition in Lean about the runs of the program (`Promises.lean`). `{ before } ↦ { after }` says what is true after the program
if something is true before it. `c` is what the program returns, and `c = ⊥` says that it returns nothing. `T` and `C` are sets of edges:

```text
(∂T)[v] = ⊕ e ∈ g.near[v], T[e]            the syndrome of T
L(T) = ⊕ e < g.edges, T[e]·g.flips[e]      the logical operators that T flips
|T| = Σ e < g.edges, T[e]                  weight(T) = Σ e < g.edges, T[e]·g.weight[e]
```

| Promise | Short word | In words |
| --- | --- | --- |
| `∀ T, φ: { s = ∂T } ↦ { c = L(T) }` | `corrects T \| φ`, and `corrects(t)` if `φ` is `\|T\| ≤ t` | If just the errors `T` have happened, and `φ` is true for them, the program returns what they flip. |
| `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }` | `explains` | What the program returns is what some set `C` with this syndrome flips. |
| `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }` | `lightest`, and `within k` with `≤ weight(T) + k` | No other set with this syndrome weighs less, or it is lighter by at most `k`. `within k dB` is the same in dB. |
| `∀ T, φ: { s = ∂T } ↦ { c ≠ ⊥ }` | `answers T \| φ` | If just the errors `T` have happened, and `φ` is true for them, the program returns something. |
| `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → ∀ e ∈ C, ∃ i ∈ T, g.weight[e] ≤ g.weight[i] }` | `lowest` | Every other set with this syndrome has an edge that weighs at least as much as the heaviest one of `C`. |
| `{ any s } ↦ { c = ⊥ ∨ ∀ o, ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + k/2³⁰ }` | `likeliest(k)` | No other answer is more likely for this syndrome, by more than `k/2³⁰`. |
| `total` | | For every syndrome the program ends, and it never leaves its memory. |
| `steps ≤ n` | | It ends after at most `n` instructions. |

A text can have the formula or the short word, and `print` shows the formula. A formula of another kind has no proof rules yet, and is refused.

Each promise says how it is known: *proved for every graph*, *checked once for each graph*, *checked in every shot*, or `ASSUMED`,
if the word `assume` stands before it. "Proved" means derived with the rules of Hoare logic on the program, or, for `total` and `steps`, a
theorem about every program. A program that was only run on all errors of a circuit is *checked*. It says "proved" only if Lean has accepted the proof on this computer or in a record that comes
with the package. Otherwise it says `NOT PROVED`, and why, and [no function takes this decoder without a flag](#without-a-proof).

"Every graph" means every graph whose tables fit into 4 GB, with numbers below 2^32. A promise is about the decoder and its graph. It says
nothing about the logical error rate of a circuit: that is measured, as for every other decoder.

## Errors below half of the distance

`union_find()` has a promise about what it achieves. It is proved for every graph, and about the instructions that run:

```text
  ∀ T, 2·weight(T) < g.distance ∧ G(g): { s = ∂T } ↦ { c = L(T) }
where G(g) ≔ g.edges + g.detectors < 65526 ∧ ∀ e < g.edges, |g.ends[e]| ≤ 2 ∧ g.weight[e] < 2³¹
```

- **`g.distance`** is the weight of the lightest set of edges that flips an observable and no detector. If there is no such set, every number
  is below it. If all weights are equal, `2·weight(T) < g.distance` is the usual rule: fewer errors than half of the distance.
- **The weights** are the whole numbers with which the decoder computes: `64·ln((1 − p)/p)` for an edge with probability `p`, rounded, and at
  least 1. Both sides of `<` are sums of these numbers. So nothing is said about exact logarithms, and `g.distance` is no number of errors.
- **The edges** are those of the graph. An error with several parts is several edges. An error that flips an observable and no detector is not
  in the graph, because no decoder can do anything about it.
- **`G(g)`**: an edge has at most two detectors, twice a weight fits into a word, and the graph is not so large that the
  number of turns is none.

```python
from scalerqec import Decoder
from scalerqec.corrects import distance
from scalerqec.decoder_language import Graph

print(Decoder(circuit, decoders.union_find()).review)                   # with g.distance for this circuit
print(distance(Graph.of(circuit.detector_error_model(decompose_errors=True))))
```

What this means in numbers: in a surface code with d = 5, 5 rounds and p = 0.001 for every operation, `g.distance` is 1,816, and the edges
weigh up to 527. So the promise covers every single edge, and sets of up to three likely ones. With equal weights it covers every two edges.
For many heavier errors `c = L(T)` is true, too, but the promise does not say for which ones. It is not a logical error rate.

Should you choose equal weights, to be certain of every (d − 1)/2 edges? If you want a low logical error rate, no: for the circuit above they
double it.

| Weights | `c = L(T)` for | Logical error rate, with its 95 % interval |
| --- | --- | --- |
| from the probabilities | every single edge, and up to three likely ones | 1.39 · 10⁻⁴ [1.33, 1.48] |
| all equal | every two edges | 2.83 · 10⁻⁴ [2.75, 2.95] |

If you need the certain number, for example because the probabilities are not known, this is how to get it:

```python
from scalerqec.decoder_language import WrittenProgram

def equal(model):
    g = Graph.of(model)
    edges = [(ends, flips, 1) for ends, flips, _ in g.edges]
    return WrittenProgram(decoders.union_find(), Graph(g.detectors, g.observables, edges))

print(Decoder(circuit, equal).review)                                   # g.distance is 3 now
print(logical_error_rate(circuit, decoder=equal))
```

Why it is true: think of each edge as shorter by what the clusters have filled of it. In a turn the edges around every odd cluster become
shorter by the same length. An odd number of errors goes out of such a cluster, so for each odd cluster the errors together become shorter by
at least this length. A set of edges that flips an observable and no detector can be chosen so that it goes into each cluster and out of it at
most once, so it becomes shorter by at most twice as much. At the start it is more than twice as long as the errors, and so it is before every
turn and at the end. The set `C` lies in edges that are full, so it has no length left. If `L(C) ≠ L(T)`, both together would be such a set,
but not longer than what is left of the errors.

If no set with the syndrome weighs less than `C`, and there is an answer, then `c = L(T)` for these errors, too (`Decoder.Lightest.right` in
`Below.lean`). `matching()` and `search()` do not promise that there is one, because their programs can refuse a proposal.

The proof also counts the turns of all loops, and says that the limits in the text are high enough. For the circuit above, 137,347 turns are
proved to be enough. In 2,000 shots at most about 13,400 were used, and about 3,100 in half of them.

Delfosse and Nickerson [proved the theorem](https://arxiv.org/abs/1709.06218) for equal weights and with erasures: `t` erasures and `s` errors with
`t + 2s < d`. An erased edge is one with weight 0 here, so theirs follows from the case with the weights 0 and 1. The library
[FTQCLean](https://github.com/LionSR/FTQCLean) has a machine-checked proof of their theorem for every graph, where the growth of the clusters is a
mathematical function. What is new here is any weights, and that the theorem is about a program: with words of 32 bits, limits for its loops,
and the instructions that run. We know of no earlier proof of this kind.

## Matching as one program

`blossom()` pairs the detectors that fired along shortest paths, so that all paths together weigh as little as possible. The boundary is one
more partner if their number is odd. It finds the same weight as PyMatching. This is proved for every matching graph, for the instructions that run:

```text
  { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }
  ∀ T, |∂T| ≤ 64 ∧ weight(T) < 2²³: { s = ∂T } ↦ { c ≠ ⊥ }
  ∀ T, 2·weight(T) < g.distance ∧ |∂T| ≤ 64 ∧ weight(T) < 2²³: { s = ∂T } ↦ { c = L(T) }
```

`T` are the errors that have happened, and `|∂T|` is how many detectors they fire. The last line follows from the others: `C` and `T` have the same syndrome,
and together they weigh less than `g.distance`. So `L(C) = L(T)`.

```python
blossom = decoders.blossom()
flips = stim.Circuit(str(five).replace("DEPOLARIZE1", "X_ERROR"))        # the five-qubit code with X errors only
print(logical_error_rate(three, decoder=blossom))                        # 0.028, which is 3p² − 2p³
print(logical_error_rate(flips, decoder=blossom))                        # 0.00856, which is 10p³(1 − p)² + 5p⁴(1 − p) + p⁵
print(blossom.derived)                                                   # the whole derivation
```

**Three qubits.** The graph is a line: boundary – `X₀` – detector 0 – `X₁` – detector 1 – `X₂` – boundary.

| Fired | Pair | `C` | The only other set with this syndrome |
| --- | --- | --- | --- |
| 0 | 0 – boundary | `X₀` | `X₁X₂` |
| 1 | 1 – boundary | `X₂` | `X₀X₁` |
| 0 and 1 | 0 – 1 | `X₁` | `X₀X₂` |

**Five qubits.** Each `X` is seen by one or two of the four checks. This is a line, too: boundary – `X₂` – 1 – `X₃` – 2 – `X₄` – 3 – `X₅` – 4 –
`X₁` – boundary. So each syndrome belongs to just one set of at most two errors, and this is `C`:

| | ··00 | ··01 | ··10 | ··11 |
|---|---|---|---|---|
| **00··** | none | X₁ | X₁X₅ | X₅ |
| **01··** | X₂X₃ | X₄X₅ | X₄ | X₁X₄ |
| **10··** | X₂ | X₁X₂ | X₃X₄ | X₂X₅ |
| **11··** | X₃ | X₁X₃ | X₂X₄ | X₃X₅ |

**A blossom.** Three detectors 1, 2, 3 fired, each 1 away from the other two. The boundary B is 3 away from 3, and 4 from 1 and 2. A pair can be
used if its `slack` is 0. In a search, `row[v, ·]` pairs all nodes reached so far but `v`:

| What happens | `mate` | `row` |
| --- | --- | --- |
| 1 looks for a partner: 1–2 can be used | 1–2 | |
| 3 looks for one: 3–1 can be used, so 2 could be left out in place of 3 | 1–2 | 3: 1–2, 2: 1–3 |
| 2–3 can be used, too: now 1, 2, 3 are one blossom, and each of them can be left out | 1–2 | 3: 1–2, 2: 1–3, 1: 2–3 |
| 3–B can be used: take the row of 3, and this pair | 1–2, 3–B | |

This weighs 1 + 3 = 4. Why is nothing lighter? At the end `high` is 5 for two nodes of the blossom, `Y` is 6, 6, 6 and 0, and for every pair
`2·cost + 2·high = slack + Y + Y`. In any pairing of the four nodes the `Y` add up to 18, and just one pair is inside of the blossom. So twice
its cost is at least 18 − 2·5 = 8.

**The proof** says just this for every graph: `Dual` is this equation. It is a derivation in Hoare logic, on the text of the program. Each line is a theorem in
Lean, and a line with others in it follows from them by the rule that stands there. This is the search; `blossom.derived` has all lines and all names:

```text
Pairs(f)      f[f[v]] = v and slack[v, f[v]] = 0;
              and high[v, w] ≤ max(h[v], h[w]) for v ≠ w, where h[v] = high[v, f[v]], or 0 if f[v] = v
Dual(Y)       2·cost[u, v] + 2·high[u, v] = slack[u, v] + Y[u] + Y[v] for u < v;
              slack[u, v] = slack[v, u], and slack[v, v] = 0
Matched(r)    Blossoms ∧ Rows ∧ Pairs(mate) ∧ Sizes(r·2²⁴), mate[v] ≠ v for v < r, and ∃ Y: Dual(Y),
              where Y[v] = 0 and the blossom of v is only v for each v with mate[v] = v
Free(r)       mate[r] = r, and else as Matched(r), but the blossom of r can have more nodes, Y[r] ≥ 0,
              and Sizes(r·2²⁴ + Y[r])

4            { Listing ∧ Costs(k) ∧ Matched(0) }
                 for r < k max 64                                                          by H-for, line 4.1
4.1            { Listing ∧ Costs(k) ∧ Matched(r) ∧ r < k }
                   while mate[r] = r max 64                                                by H-while, lines 4.1.1 and 4.1.2
4.1.1            { Listing ∧ Free(r) }
                     for x < k max 64                                                      by H-for
4.1.2            { Listing ∧ Costs(k) ∧ Searching(r) ∧ r < k }
                     opened ← 0 ; while mate[r] = r ∧ ¬ opened max 64                      by H-assign and H-while, lines 4.1.2.1 to 4.1.2.3
4.1.2.1            { Listing ∧ ¬ opened }
                       least ← 0xffffffff ; a ← 0 ; b ← 0 ; for u < k max 64               by H-assign and H-for
4.1.2.2            { Listing ∧ Costs(k) ∧ Searching(r) ∧ Least }
                       require least < 0xffffffff ; if least                               by H-require and H-if
                   { (¬ opened ∧ Searching(r) ∧ Joined) ∨ (opened ∧ Free(r)) }
4.1.2.3            { Listing ∧ Costs(k) ∧ ((¬ opened ∧ Searching(r) ∧ Joined) ∨ (opened ∧
                     Free(r))) }
                       if ¬ opened                                                         by H-if, lines 4.1.2.3.1 and 4.1.2.3.2
4.1.2.3.1 …
                   { (¬ opened ∧ (Matched(r + 1) ∨ Searching(r))) ∨ (opened ∧ Free(r)) }
                 { Matched(r + 1) ∨ Free(r) }
               { Matched(r + 1) }
5            { Listing ∧ Costs(k) ∧ Matched(k) }
                 out ← 0 ; for i < k max 64                                                by H-assign and H-for
             { Lightest }
```

**Outside of these limits** `c = ⊥` is possible, and such a shot counts as an error.

- **64 detectors**: in a surface code with d = 13, 13 rounds and p = 10⁻³ for every operation, 0.8 % of the shots have more, with both kinds of checks in one graph. With
  d = 9 it was none of a million shots. With only one kind of checks it is 1.1 % for d = 17.
- **A large graph** has fewer than 64, because the turns of all loops are counted in one word: 56 for d = 15 and 32 for d = 17, with both kinds of checks.
  `blossom.compile()(model).most_fired` says it for every graph.
- **2²³**: all edges of the graph for d = 13 together weigh less, for p from 10⁻⁴ on.

`matching()` is far faster: for d = 5, 5 rounds and p = 10⁻³ about 7 µs for a shot, and here 1.6 ms. But there the pairs are proposed from outside,
and a proposal can be refused. Here the whole search is in the program.

Jack Edmonds found the algorithm in 1965 (*Paths, trees, and flowers*). PyMatching has a fast form of it, the
[sparse blossom](https://arxiv.org/abs/2303.15933) of Higgott and Gidney. The form here keeps no trees and no nested blossoms.

## Four decoders with a proof on the whole program

`elimination()`, `one_turn()`, `lightest()` and `likeliest()` have their invariants in the text, and `.derived` shows the derivation line by line:

```python
ours = decoders.lightest()
print(ours)               # the program with its invariants
print(ours.derived)       # { before } command { after } by H-rule, for each line
```

- **`lightest()`** takes edges with any number of detectors, so the promise about half of the distance holds for color codes and for errors
  that both kinds of checks see, too.
- **`likeliest()`** is the measure for all others. No decoder at all fails less often than it by more than `g.edges/2³⁰` for each syndrome.
- **`elimination()`** uses the weights as the order. BP+OSD takes the order from belief propagation, and this order depends on the syndrome.
- **`one_turn()`** does so, too, with one turn: an edge comes earlier if more of its checks have fired. If just the error `e` has happened, an
  edge that does not come later than `e` has all the checks of `e` and no others. So if no two errors flip the same detectors, it is `e`. This is
  the whole reason, for the five-qubit code as for a bicycle code. `bp_osd()` has more turns. For ⟦72, 12, 6⟧ with bit flips of 2 % and
  perfect checks, `one_turn()` failed in 3,294 of 200,000 shots and `bp_osd()` in 1,834 of the same shots.

The two decoders with a table have `(g.edges + 1)·2^g.detectors` and `(g.edges + 1)·2^(g.detectors + g.observables)` numbers. The derivations are in `Table.lean`,
`Likeliest.lean`, `Elimination.lean` and `OneTurn.lean`.

*Which decoders have no such promise.* For matching in two passes, belief-matching, BP+OSD and relay BP we know of no condition on `T` that gives
`c = L(T)` for every graph, because the weights of the last step depend on the syndrome. For one code and one noise model this can be a theorem
of its own.

## A program that checks each answer

`matching()` has two steps for each shot:

1. A blossom algorithm in C++ *proposes* a correction. It also gives numbers that show that no other correction weighs less:
   the *hills*. A hill gives some detectors a height, up to its top. A detector that fired has the height zero or the full
   height, and the full height belongs to an odd number of them. So every correction crosses each level of the hill. If
   the hills together rise along no edge by more than its weight, then every correction weighs at least the sum of their tops.
2. A program *checks* the proposal: that the edges have the syndrome, that no edge is too steep, and that the edges weigh as much
   as the sum. If one of these is not so, the program refuses the proposal, and the decoder raises the error `Refused` instead of giving
   an answer. This has never happened.

Only the program matters for the promises. Whatever is proposed, it returns `L(C)` for a lightest set `C`, or nothing. `two_passes()` and `search()`
work in the same way. For `search()` the proposal is a search tree: each question divides the corrections into those that contain some
edge and those that do not, and at the end of each branch the detectors *pay* for what is left, never more for an edge than its weight.

The time grows with the number of detectors that fired and with the regions around them, not with the size of the graph. For rotated
surface codes with d rounds and p = 0.001 (one thread, both bases):

| d | detectors | instructions per shot | `matching()` | PyMatching |
|---|---|---|---|---|
| 5 | 120 | 840 | 3.0 µs | 0.7 µs |
| 9 | 720 | 7,000 | 28 µs | 5.0 µs |
| 17 | 4,896 | 59,000 | 0.25 ms | 0.050 ms |
| 25 | 15,600 | 204,000 | 0.97 ms | 0.26 ms |

With more noise PyMatching is further ahead: for d = 17 and p = 0.005, where 230 detectors of one basis fire in a shot, `matching()` takes about
15 times as long. Almost all of this time goes into the proposal, not into the proved program.

Matching takes graphs with positive weights, which means errors with a probability below one half, and at most 32 observables. Where errors
flip more than two detectors, as in quantum LDPC codes and color codes, `decoder="certified"` takes `search()`. It needs
`pip install "scalerqec[search]"`, and it is exact, so its time depends much more on the noise:

| code | rounds | p | instructions per shot | time per shot |
|---|---|---|---|---|
| surface, d = 5 | 5 | 0.001 | 6,900 | 0.06 ms |
| surface, d = 7 | 7 | 0.001 | 97,000 | 0.4 ms |
| [[72,12,6]] | 2 | 0.001 | 1.4 million | 4 ms |
| [[72,12,6]] | 6 | 0.0005 | 0.7 million | 4 ms |

A few shots with many errors take most of this time.

`two_passes()` matches as `"correlated"` does, and `two_passes(by_basis=True)` as `"correlated_by_basis"` ([the difference](automatic.md#which-decoder)). PyMatching does not tell its rules, so that these are the right ones is tested: for surface codes
with distance 3 to 17 both decoders gave the same answer in 99.97 % of the shots or more. The others are ties.

The program can also check the answers of *your own search*, if it returns the edges that it has found. An answer of minimum weight is
kept, and any other one is replaced:

```py
from scalerqec.searched import CertifiedHypergraph

decoder = CertifiedHypergraph(model, propose)     # propose: detection events -> edges of decoder.graph, one row per shot
```

`bp_osd()` and `union_find()` need no proposal: the program is the whole decoder. `bp_osd()` is there to be compared with. It computes with the
same integers as `"bposd"` and gave the same answers in all 241,000 shots that were compared, but it is some hundred times slower.

`with_heralds(union_find())` uses *heralds*, detectors that say where an error is likely, as after an erasure. What they say is in the
weights, and every shot has weights of its own. The promises stay proved, because they hold for all weights. That the weights are the right
ones is tested: in a surface code with d = 3 this decoder corrects every error on two erased qubits. The circuit says which detectors are
heralds with a tag, as in `DETECTOR[herald] rec[-1]`. For a circuit without tags there is `heralds`:

```py
decoder = decoders.with_heralds(decoders.union_find(), heralds=lambda at: at[3] == 1)     # at: the coordinates of a detector
```

It is slow: 0.4 ms per shot for d = 3 and 5 to 7 ms for d = 5. A union-find decoder in plain Python, written for this circuit alone, takes
0.2 ms and fails as often. There are two reasons. Our program looks at all edges of the graph each time the clusters grow, and not only at
those around a cluster. And its instructions are executed one after the other, as on the processor for which they are proved.

## A decoder of your own

`Majority` and `Lookup` are such texts. After the name there are the promises, which are what other people should read. This one takes every
matching graph:

```python
greedy = decoder("""
decoder Greedy (g : Graph₂, s : Syndrome)
    ⊨ total,
      { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) } ≔ {
  out ← 0 ; ghost bits x[g.edges] ;                          -- x is the set C
  for d < g.detectors
      invariant out = ⊕ e < g.edges, x[e]·g.flips[e]
      invariant ∀ v < g.detectors, s[v] ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v]) {
    if s[d] {
      best ← 0 ; least ← 0 ; pick ← 0 ;                      -- the best edge at d:
      for e ∈ g.near[d] {
        good ← 2 ;                                           -- as many of its detectors fired as possible,
        for v ∈ g.ends[e] { if s[v] { good ← good + 1 } else { good ← good - 1 } } ;
        if good > best ∨ (good = best ∧ g.weight[e] < least) {      -- and then the lightest one
          best ← good ; least ← g.weight[e] ; pick ← e
        }
      } ;
      out ← out ⊕ g.flips[pick] ; ghost x[pick] ← x[pick] ⊕ 1 ;
      for a ∈ g.ends[pick]
          invariant out = ⊕ e < g.edges, x[e]·g.flips[e]
          invariant ∀ v < g.detectors, s[v] ⊕ (⊕ b ∈ rest, (b = v)) ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v]) {
        s[a] ← s[a] ⊕ 1
      }
    }
  } ;
  for d < g.detectors invariant ∀ v < d, s[v] = 0 { require ¬ s[d] } ;   -- nothing is left
  return out
}
""")
print(logical_error_rate(circuit, decoder=greedy))
```

This text is a program in a small language with a meaning in Lean. It is compiled to machine code. Lean checks that this code is the program
and that it keeps the promises, and then all functions of ScaLERQEC take it.

It is a short example, not the best decoder. For this circuit its logical error rate is 2.2 %, and that of `matching()` 1.9 %. It goes through
the detectors only once. For distance 3 it always has an answer, because each detector has an edge to the boundary. **For distance 5 it has no
answer in about 16 % of the shots**, because a detector is left over. Each result has a warning that says how often there was no answer.

- In `g : Graph` each error of the circuit is one edge, with all its detectors, and the edges are sorted by their detectors: `{0}`, `{0, 1}`,
  `{1, 2}`, … In `g : Graph₂` an edge has at most two detectors, as for matching: larger errors are split into such edges, and a circuit with
  an error that cannot be split is refused.
- The graph `g` has `g.detectors`, `g.edges` and `g.observables`. For an edge `e` there are its detectors `g.ends[e]`, the observables that it
  flips, `g.flips[e]`, with one bit for each, and `g.weight[e]`. `g.near[d]` are the edges at a detector. The syndrome `s` has one bit for
  each detector.
- All numbers are words of 32 bits without a sign, so `0 - 1` is `0xffffffff`. `a <± b` compares them as numbers with a sign.
- `array parent[g.detectors + 1]` has a word for each entry and `bits seen[g.edges]` a bit, all 0 at the start.
- `for d < g.detectors` goes through 0, 1, …, and the end is not one of the numbers. `for a ≤ i < b` begins with `a`, and `for d ∈ g.ends[e]`
  goes through a list. After `max n` turns of a `while` there is no answer. A `for` needs `max` only if its ends do not follow from the graph.
- `def least(a, b) ≔ { … return c }` before the decoder is a part of its own. `x ← least(y, z)` calls it.

Every symbol has a second spelling in ASCII, such as `<-` for `←` and `|=` for `⊨`. The [reference](api/scalerqec.rst) has the whole language.
An error in the text has a message with its line and column.

| Promise | What is proved | For which graphs and syndromes |
| --- | --- | --- |
| `total` | The machine code ends, with the answer of the program or without one. | all, for every program |
| `steps ≤ n` | It ends after at most `K · T + a` instructions, where `T` is a number in its memory. | all. `T` is chosen so that this is at most `n`, and a program that would need more has no answer. |
| `{ any s } ↦ { c = ⊥ ∨ ∃ C, … }` | There is a set `C` behind each answer. | all, if the text has [invariants](#invariants) for it. Otherwise it is checked in every shot. |
| `∀ T, φ: { s = ∂T } ↦ { c = L(T) }` | The answer is `L(T)` for all these sets. | all, if the text has [invariants](#invariants) that speak of `T`, as `Majority` and `Lookup` do, and for `blossom()`, `union_find()`, `lightest()` and `one_turn()`. Otherwise nothing is proved: it is checked once for each graph. |
| `∀ T, φ: { s = ∂T } ↦ { c ≠ ⊥ }` | There is an answer for all these sets. | all, for `blossom()`, `elimination()`, `one_turn()`, `lightest()` and `likeliest()`. Otherwise it is checked once for each graph. |
| `lowest`, `likeliest(k)` | see [What a promise means](#what-a-promise-means) | all, for `elimination()` and `likeliest()`. Another program with such a promise is `NOT PROVED`. |

*Checked once for each graph*: when the decoder is made for a circuit, it runs for all sets `T` with the condition `φ`. If it returns something else
than `L(T)`, the error `PromiseBroken` names `T`. `decoder(model).proof` lets the kernel of Lean do the same, about 40,000 instructions in a second. This is no proof about the program, and it says so.

The condition `φ` has parts with `∧` between them, for example:

| Part | What it is about |
| --- | --- |
| `2·weight(T) < g.distance`, `2·\|T\| < g.edges`, `\|T\| ≤ 2`, `weight(T) < 1000` | the errors |
| `\|∂T\| ≤ 64` | how many detectors they fire |
| `g.edges = g.detectors + 1`, `g.edges < 1000`, `g.detectors·g.edges < 2³⁰` | the size of the graph |
| `∀ e < g.edges, \|g.ends[e]\| ≤ 2 ∧ g.weight[e] < 2³¹` | each edge |
| `∀ d < g.detectors, g.near[d] = {d, d + 1}`, `g.ends[e] ≠ ∅` | lists of the graph, as sets |

The parts about the graph can stand behind the promises, as `where G(g) ≔ …`. For a graph for which one is false, nothing is promised, and
a warning says so.

```python
model = circuit.detector_error_model(decompose_errors=True)
here = decoders.union_find()(model).proof       # what Lean proves for this circuit
here.check()
print(here)
```

- *No answer.* `require` with a false condition, a loop that reaches its limit and a place that an array does not have end the program without
  an answer. Such a shot counts as a logical error, and every method warns if there are any: `no answer for 3,360 of the 10,869 shots that
  it had to decode`. The tables of `sweep` and `threshold` say it for every point. Then the logical error rate may say more about a limit than about the decoder.
- *Not proved*: that the graph in the tables is the one of the circuit. Stim computes it. For one circuit with at most 5,000 edges, Lean checks
  that the tables are those of the graph that is written in the proof.

The union-find decoder is in the package as an example, in `written/union_find.decoder`. In a turn all odd clusters grow by the same length,
until the next edge is full. Only then do full edges join clusters, as in Algorithm 2 of
[Delfosse and Nickerson](https://arxiv.org/abs/1709.06218). This order matters: if a full edge joined clusters at once, a single error in
a repetition code of distance 7 could give `c ≠ L(T)`. Now `c = L(T)` for [every error below half of the
distance](#errors-below-half-of-the-distance).

### Without a proof

`Greedy` runs on every computer, because the package has a record that Lean has accepted just this program. If you change one line of it, there
is no record. Then Lean is asked when the decoder is used for the first time, and the answer is kept on your computer. If Lean is not there or
does not accept it, `logical_error_rate` and all other functions raise `Unproved`:

```text
Greedy: NOT PROVED. Lean has not checked that the machine code is this program, nor any of its promises: the proof is written
down, but there is no Lean here to check it ('scalerqec lean' says how to get it), and there is no record that it was checked.
To use it in spite of this, write decoder=Greedy.compile(unproved=True): then every result says so
```

There are two ways from here. One is [Lean](#checking-the-proofs-yourself). For `total` and `steps` you need no proof of your own. The other
is for the time while you still work on the decoder:

```py
print(logical_error_rate(circuit, decoder=greedy.compile(unproved=True)))
```

This is the same decoder, and Lean is not asked. Each result says that nobody has checked it, in `warnings` and when you print it. With
`unproved=True` in `logical_error_rate`, `compare`, `sweep` and the others, it is also so for programs and noise models without a proof.

### Invariants

A decoder can carry the reason why a promise about `c` is true. Then Lean proves it for every graph and every syndrome, and
nothing has to be checked in a shot. In `Greedy` these are its `invariant` lines, and the ghost `x`.

- An **invariant** is true before the loop and after each turn. A loop needs one only if it changes what the claim speaks of, and if what
  is known before it does not say enough. Looking for the best edge changes neither `s` nor `out`, so nothing has to be said about it.
- A **ghost** is only for the proof: no code is made for it, and no other line may read it. The ghost with one bit for each edge is
  the set `C`.
- `T[e]`, with the `T` of `∀ T, φ: …`, is 1 if the edge `e` is one of the errors that have happened. The program cannot read it. If an
  invariant speaks of `T`, Lean derives `{ s = ∂T } ↦ { c = L(T) }`, and so also that there is an answer. For this the program has only loops such as `for d < g.detectors` and `for d ∈ g.ends[e]`, no `while`.
- `old(x)` is the value at the start of the decoder. In the invariant of `for a ∈ g.ends[pick]`, `rest` is what is left of the list.
- Formulas are about natural numbers. They have `¬ ∧ ∨ →`, `∀ v < n, …`, `∃ v < n, …`, and the sums `Σ e < n, …` and `⊕ e < n, …`, also with
  `e ∈ g.near[v]`. `a << b` is `a·2ᵇ`. A quantifier goes on as far as it can. A sum needs parentheses unless it ends a comparison. There is no `−`.

`print(greedy.derived)` shows the derivation line by line: which rule of Hoare logic each part of the text takes, and from
which invariants the claim follows. Long invariants have names there: `I1[d := 0]` is `I1` with 0 in the place of `d`. `by H-frame` says that
a part changes nothing that matters.

## Decoders from outside

A decoder that was written elsewhere gets a specification, too. Nobody proves it, and it needs no flag, because it is checked while the decoder
runs. The check of the weight needs `pip install "scalerqec[search]"`:

```python
blossom = decoders.outside(
    "decoder PyMatching (g : Graph₂, s : Syndrome) ⊨ lightest, corrects(0) ≔ outside", "pymatching"
)
print(logical_error_rate(circuit, decoder=blossom))
print(blossom(circuit.detector_error_model(decompose_errors=True)).review)   # and what the checks can see for this circuit
```

The second argument is everything that `decoder=` takes. An answer that breaks a promise is still the answer of this decoder, so the
logical error rate does not change. It is counted, and the result has a warning with this number: `BROKE A PROMISE (…) for 12 of the 4,096
shots that it had to decode`.

- With `weight(C) ≤ weight(T)`, or `lightest`, and with `within k dB`, the answers are compared with the answer of `matching()`, whose proof does not depend on the other decoder. If the
  answers differ, an exact search decides whether both corrections have the same weight. If it takes too long, this is counted as well.
- `c = L(T)` is tried once for each circuit, for all sets `T` with the condition. If there are more than 50,000, they are not tried, and a
  warning says so.
- `∃ C, ∂C = s ∧ c = L(C)` alone, or `explains`: one sees only `c`, not `C`. If an undetected error can flip each observable, as in most
  codes, this is true for every `c`. So for decoders from outside this check is cheap but weak, and one with the weight says something. If the check says nothing for a circuit, a warning says this.
- `total` and `steps ≤ n` cannot be checked. They need the word `assume`.

`MonteLERcalc` with the processes of sinter does not check promises, and says so.

## Checking the proofs yourself

The proofs of our decoders come with a record that Lean has accepted them, so `print(ours)` says "proof recorded". To check them here, or to
prove a decoder of your own, Lean has to be on this computer, and the library `DecoderProof` has to be compiled once:

```bash
scalerqec lean                     # what is here, what is missing, how large it is and how long it takes
scalerqec lean --build decoders    # compiles the library that comes with the package
```

Nothing is downloaded or compiled without the second command. It took 8 minutes on our computer, one file at a time, and what it makes
takes 90 MB. Lean itself comes from [its own installer](https://lean-lang.org/install), and takes 3 GB.

`ours.lean` is the text that Lean checks. It has the program again, node by node, with these theorems:

| Theorem | What it says |
| --- | --- |
| `same` | For the first four decoders of the table: the text means the program in the library that the promises are about. `Memory.lean` says what such a text means. |
| `promises` | It keeps its promises for every graph. |
| `machine` | The proved compiler makes this machine code. |
| `text_named` | For all others: the text means this program, which has a number for each name. `Meant.lean` says what such a text means. |
| `source_named` | With its places in memory, this program is the DecoderIR program. Ghosts and invariants change nothing in it, and each check that is left out can never fail. |
| `explains` | `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }`, for every graph. `C` is the ghost. |
| `corrects_errors` | `∀ T, φ: { s = ∂T } ↦ { c = L(T) }`, for every graph. |

Lean also prints each text from its tree and compares it, without the comments. So what a person has to read is what a text means (`IR.lean`,
and `Memory.lean` or `Named.lean` and `Meant.lean`), and what a promise means (`Promises.lean`). The reader of texts and the compiler in
Python need no trust.

One thing between the theorems and the answers is not proved: the C++ code that fills the memory and executes the instructions, for a
processor of the kind RV32IM. Two other programs do the same work, slowly, and the tests compare them for random programs and random
shots: Lean, from the definitions in the theorems, and a hundred lines of Python that share no code with the engine:

```python
from scalerqec import CertifiedMatching

matching = CertifiedMatching(circuit.detector_error_model(decompose_errors=True))
shots = circuit.compile_detector_sampler().sample(100)
matching.replay(shots)             # raises an error if there is a difference
```
