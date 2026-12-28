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
      corrects T | 2·|T| < g.edges                                                        -- the errors
                 ∧ g.edges = g.detectors + 1 ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})    -- the code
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

It corrects every set `T` of errors on less than half of the qubits, for every number of qubits. `print(majority.proof)` shows why, line by line.
In front of a command stands what is known before it, `I1[d := 0]` is `I1` with 0 in the place of `d`, and `noise` is what the errors do to the
syndrome:

```text
noise     ∀ v < g.detectors, s[v] = ⊕ e ∈ g.near[v], T[e]
few       2·|T| < g.edges
G1        g.edges = g.detectors + 1
G2        ∀ d < g.detectors, g.near[d] = {d, d + 1}
G3        ∀ e < g.edges, g.flips[e] = (e = 0)
I1        x = T[0] ⊕ T[d]
I2        w = Σ 1 ≤ i < d + 1, T[0] ⊕ T[i]
corrects  (w > g.detectors − w) = ⊕ e < g.edges, T[e]·g.flips[e]

1    { noise }
         x ← 0 ; w ← 0                by H-assign and H-weaken
2    { noise ∧ I1[d := 0] ∧ I2[d := 0] }
         for d < g.detectors          by H-for, line 2.1
2.1    { noise ∧ I1 ∧ I2 ∧ d < g.detectors }
           x ← x ⊕ s[d] ; w ← w + x   by H-assign and H-weaken
       { noise ∧ I1[d := d + 1] ∧ I2[d := d + 1] }
     { noise ∧ I1[d := g.detectors] ∧ I2[d := g.detectors] }
∴  { noise ∧ few ∧ G1 ∧ G2 ∧ G3 } Majority { corrects }   by H-seq, lines 1 to 2, and H-weaken
few, G1, G2 and G3 hold at every line: they say nothing about a variable of the program.
Each loop has one more invariant: enough turns are left for the rest of the program. So there is an answer.
```

At the end, `w` is the number of qubits that differ from qubit 0. If qubit 0 is right, these are the `|T|` qubits with an error, less than half
of all. If not, they are the others, more than half.

**One wrong line, and Lean refuses the proof.** `w ← w + s[d]` counts the detectors that fired. Without a proof no function takes this decoder,
and [if you insist](#without-a-proof), it is wrong for the syndrome `{D0}`:

```text
PromiseBroken: Majority promises corrects T | 2·|T| < g.edges ∧ …, but it answers 0 for the edges with the detectors {D0},
which flip the observables 1 (as bits). The syndrome is {D0}
```

Lean also refuses `2·w > g.detectors`, which looks the same: numbers have 32 bits, and `2·w` is too large for them from more than 2³¹ qubits on.

## A table for the five-qubit code

If a code corrects one error, each error has a syndrome of its own. This decoder looks for the edge that has the syndrome:

```python
lookup = decoder("""
-- For a code that corrects one error, with up to 32 checks. Each edge of the graph is an error, such as
-- X on qubit 2, and g.ends has the checks that see it.
decoder Lookup (g : Graph, s : Syndrome)
    ⊨ total,
      corrects T | |T| ≤ 1                                                                -- the errors
                 ∧ g.detectors ≤ 32 ∧ ∀ e < g.edges, g.ends[e] ≠ ∅ ∧ ∀ f < e, g.ends[e] ≠ g.ends[f] ≔ {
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
print(ours.spec)          # decoder Matching (g : Graph₂, s : Syndrome, mem : Memory) ⊨ total, explains, lightest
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
| `matching()` | minimum-weight matching, the same as `decoder="certified"` | `total, explains, lightest` | 208 |
| `two_passes()` | matching in two passes, for errors that both kinds of checks see | `total, explains, two_passes` | 482 |
| `search()` | the fewest errors, for errors that flip any number of detectors | `total, explains, lightest` | 476 |
| `bp_osd()` | belief propagation with ordered statistics, the decoder `"bposd"`, and its variants (`osd="osd_cs"`, `"osd_e"`, `"osd_0"`, or `None` for belief propagation alone) | `total` | 3,563 |
| `union_find()` | clusters that grow, with weights | `total, explains, steps ≤ 300·(g.edges + g.detectors + 10)²`, and it [corrects all errors below half of the distance](#errors-below-half-of-the-distance) | 763 |

## What a promise means

A promise is a proposition in Lean about the runs of the program (`Promises.lean`):

| Promise | Meaning |
| --- | --- |
| `total` | For every syndrome the program stops, with an answer or without one, and it never leaves its memory. |
| `steps ≤ n` | It stops after at most `n` instructions. |
| `explains` | Every answer belongs to a correction that flips the detectors that fired. |
| `lightest` | No other such correction weighs less. |
| `within k` | No other such correction is lighter by more than `k`. `within k dB` is the same in dB. |
| `two_passes` | The correction is a lightest one for weights that another lightest correction has lowered. |
| `corrects T \| …` | `T` is any set of edges. If it satisfies the condition behind the bar, and just these edges have happened, there is an answer, and it is right. |
| `corrects(t)` | Short for `corrects T \| \|T\| ≤ t`: this is so for at most `t` edges. `corrects(0)`: it corrects nothing if nothing has fired. |

Each promise says how it is known: *proved for every graph*, *checked once for each graph*, *checked in every shot*, or `ASSUMED`,
if the word `assume` stands before it. "Proved" means derived with the rules of Hoare logic on the program, or, for `total` and `steps`, a
theorem about every program. A program that was only run on all errors of a circuit is *checked*. It says "proved" only if Lean has accepted the proof on this computer or in a record that comes
with the package. Otherwise it says `NOT PROVED`, and why, and [no function takes this decoder without a flag](#without-a-proof).

"Every graph" means every graph whose tables fit into 4 GB, with numbers below 2^32. A promise is about the decoder and its graph. It says
nothing about how often the decoder fails for a circuit: that is measured, as for every other decoder.

## Errors below half of the distance

`union_find()` has a promise about what it achieves. It is proved for every graph, and about the instructions that run:

```text
corrects T | 2·weight(T) < g.distance ∧ g.edges + g.detectors < 65526 ∧ ∀ e < g.edges, |g.ends[e]| ≤ 2 ∧ g.weight[e] < 2³¹
```

- **`g.distance`** is the weight of the lightest set of edges that flips an observable and no detector. If there is no such set, every number
  is below it. If all weights are equal, `2·weight(T) < g.distance` is the usual rule: fewer errors than half of the distance.
- **The weights** are the whole numbers with which the decoder computes: `64·ln((1 − p)/p)` for an edge with probability `p`, rounded, and at
  least 1. Both sides of `<` are sums of these numbers. So nothing is said about exact logarithms, and `g.distance` is no number of errors.
- **The edges** are those of the graph. An error with several parts is several edges. An error that flips an observable and no detector is not
  in the graph, because no decoder can do anything about it.
- **The other conditions**: an edge has at most two detectors, twice a weight fits into a word, and the graph is not so large that the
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
Many heavier errors are corrected, too, but the promise does not say which ones. It is not a logical error rate.

Should you choose equal weights, to be certain of every (d − 1)/2 edges? If you want a low logical error rate, no: for the circuit above they
double it.

| Weights | Certainly corrected | Logical error rate, with its 95 % interval |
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
turn and at the end. The correction lies in edges that are full, so it has no length left. If it were wrong, it would be such a set together
with the errors, but not longer than what is left of them.

A decoder that promises `lightest` is right for these errors, too, if it gives an answer (`Decoder.Lightest.right` in `Below.lean`). `corrects`
says also that there is one. `matching()` and `search()` do not promise this, because their programs refuse a proposal that is wrong.

The proof also counts the turns of all loops, and says that the limits in the text are high enough. For the circuit above, 137,347 turns are
proved to be enough. In 2,000 shots at most about 13,400 were used, and about 3,100 in half of them.

Delfosse and Nickerson [proved the theorem](https://arxiv.org/abs/1709.06218) for equal weights and with erasures: `t` erasures and `s` errors with
`t + 2s < d`. An erased edge is one with weight 0 here, so theirs follows from the case with the weights 0 and 1. The library
[FTQCLean](https://github.com/LionSR/FTQCLean) has a machine-checked proof of their theorem for every graph, where the growth of the clusters is a
mathematical function. What is new here is any weights, and that the theorem is about a program: with words of 32 bits, limits for its loops,
and the instructions that run. We know of no earlier proof of this kind.

## A program that checks each answer

`matching()` has two steps for each shot:

1. A blossom algorithm in C++ *proposes* a correction. It also gives numbers that show that no other correction weighs less:
   the *hills*. A hill gives some detectors a height, up to its top. A detector that fired has the height zero or the full
   height, and the full height belongs to an odd number of them. So every correction crosses each level of the hill. If
   the hills together rise along no edge by more than its weight, then every correction weighs at least the sum of their tops.
2. A program *checks* the proposal: that the edges explain the syndrome, that no edge is too steep, and that the edges weigh as much
   as the sum. If one of these is wrong, the program refuses the proposal, and the decoder raises the error `Refused` instead of giving
   an answer. This has never happened.

Only the program matters for the promises. Whatever is proposed, what it accepts is a correction of minimum weight. `two_passes()` and `search()`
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
decoder Greedy (g : Graph₂, s : Syndrome) ⊨ total, explains ≔ {
  out ← 0 ; ghost bits x[g.edges] ;                          -- x is the correction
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

It is a short example, not the best decoder. For this circuit it is wrong in 2.2 % of the shots, and `matching()` in 1.9 %. It goes through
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
| `total` | The machine code stops, with the answer of the program or without one. | all, for every program |
| `steps ≤ n` | It stops after at most `K · T + a` instructions, where `T` is a number in its memory. | all. `T` is chosen so that this is at most `n`, and a program that would need more has no answer. |
| `explains` | Every answer belongs to a correction that flips the detectors that fired. | all, if the text has [invariants](#invariants) for it. Otherwise it is checked in every shot. |
| `corrects T \| …` | The answer is right whenever a set of edges with this condition has happened. | all, if the text has [invariants](#invariants) that speak of `T`, as `Majority` and `Lookup` do, and for `union_find()`. Otherwise nothing is proved: it is checked once for each graph. |
| `corrects(t)` | The same for at most `t` edges. | nothing is proved: it is checked once for each graph. |

*Checked once for each graph*: when the decoder is made for a circuit, it runs for all sets of edges with this condition. If an answer is wrong,
the error `PromiseBroken` names the edges. `decoder(model).proof` lets the kernel of Lean do the same for `corrects(t)`, about 40,000
instructions in a second. This is no proof about the program, and it says so.

The condition behind the bar has parts with `∧` between them, for example:

| Part | What it is about |
| --- | --- |
| `2·weight(T) < g.distance`, `2·\|T\| < g.edges`, `\|T\| ≤ 2` | the errors |
| `g.edges = g.detectors + 1`, `g.edges < 1000` | the size of the graph |
| `∀ e < g.edges, \|g.ends[e]\| ≤ 2 ∧ g.weight[e] < 2³¹` | each edge |
| `∀ d < g.detectors, g.near[d] = {d, d + 1}`, `g.ends[e] ≠ ∅` | lists of the graph, as sets |

For a graph for which a part is false, nothing is promised, and a warning says so.

```python
model = circuit.detector_error_model(decompose_errors=True)
here = decoders.union_find()(model).proof       # what Lean proves for this circuit
here.check()
print(here)
```

- *No answer.* `require` with a false condition, a loop that reaches its limit and a wrong place in an array end the program without
  an answer. Such a shot counts as wrong, and every method warns if there are any: `no answer for 3,360 of the 10,869 shots that
  it had to decode`. The tables of `sweep` and `threshold` say it for every point. Then the logical error rate may say more about a limit than about the decoder.
- *Not proved*: that the graph in the tables is the one of the circuit. Stim computes it. For one circuit, Lean checks that the
  tables are those of the graph that is written in the proof.

The union-find decoder is in the package as an example, in `written/union_find.decoder`. In a turn all odd clusters grow by the same length,
until the next edge is full. Only then do full edges join clusters, as in Algorithm 2 of
[Delfosse and Nickerson](https://arxiv.org/abs/1709.06218). This order matters: if a full edge joined clusters at once, a single error in
a repetition code of distance 7 could be corrected wrongly. Now [every error below half of the distance](#errors-below-half-of-the-distance)
is corrected.

### Without a proof

`Greedy` runs on every computer, because the package has a record that Lean has accepted just this program. If you change one line of it, there
is no record. Then Lean is asked when the decoder is used for the first time, and the answer is kept on your computer. If Lean is not there or
does not accept it, `logical_error_rate` and all other functions raise `Unproved`:

```text
Greedy: NOT PROVED. Lean has not checked that the machine code is this program, nor that it keeps its promises (total and
explains): the proof is written down, but there is no Lean here to check it ('scalerqec lean' says how to get it), and
there is no record that it was checked. To use it in spite of this, write decoder=Greedy.compile(unproved=True): then every
result says so
```

There are two ways from here. One is [Lean](#checking-the-proofs-yourself). For `total` and `steps` you need no proof of your own. The other
is for the time while you still work on the decoder:

```py
print(logical_error_rate(circuit, decoder=greedy.compile(unproved=True)))
```

This is the same decoder, and Lean is not asked. Each result says that nobody has checked it, in `warnings` and when you print it. With
`unproved=True` in `logical_error_rate`, `compare`, `sweep` and the others, it is also so for programs and noise models without a proof.

### Invariants

A decoder can carry the reason why its answers are right. Then Lean proves `explains` or `corrects T | …` for every graph and every syndrome, and
nothing has to be checked in a shot. `Greedy` has a proof of `explains`: its `invariant` lines, and the ghost `x`.

- An **invariant** is true before the loop and after each turn. A loop needs one only if it changes what the claim speaks of, and if what
  is known before it does not say enough. Looking for the best edge changes neither `s` nor `out`, so nothing has to be said about it.
- A **ghost** is only for the proof: no code is made for it, and no other line may read it. The ghost with one bit for each edge is
  the correction.
- `T[e]`, with the `T` of `corrects T | …`, is 1 if the edge `e` is one of the errors that have happened. The program cannot read it. If an
  invariant speaks of `T`, Lean derives `corrects T | …` from what the errors do to the syndrome: `s[v] = ⊕ e ∈ g.near[v], T[e]`. It also
  proves that there is an answer. For this the program has only loops such as `for d < g.detectors` and `for d ∈ g.ends[e]`, no `while`.
- `old(x)` is the value at the start of the decoder. In the invariant of `for a ∈ g.ends[pick]`, `rest` is what is left of the list.
- Formulas are about natural numbers. They have `¬ ∧ ∨ →`, `∀ v < n, …`, `∃ v < n, …`, and the sums `Σ e < n, …` and `⊕ e < n, …`, also with
  `e ∈ g.near[v]`. `a << b` is `a·2ᵇ`. A quantifier goes on as far as it can. A sum needs parentheses unless it ends a comparison. There is no `−`.

`print(greedy.derived)` shows the derivation line by line: which rule of Hoare logic each part of the text takes, and from
which invariants the claim follows. `by H-frame` says that a part changes nothing that matters.

## Decoders from outside

A decoder that was written elsewhere gets a specification, too. Nobody proves it, and it needs no flag, because it is checked while the decoder
runs. The check of `lightest` needs `pip install "scalerqec[search]"`:

```python
blossom = decoders.outside(
    "decoder PyMatching (g : Graph₂, s : Syndrome) ⊨ explains, lightest, corrects(0) ≔ outside", "pymatching"
)
print(logical_error_rate(circuit, decoder=blossom))
print(blossom(circuit.detector_error_model(decompose_errors=True)).review)   # and what the checks can see for this circuit
```

The second argument is everything that `decoder=` takes. An answer that breaks a promise is still the answer of this decoder, so the
logical error rate does not change. It is counted, and the result has a warning such as `BROKE A PROMISE (lightest) for 12 of the 4,096
shots that it had to decode`.

- `lightest` and `within k dB` are compared with the answer of `matching()`, whose proof does not depend on the other decoder. If the
  answers differ, an exact search decides whether both corrections have the same weight. If it takes too long, this is counted as well.
- `corrects(t)` and `corrects T | …` are tried once for each circuit. If there are more than 50,000 sets of edges, they are not tried, and a
  warning says so.
- `explains`: an answer has only the observables, not the correction. If an undetected error can flip each observable, as in most
  codes, then every answer "explains" every possible syndrome. So for decoders from outside this check is cheap but weak, and
  `lightest` or `within k dB` is the one that says something. If the check says nothing for a circuit, a warning says this.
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
| `explains` | For every graph and every syndrome, an answer of the program is the one of the edges in the ghost, and these flip the detectors that fired. |
| `corrects_errors` | For every graph with this condition: if just the edges in `T` have happened, there is an answer, and it is what they flip. |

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
