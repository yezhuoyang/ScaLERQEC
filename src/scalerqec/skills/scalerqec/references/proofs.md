# Programs with proofs

A code, a circuit, a noise model or a decoder can say what it promises, as a Python function. ScaLERQEC finds the proof, or a decoder brings it as loop invariants, and Lean checks it. A theorem says how often an event
happens at the end. Use this if the user asks what is proved, or wants a decoder or a gadget that they can trust without reading its program.

**First look what is there.** Decoders, codes, rounds of checks, error rates and theorems about papers are proved already. Two papers with the same decoder need one proof of it, not two:

```python
from scalerqec import proved

print(proved.find("matching decoder for a surface code"))   # a line for each, with the Python that gives it
print(proved.of("Blossom"))                                  # the statement that Lean has checked, and for which graphs it holds
```

This is a complete example that you can change. The functions are read, not called: `requires` holds before, `ensures` after.

```python
from scalerqec.logicalq import *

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

@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}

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

@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)

for part in Rep3, Wait, Flip, Majority, Rep3Memory:
    print(part.proof.status)
```

```bash
scalerqec lean
```

* `print(x)` shows the text that Lean checks, `x.proof` the derivation, `x.review` what the promise says and what it leaves open.
* The user asks what a proof says, or finds it too long: `x.proof.view()`, and the topic "views".
* `x.proof.status` begins with ✓ (your Lean has checked it), ○ (Lean has checked this very text before, and the record came with the package), ✗ (NOT PROVED or REFUTED, with the reason) or
  ⚠ (it rests on an assumption). Only ✓ and ○ mean proved. Tell the user this line, and not only "verified".
* A changed text has no record. Then Lean is needed: `scalerqec lean` says whether this computer has it, and how to get it.
* You try many proofs? `scalerqec lean --stay` in the background keeps a Lean with loaded rules, and every program asks it. This saves 10 to 20 seconds for each proof. It takes 1 to 3 GB of memory and ends by
  itself. Ask the user first. `scalerqec lean --check mine.lean` says what Lean thinks of a file that you wrote.
* A program without a proof does not run, unless you say `unproved=True`. The result says so.
* If a proof stops, `x.proof.gap` names the first line that does not follow. Change the program or its specification, and say to the user which one. A weaker specification needs their yes.
* Say an error rate with its block, logical operator, input and noise: "the sign of Z̄(q) is another one than the decoder says", not "it fails".
* Many logical qubits: `all(Z̄[i](q) == 1 for i in range(12))` in `requires`, and `any(Z̄[i](q) != (-1) ** c[i] for i in range(12))` as the event. The text has `∀ i ∈ {0..11}, …` and `∃ i ∈ {0..11}, …`.
* Noise on some of the qubits is `with Flip(p).on(q[0], q[1]):`. The set stands in the theorem, always. The decoder does not know it, and gets the graph for all qubits.
  A decoder for such a case says so in its condition: `T[2] == 0` in `requires` is "no error at the edge 2".
* "Can another decoder do better?" `Rep3Memory.proof.every_decoder` proves the lower end alone, for every decoder that reads the same d. If it is ✓ or ○ and the theorem has `=`, none can.
* `logical_error_rate(Rep3Memory, p=0.1)` counts the event in shots. This is a check beside the proof. So is a run of the decoder on every error: no part of a proof comes from it.

## Surface codes

```python
from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import error_rate

circuit = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(rounds=3, common_readout=True))
rate = error_rate(circuit, "blossom on one basis", at_most="1/700")
print(rate.claim)               # "proved", "refuted" or "open"
print(rate.derivation())        # both ends, line by line
```

* `rate.lower` and `rate.upper` are bounds: each is the last line of a derivation that Lean has checked. One is None if there is no derivation for it. Then say that no bound is known.
* Only `"blossom"` and `"matching"`, each also with `" on one basis"`, have an upper end. For PyMatching and all other decoders there is none. For more than 64 detectors, take `"blossom on one basis"`.
* Name the event. With `blossom` both ends are about c = ⊥ ∨ c ≠ L(T). With `matching` the upper end is about c ≠ ⊥ ∧ c ≠ L(T).
* `rate.measured` is a cross-check from another method, and no bound. Never fill a gap in a table of bounds with it.

## One theorem for every p

```python
from scalerqec.certify import surface_memory

memory = surface_memory(7)
low, high = memory.at(1e-4, rounds=7)      # 1.69e-9 and 4.30e-9, proved, at once
memory.decoder                             # the decoder of both ends: logical_error_rate(circuit, decoder=memory.decoder)
memory.least(1e-4, rounds=7)               # 4.15e-10, for every decoder that reads the Z checks
```

* It is about the rotated surface code with d = 3, 5, 7, 9 or 11, the noise SD6, every p up to 1/1000 and 1 to 100000 rounds. Take it before you ask Lean for one circuit.
* Both ends are about the program `matching` with the weights that `print(memory)` names, not about PyMatching. For PyMatching and all other decoders only `least` is proved.
* With d rounds and p = 1/1000 its ends are a factor of 2.3 (d = 3), 5.4, 15, 51 and 470 (d = 11) apart, at p = 1/2000 2.1 to 12, and at p = 1/10000 1.9 to 3.1. Say so when you give them.
* `weights="balanced"` is another decoder. Its ends are closer (a factor of 1.2 to 1.3 for p ≤ 1e-5 and d rounds), and it fails up to twice as often.
* One theorem with p as a variable costs about as much as one for a single p. So write `p: ℝ` and a formula, not a theorem for each point of a curve.

* **"Which distance do I need?"** `distance_for(1e-12, p=1e-4)`, also with `rounds=1000`: the smallest distance that is proved to be enough, those that are proved not to be, and those that are open. No sample and no Lean. `found.decoder` is the decoder for which it is proved.
* For other odd distances, and for p from 1/1000 to 1/580, `every_surface_memory().at(1e-4, distance=25)`. Its ends are far apart, so take it only where `surface_memory` has nothing.
* Other noise: `every_surface_memory(SI1000NoiseModel)` for p up to 1/1200, and `distance_for(..., noise=SI1000NoiseModel)`. Also a function from p to a `NoiseModel` of your own, if each rate is a number times p; then Lean proves it now, in seconds.

## A memory with your own round or noise

```python
from scalerqec.claims import memory_rate
from scalerqec.logicalq.noises import SD6
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

Memory = memory_program(SurfaceRound)  # a round of all checks, again and again: Memory(distance, rounds)
rate = memory_rate(Memory(3, 3), SD6, p="1/1000")
low, high = rate.at()  # both ends, found in a second
rate.proof.check()  # only now they are proved: Lean needs two minutes or more, and up to 5 GB
```

* **Ask `print(forecast(Memory(5, 3), SD6, p="1/1000"))` first**, also from `scalerqec.claims`. In seconds it says from samples how many errors a proof has to count, how close its ends will be, and up to which p a smaller number is enough.
  It costs no Lean and few words. If it says that nine errors are needed, take a smaller p or `surface_memory`, and do not start a search. Never write its numbers as ends.
* Take `memory_rate` before you write a theorem about a memory yourself. It picks the form of the theorem, and `print(rate)` says which one, and why the others are not for this case.
* `scalerqec.logicalq.noises` has the models that many papers share, with proved promises: SD6, SI1000, bit and phase flips, and others. Import one before you write it again.
* `up_to="1/200", at=[...]` instead of `p` gives one theorem for a whole curve. This costs about as much as one p, so do not prove the points one by one.
* `keep="rounds"` is post-selection: only the shots count in which no detector of the rounds fires. `rate.often(p)` has both ends of how often this is, and `rate.at(p)` those of their error rate.
* `memory_curve(d)`, for d = 3, 5, 7, 9 and 11, is one theorem for every number of rounds and every p ≤ 1/1000: `curve.at("1/10000", rounds=100)`. All five are recorded, so take them first for the rotated surface code with SD6. They are about every decoder that answers with a lightest set for their whole numbers as weights, such as `curve.decoder`.
* For PyMatching with its own weights take `memory_curve(3, weights="near")`: it is about all weights in some ranges, and `curve.covers(model)` calculates whether PyMatching's weights are in them. Its ends are further apart. That PyMatching finds a lightest set is only tested: say so.
* **No proof about the decoder, such as BP+OSD?** `least_rate(cycle.memory(6, "X", detectors="X"), SD6, at=["1/1000"])` finds a lower end for every decoder that reads d, for codes such as [[72,12,6]]. There is no upper end: say "one end", and never call the number reproduced.
* The ends of `memory_rate` are about every decoder that stays within 1/20 of a lightest set of edges. `Blossom` is proved to be one. PyMatching is only tested to be one: say so.
* Look how far apart the ends are. They hold in any case, but for distance 5 with three rounds at p = 1/100 they are 1.2e-4 and 0.78, which says nothing. For p = 1/1000 they are 4.07e-5 and 1.88e-4.
* More than 18 detectors that count for L need `pip install "scalerqec[proofs]"` for a good search. If no form is for this memory, there is an error with the reason: say that no bound is known.
* **A circuit that prepares a state, with post-selection**: `kept_rate(Prepare, SD6, up_to="1/100", at=["1/1000"])`. The program gives back a block `q`, its specification says which results are 0 and what the logical operator is (`1 >> Z̄(q)`), and `tick()` stands between its time steps. `rate.at(p)` has both ends of the error rate of the kept shots, `rate.often(p)` those of how often a shot is kept. Lean needs about a minute.
* More forms, for color codes and for two or more logical qubits: `scalerqec.claims.schemes`.

## A case of your own

If the code, the circuit, the noise or the logical operation changes, the specification and its proof are made again for this case, even if the decoder stays the same. Only the rules stay. This is how the theorem about five qubits was found:

1. **Measure the rate.** For p = 0.1 the event happens with probability 0.0795.
2. **Search** for the errors after which it happens. `print(FiveMemory.table)` counts them: all 90 errors on two qubits are among them. Each looks to the checks like one error on one qubit, for which `Lookup` promises
   its answer, and they differ by X̄, Ȳ or Z̄.
3. **Write the specification** that this case needs: which block, which operators, which input, which p. The event with Z̄ alone is another number: it begins with (20/3)·p².
4. **Derive it**, line by line, with the same rules. Steps 1 and 2 only show what to write. They are no part of the proof.
5. **Compare both ends**, and refine where the bound is lost. For p = 0.1 they are 0.0729 and 0.1. All of the difference comes from errors on three or more qubits.

The five-qubit example, with both ends proved: https://yezhuoyang.github.io/ScaLERQEC/one_example.html
