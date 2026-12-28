# Prove a logical error rate

You get a fixed claim about a noisy quantum circuit and a decoder, and you write a Lean 4 proof of it.  An independent judge
then checks your proof against its own copy of the claim.

## Files

Your directory is `@FOLDER@`.

* `Statement.lean`: the claim, `LerProof.Task.Goal : Prop`.  Do not edit it.  It defines
  * `task.circuit : Circuit`, read from `circuit.stim`;
  * `task.graph : Graph` if the claim mentions a graph, read from `graph.txt` (one edge per line,
    `weight | detectors | observables`; an edge may have more than two detectors);
  * `task.tables : List Nat` if the claim is about one decoder that is given by its answers, read from `decoder.table`
    (one hexadecimal number for each observable; bit `s` is the answer for the syndrome `s`).
* `statement.txt`: the same circuit in plain text, one operation per line, as Lean stores it.  Probabilities are multiples of
  `1 / den`; a noisy operation lists its faults as `p | bit flips | phase flips | inverted results`, separated by `;`.
* `Proof.lean`: **your file.**  It imports `Statement` and ends with `theorem LerProof.Task.goal : Task.Goal`.
  If it gets too large or too slow, move parts into `Step1.lean`, `Step2.lean`, … (exactly these names).  `Step1` may import
  `Statement`, `Step2` may import `Step1`, and so on, and `Proof` imports them.

## Commands

    @PYTHON@ -m scalerqec.certify compile "@FOLDER@" Proof     # or Step1, ...; prints Lean's messages
    @PYTHON@ -m scalerqec.certify verify "@FOLDER@"            # the judge

You are done when the judge prints `accepted`.  It compiles your files in a copy of the directory and takes from them the
definitions, theorems and inductive types that `goal` needs, as plain text.  The kernel then checks every one of them again,
on top of the library and of the judge's own copy of the claim.  So a proof counts only if the kernel accepts it: no `sorry`,
no `native_decide`, and no axioms except `propext`, `Classical.choice` and `Quot.sound`.

## What the claim means

The library is in `@LIBRARY@` (Lean 4.33.1 core only: no Mathlib, no Batteries; already compiled; read only).

* `Circuit.lean`: `Circuit.ler C D` is the probability that the answer `D s` of the decoder for the detectors `s` (bit `d` is
  detector `d`) differs from the observables that were flipped (bit `j` is observable `j`).  The faults of one noisy operation
  exclude each other.
* `Spec.lean`: `MinWeight G D κ` says for each syndrome `s` that some set of edges explains: `D s` belongs to an explanation
  whose weight is at most the minimum plus `κ`.  A claim about all such decoders covers every way to break ties, so an error
  pattern counts as soon as one of the tied answers is wrong.
* A claim of the form `(∃ D, P D) ∧ ∀ D, P D → …` also asks for one decoder with the property `P`.  For `MinWeight G`
  take `lightest G` (`lightest_minWeight` in `Lightest.lean`).
* `Several.lean`: `Exact.lookAll sel tables` is the decoder that looks at the detectors `sel` and answers from the tables.

## A plan that has worked

**1. Compute the true value first**, by enumeration or sampling, for the worst decoder that the claim allows.  Compare it with
the bound: this tells how much a simple argument may lose.

**2. Forget the circuit.**  A *symptom* is a set of detectors and observables that some fault flips.  Put

    circuit_symptoms task "circuit.stim" "graph.txt"      -- without "graph.txt" if there is no graph

into a file that imports `Statement` and `LerProof`.  It takes seconds and gives

* `task.symptoms : Graph` (numerator of the total probability, detectors, observables; `show_statement task "file"` writes it
  to a file), and the same data as `task.dets`, `task.obs : List Nat` (masks) and `task.price : Nat → Rat`;
* `task.noise : Symptoms task.circuit task.dets task.obs task.price`.  With it, `task.noise.ler_eq D` says
  `task.circuit.ler D = task.noise.Pr fun y => D (pick task.dets y) ≠ pick task.obs y`, where `y : Nat → Bool` tells which
  symptoms have occurred an odd number of times;
* `task.made : Made task.graph task.parts task.dets task.obs`: of which edges of the graph the symptoms are made.  The first
  symptoms are the edges, in the order of `graph.txt`.  If there are no others, `task.same` says so.

**3. The deterministic part**: which sets of symptoms can make a decoder err?  `Rules.lean` has the general facts, for graphs
with any number of detectors on an edge and any number of observables:

* `MinWeight.half_same hD task.same err`, or `task.made.half hD err`: if a decoder within the contract errs on `y`, there is an
  irreducible logical operator `z` (a set of edges that flips no detector but some observable) whose edges outside `y` weigh at
  most as much as those inside, up to `κ`;
* `Graph.Best.exchange`: the same comparison for any set of edges that flips no detector;
* `few_or_many n k y`: either fewer than `k` of the first `n` symptoms have occurred, and then they are one of the sets
  `F ∈ subsets n j` with `j < k`, or some `F ∈ subsets n k` has occurred completely.  `pick_congr` and `pick_picked` compute
  the detectors and observables of a set `F`;
* if every edge has at most two detectors: `Graph.lean` (`Net.trail`: the difference to the correction contains a path) and
  `Chain.lean` (`chain_cover`: this path as a search), both for one observable between two boundaries.  `Fewest.lean` has the
  path with the fewest faults: no part of it can be improved;
* if the graph has parts that share no detectors: `Project.lean`.  `MinWeight.perm` (`Lightest.lean`) puts the edges into
  another order.

**4. The probabilistic part**: how likely are these sets?

* `task.noise.cover 𝓕 h`: if every bad `y` contains one of the sets in the list `𝓕`, the probability is at most
  `rsum 𝓕 (wgt task.price)`, the sum of the products of the prices.  `rsum_wgt` turns this into a whole number;
* `task.noise.many n k`: at least `k` symptoms occur with probability at most `T ^ k / k!` for the sum `T` of all prices;
* `task.noise.mono`, `task.noise.either`: monotonicity, and the bound for two reasons;
* `Circuit.Obligations` (`Couple.lean`): the list of everything that has to be supplied, with `noise := task.noise`;
* `Circuit.Exploration` (`Couple.lean`, `Explore.lean`): a search that names bad sets of symptoms, and a potential `Φ` on its
  states that satisfies one local inequality per state.  Use a potential when there are too many sets to list;
* `ler_le_union` (`Union.lean`): if all weights are one, it is enough to know for each size `w` how many logical operators have
  `w` edges.  Half of the edges of one of them must have occurred, and the union bound adds up these events.

A typical proof lists the bad single symptoms and the bad pairs, has the kernel check that all other singles and pairs are
decoded correctly, and gives up all triples.  If all triples together cost too much, leave out those that contain a pair which
is already on the list, or count only triples that can be half of a logical operator.

**5. Finite checks belong into the kernel.**  Write a function to `Bool`, prove once that `true` means what you need, and
evaluate it with `decide +kernel` or `Eq.refl true`.

* The kernel computes `Nat` operations (`+`, `*`, `/`, `%`, `<<<`, `>>>`, `&&&`, `|||`, `^^^`, `Nat.testBit`, `Nat.beq`, `Nat.ble`)
  with GMP.  A check on numbers with a million bits is fast, a recursion over a million list entries is not.  So pack a table
  into one number with a lane for each entry: see `Lanes.lean`, `Vec.lean`, `Table.lean`.
* In loops use plain recursors (`List.rec`, `Nat.rec`, `Bool.rec`) and `Nat` functions instead of `if`, `match` and `let`; this
  can be fifty times faster.  `force n f` computes the number `n` before the loop goes on.
* Look things up with `Tree.get` (`Check.lean`) or in a packed number, not with `List.getD`: evaluated terms are cached, and
  long lists fill the memory.
* Numbers that a program has computed go into the file as literals, or a small `elab` command reads them from a file, as in
  `LoadSymptoms.lean`.  The functions `define`, `prove` and `evaluate` in `Load.lean` add a definition, a theorem, and a check
  that the kernel evaluates.

## Other ways

**Exact results.**  If the decoder looks at `n` detectors and there are `k` observables with `n + k ≤ 20` or so, the kernel can
compute the exact rate.  `exact_circuit small "circuit.stim" "layout.txt"` (see `LoadExact.lean`; the function
`scalerqec.certify.exact.layout_text(look, [], [], [])` writes the file) computes the joint distribution, and
`exact_table small dec "decoder.table"` proves two-sided bounds `small.dec.ler` for `small.circuit`.

**Matching graphs.**  If each fault flips at most two detectors and there is one observable between two boundaries,
`circuit_certificate` proves a bound from a file with tables.  `scalerqec.certify.chain` computes it with `LoadLocal.lean`, or
`scalerqec.certify.fewest` with `LoadFewest.lean`, which gives a lower bound and takes longer.

**Many observables, faults with three or more detectors.**  `cluster_certificate run "circuit.stim" "file"` counts logical
operators and proves a bound for every decoder that explains each syndrome with the fewest symptoms
(`scalerqec.certify.cluster` computes the file, `LoadCluster.lean` lists the theorems).  It defines its own circuit and graph.
The graph has the weight one for each edge.  `Forest.lean` and `Cycles.lean` explain the search.

## Hints

* `decide` gets stuck on inequalities of `Rat`; `decide +kernel` and `grind` work.  Core has few lemmas about `Rat`, but `grind`
  knows its arithmetic.
* `Nat.beq_eq`, `Nat.ble_eq` and `Nat.blt_eq` are equations between propositions: use them with `rw` or `simp only`.
* `#eval` does not work for the constants that these commands define, because they have no compiled code.  Compute outside of
  Lean, or use `#reduce` for small terms.
* If Lean says that the maximum recursion depth has been reached, the elaborator has unfolded a large constant.  State the
  lemma for a variable and apply it to the constant in a separate step.
* Do not change anything outside your directory.  Inside it you may write programs that compute tables or certificates, and
  generate Lean text from them.  This Python has numpy, stim, pymatching and scalerqec.
* Run one Lean process at a time.  A file should compile in less than ten minutes and with less than 6 GB of memory.
