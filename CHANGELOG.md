# Changelog

## Next version

### New

- `Test`: a program, its noise, its decoder, and what is claimed about them, such as `P[fail] <= 1/100 by measure` or `E[attempts] <= 1.02 by measure`. A claim is CONFIRMED, REFUTED or OPEN, decided
  with a 99.9 % interval that also allows for many claims and many runs. `test.review` is one page about what was tested, how each number is known, and which part of this way is proved. A
  test is also a text, which `test(...)` reads: `test Memory (d : ℕ) (p : ℝ) ⊨ ℙ[fail] ≤ 1/100 for d ∈ {3, 5}, p = 1/1000 by measure ≔ memory(surface_code(d), d) | SI1000(p)`. Claims can be about
  many distances and rates, about pseudothresholds, and about published numbers with their source and their error, which are confirmed, refuted or left open, too.
  For a program with the specification `(−1)^x ↦ (−1)^L`, a claim can say what it is for: `ℙ[L ≠ x] ≤ 1/100`, the result is not the bit that went in. The review says for which x it was measured.
  [docs/claims.md](docs/claims.md)
- The published results that ScaLERQEC measures again have pages with plots: `python reproductions/papers.py --show` opens one over all papers, and one for each of them. They begin with the answer and
  its picture: how many curves agree, and how well. Then come the published curves with our points, every number with both errors, and what was run for it. They say what the errors in each paper are. Where a paper does not say what its error bars mean, they say what we assumed, and what would change.
- LogicalQ, a language for codes and logical operations in which every program has a specification: what it does to Pauli operators. `scalerqec.logicalq` finds the proof, Lean checks it, and without a proof there is no circuit, except if you ask for it. Codes have a specification, too: ⟦n, k, d⟧, the logical operators, and promises about the checks. All of them
  are proved; rotated surface codes, XZZX, toric, planar and Iceberg codes for every size. A program can be a text, or it is built in Python step by step, as in Stim. If a specification is not true, you see results for which it fails: `for x = 1, z = 0: X(a) becomes −X(b)`.
  The proof is shown as `{ A } command { B } by H-rule`, in color. It is read from the text that Lean checks, and Python checks every line again.
  No rule is missing: Lean has a proof that every true specification of a program without recursion can be proved with these rules. The page says what this needs.
  The package has the rules in Lean, too, and `scalerqec lean --build logicalq` compiles them, so that Lean can check programs of your own.
  Without Lean you can use everything that has a record in the package: `recorded()` in `scalerqec.logicalq` prints these codes, rounds and experiments with their sizes. With Lean, the records count, too, so nobody
  waits for a proof that is known, and `proof.check()` lets your own Lean check it. If Lean works for more than three seconds, a line says so, and Ctrl-C stops it.
  [docs/language.md](docs/language.md)
- Rounds that measure all checks of a code, as programs of LogicalQ with a specification: `SurfaceRound`, `ToricRound`, `PlanarRound`, `bicycle_round` and `checks_round` in `scalerqec.logicalq.rounds`. `codes.surface_code`, `toric_code`, `planar_code` and `stability_patch` are made from these texts now. They give the same matrices, the same
  gates and the same circuits as before. `code.check_matrices(round)` does the same for a code of yours.
- Proved in Lean: fixed Pauli errors change every line of a specification by one sign, which is the same in every course of events. So a detector has one value for these errors, also in a program that decides
  about Pauli operators by a parity of results, or that discards shots if a detector is wrong (`LogicalQ/Seen.lean`).
- `Outer ∘ Inner`, a code inside a code: `code Yoked (m d : ℕ) ⊨ ⟦(2·m + 2)·d², 2·m, 2·d⟧, CSS ≔ Iceberg(m) ∘ Surface(d)`. Lean has proved for all pairs of codes that the distance is at least the product of
  the two distances. New in the library: `SurfacePatches`, `YokedSurface` and `YokedSurfaceY`, proved for every size, and `Qubits` and `ParityY` as outer codes. `concatenated` makes such a code in Python.
- `program.repeated`: one proof that any number of rounds of a program meets its specification, with the results of every round. The rule is H-repeat, and Lean has proved it for every program that gives back
  what it gets. `memory(...)` and `trial(...)` of a program with a proof need no `unproved=True` any more. What stands before and after the rounds is not in this proof; the review of a `Test` says so.
- `logical_error_rate` and `Test` take programs of LogicalQ: `logical_error_rate(SurfaceRound(5).memory(rounds=20), noise=SI1000NoiseModel(0.001))`. The detectors and the observables are the lines of the specification, so a failure is a line that is not true at the end. The review of a `Test` shows the
  specifications of the program, of its code and of its noise, and whether they are proved.
- Types for blocks of a code whose checks are not all 1: `q : Surface(3)[s]` says that check i is `(−1)^s[i]`, with bits `s` that the program returns or takes, and `q : Surface(3)[?]` says nothing about them. So a round that measures the checks can take every block, a correction can be a program with a specification of its own, and programs of several rounds can have a specification about their results. If the left side of a line changes the value of a check, the type has to say what this value is; otherwise the line is refused, and the message says what to write.
- A whole experiment can be one program of LogicalQ with one specification: a memory with n rounds takes the bit `x`, and `(−1)^x ↦ (−1)^L` says that the result L is x. New for this: bits that go in, and `compile(x=1)`; tables of bits, `d : 𝔹^(n × 8)` with `d[r, i]`; `q ← Zero` for a program into which nothing
  goes; and `Surface(3).Z̄(m)` for the value of an operator of a code, from the results `m` of its qubits. The review says which bits no line is about.
- `memory_program(round)` in `scalerqec.logicalq.rounds` writes a whole memory experiment as one program for a round of the library, with noise in its first and its last step: `memory_program(SurfaceRound, "X")(5, 15)`. `trial.covers` says what a proof is about, in
  the words of every page: "every number of rounds, ends perfect" or "this distance and this number of rounds, ends included".
- `SurfaceRoundH`, the round of `stim.Circuit.generated` as a program with a specification. `memory_program(SurfaceRoundH, tick=False)` has the errors of the circuit of Stim, with the same probabilities, and `even=True` is for
  even distances. `detectors="X"` in `memory_program`, `memory` and `trial` hides the results of the Z checks from the decoder.
  `detectors=range(16)` is for a round that measures only some checks of its code.
- More rounds as programs: `SurfaceRectangleRoundCZ` and `bicycle_round(code, gates="CZ")` for machines with CZ and Hadamard gates, and `direct_round(code)`, which measures every check as one product, for noise on the qubits of the
  code alone. `memory_program(..., apart="start end")` prepares and measures these qubits in time steps of their own.
- `Color`, the triangular color code with hexagons for every odd distance, and `ColorRound`, the round of seven steps of gates of arXiv:2404.07482. Each size has a proof of its own.
- `python reproductions/circuits.py`: every published result that was measured again has a fingerprint of its circuit and of the errors that its decoder expects, and a test builds both again and compares. So a script
  cannot silently build something else than what was counted.
- `python reproductions/programs.py`: what Lean says about the programs of the published results. The pages name the sizes that Lean has checked, and those for which only ScaLERQEC has found a proof. The records are
  in `reproductions/programs.json`, so nobody needs Lean for them.
- `program.trial(observables=["L"])`: the lines about the result L are what can fail, also if L is known without noise, as in a stability experiment.
- A program with many lines is checked at once: the circuit of a memory with d = 11 and 33 rounds is there after 8 seconds. When a program is called again, its ancillas are the same qubits.
- `goal` and `prove`: a person or an AI agent can write the proof of a LogicalQ program, code or noise model, line by line as proofs are printed, or in Lean. The statement is always written by ScaLERQEC, and nobody has to trust the author of the proof.
- Noise models are texts of the same language, with a specification: `noise SI1000 (p : ℝ) ⊨ p ≤ 1/5, each ≤ 5·p ≔ gate₂ ↦ depolarize₂(p) after ; ...`. A rule says what happens at the gates, resets, measurements, idle qubits or marks of a circuit; rates can come from tables for every
  qubit and every pair, and depend on what else happens in the same time step. Lean proves the promises for every circuit and all values in the range, and the table of what happens where; a wrong promise is refused with an example. `model.on(circuit)` gives one circuit with its noise and a proof that this is the noise of the model.
  `model.on(circuit).outcomes` is the exact law of the reports, detectors and observables, as a table with a proof that starts from Born's rule.
  `erase(p)` and `{erased : p, others : q}` are errors that report themselves. Each report is one more result, with a detector that has the tag `herald`, and all other detectors look at the same results as before. In a program with
  decisions, the decoder of each path sees them, too. The promise `unreported ≤ e` bounds the errors that nobody sees. `gate₂ = p`, `measure = 5·p` or `idle and wait = …` are promises from both sides: at every such place, something happens with
  exactly this probability, so a model in which too little happens is refused. Which error it is, the rules say. The page of a proof names the places for which there is only an upper bound. `SD6NoiseModel`, `SI1000NoiseModel`,
  `EM3NoiseModel`, `SIDNoiseModel` and `NoiseModel` have such promises for all their places.
  `Noise` builds the same models in Python. [docs/noise.md](docs/noise.md)
- `unproved=True` in every function that takes programs, codes or noise models with a specification: `logical_error_rate`, `diagnose`, `compare`, `sweep`, `threshold`, `same_experiment`, `Test` and
  `code.check_matrices`. Without it they refuse what is not proved. With it, the result or a warning says what has no proof. `sweep` and `threshold` take functions that return programs of LogicalQ.
  The names of earlier versions, such as `SD6NoiseModel(p)`, are not refused: for a p outside the range of their proof they run as before, and the results say `SPECIFICATION NOT PROVED`.
- `check_all` in `scalerqec.language` asks Lean about several proofs in one run. Lean loads its rules once and not for every proof, and each proof has the answer that it would have alone.
- Noise models with the rule `at round` need no marks for the memory of a LogicalQ program: its data qubits are those that go in. If none go in, they are the blocks that the program gives to its rounds.
- `memory(..., marks=True)` and `stability(..., marks=True)` write `I_ERROR[round]` on the data qubits once in every round, for noise models such as code capacity and phenomenological noise. The mark does nothing in Stim and in ScaLERQEC.
- Decoders with a specification. `scalerqec.decoders` has five: `matching()`, `two_passes()`, `search()`, `bp_osd()` and `union_find()`. Each one is a text with what it promises and the whole program, for example
  `decoder Matching (g : Graph, s : Syndrome, mem : Memory) ⊨ total, explains, lightest`. Lean has proved these promises for every graph and every syndrome, down to the machine code that a small processor in the
  engine executes. `print(decoder.review)` says for each promise whether it is proved for every graph, checked for one graph, checked in every shot, or only assumed. How often a decoder fails is measured, as
  before. [docs/decoders.md](docs/decoders.md)
- `decoder="certified"`: matching at minimum weight in which a proved program checks each answer before it counts. For errors that flip more than two detectors it is an exact search for the most likely errors,
  which needs `pip install "scalerqec[search]"`.
- `scalerqec.decoder_language`: write a decoder as a text with promises, and every function takes it as `decoder=`. With invariants in the text, Lean proves for every graph that its answers explain the syndrome.
  Decoders from outside get a specification that is checked in every shot.
- A decoder that Lean has not checked is refused, as programs, codes and noise models are. `greedy.compile(unproved=True)` is the same decoder for the time while you work on it, and every result says that it is not proved.
  The decoders of the package and the example in [docs/decoders.md](docs/decoders.md) have a record, so they need no Lean.
- `decoders.union_find()` promises `corrects T | 2·weight(T) < g.distance`: it is right for every set of edges that weighs less than half of the distance. Lean has proved this for every matching graph with at
  most two detectors for an edge and weights below 2^31, about the machine code that runs. Every decoder can promise `corrects T | …`, and `corrects(t)` is short for `corrects T | |T| ≤ t`. If there is no
  proof, all such sets are tried when the decoder is made for a circuit, up to 50,000 of them, and a promise that is broken is refused with the errors that break it. `scalerqec.corrects.distance` is the
  weight of the lightest set of edges that flips an observable and no detector.
- `decoding.EachObservable`: every observable is decoded by itself, with the checks that are near it. This is for circuits with transversal gates, in which many errors flip more than two detectors.
- `scalerqec.windows`: `Windows(width=10, commit=5)` looks at a few rounds at a time, as a real quantum computer has to. `InSteps` takes some detectors first and then others, such as the Z checks and then the X checks.
- `BpOsd(osd=...)`: the searches of publications and of the package ldpc, `"osd_0"`, `"osd_e"` and `"osd_cs"`. With `osd=None` belief propagation works alone.
- `decoders.with_heralds(decoder)`: a decoder from a text uses the reports of a shot, such as those of erasures.
- `scalerqec lean`: shows which proofs can be checked on this computer, and `scalerqec lean --build decoders` compiles the library for them.
- `decoder="correlated_by_basis"`: matching in two passes, with errors split into parts of one basis. On the same shots of 90 circuits it fails clearly less often than `"correlated"` in 66 of them, by up to 56 %.
  `"correlated"` keeps its meaning and its numbers. If it decodes single errors wrongly that the new one corrects, a warning says how many. [Which decoder](docs/automatic.md#which-decoder)
- `scalerqec.language.clifford`: circuits of Stim with names for results and with decisions, as text and as a tree. LogicalQ is translated to it. `scalerqec.dynamic` takes its text or its tree, for `logical_error_rate` and `diagnose`.
- A detector with the tag `herald`, such as `DETECTOR[herald] rec[-1]` behind a `HERALDED_ERASE`, only reports an error. `postselect="detectors"` does not count it, nor does `more_than` without a tag, and the answer says
  how many such detectors there are. `postselect="herald"` discards the shots with a report. If a noise model adds such detectors, the numbers in `postselect` are still those of the circuit without noise.

### Changed

- `codes.bicycle_code` also reads polynomials as `bicycle` of `scalerqec.logicalq` does: `"x³ + x·y"` is the same as `"x^3 + xy"`.
- The pages of `diagnose`, `compare`, `sweep` and `threshold` show the answer and the pictures first, with a quarter of the text. Every explanation is behind a question mark, and all
  other numbers are in the part "Details" at the end. The files keep their format.
- A shot for which a decoder has no answer counts as wrong in every method, and the result says how many there were. `sweep` and `threshold` say it for every point, `compare` for every design.
  If `threshold` finds none, its result has the points that were measured in the search.
- The rates that the noise models write into a circuit are the doubles next to the exact numbers. `SI1000NoiseModel(0.003)` writes `DEPOLARIZE1(0.0003)`; before, it was 0.00030000000000000003.
- `SD6NoiseModel`, `SI1000NoiseModel`, `SIDNoiseModel`, `EM3NoiseModel`, `NoiseModel` and `CustomNoiseModel` are short names for written models now. `.written` shows the text. They put the same noise at the same places as before. If all rates follow from p, the first five have a proved specification. If p is not in its range, results say `SPECIFICATION NOT PROVED` after the name of the model.

### Repaired

- The pictures of `diagnose` call a qubit "X check" or "Z check" by what it measures. Before, it was the order of the two qubits in its gates, which says nothing for CZ gates: there, all checks of a surface code were X checks.
  And a data qubit whose errors are reported (`HERALDED_ERASE`) was shown as a check, and this noise as a readout. It is called "erasure" now.
- On Python 3.10, `scalerqec serve` and `%ask` say that they need Python 3.11 or newer. They advised to install the package `mcp`, which pip leaves out there.
- The diagnosis of a program with decisions says "a loop has given up" only of loops, and no longer of `c.fail()`.
- Pictures of codes whose qubits have no coordinates: no qubit hides another one any more, such as the two checks of a face of a color code.
- An error with probability 0 in the error model no longer stops the correlated decoders.
- The table of published results was wrong about arXiv:2208.05601. It said that 11 pseudothresholds are reproduced. But the errors in this paper are no 95 % intervals: they are bounds for a Bayes
  factor of 1000, which are about twice as wide (3.7 standard errors). Read in this way, our pseudothresholds for d = 3 were too low, by 10 to 19 %. The paper does not say which checks are measured
  first, and we had the other order. Now 11 of the 12 pseudothresholds agree, and the one for d = 9 with the rule of Shor is 5 % higher than the published one. We do not know why.
  The page of this paper also has the 12 curves of its figure 3: those for d = 3 agree, and those for d = 5, 7 and 9 differ by 4 to 17 %.
- The table of published results was wrong about arXiv:2308.08648, too. Our decoder did not know the data errors before each window of three cycles. All 8 rows are counted again with the repaired decoder. The
  paper is "not reproduced" now, and before it was "within 25 %": one row, [[625,25,6]] at p = 0.004, has 1.6 times the published rate, and it had 1.5 times before. The mean of the 8 ratios is 0.97 (0.90 to 1.04).
- arXiv:2403.18901 and arXiv:2406.18655: the circuits have the noise of the articles in every round now. 65 rows are counted again, and both papers are reproduced as before.
- Pages with plots: an axis with a few whole numbers, such as distances 3, 5, 7 and 9, is labelled with these numbers, and no longer with 4, 6 and 8.
- Pages with plots: neighbours on an axis no longer have the same label if it covers only a small range, such as 1, 1, 1.001, 1.001 between 1 and 1.001.
- Texts with `IF` and `WHILE`: `CX 1 a` has no meaning, because it would change the bit `a`. After a decision it was accepted since 1.4.0, and ran as `CX a 1`. The same was so for `CY`, and for `XCZ` and `YCZ` with the
  bit in the first place. Such a line is refused now. Programs that have a meaning always had the right results.

## 1.4.2

### Repaired

- What-ifs stated an error that was too small for the new logical error rate. `report.what_if(...)` finds a factor, and multiplies the rate of now by it. Only the error of the factor was given: on the
  command line, in the answers for AI agents and in the tables of the pages it stood beside the new rate, as `rel_err` or "±", though the rate of now has an error, too. With the usual 3 % for it, and a factor
  known to 0.5 to 1 %, the error of the new rate is 3 to 6 times as large as it was printed. The rates and the factors themselves were right. Now the new rate has a 95 % interval with both errors in it, `change.low`
  to `change.high`, and `change.rel_err`. The factor keeps its own error: `change.error`, and `factor_rel_err` in the answers of `scalerqec report --what-if`. Tests count over many runs how often the
  interval contains the exact rate, for circuits, with post-selection, and for programs with decisions. This was wrong since 1.2.0, for programs since 1.4.0. Programs that read `rel_err` from these
  answers now get the error of the rate, as its place beside `ler` says.
- For rare failures, the shots of a diagnosis no longer follow the same random numbers as those of the answer with the same seed. Their errors were correlated (0.4 in our test).
- `diagnose` stopped with "the faults of the circuit do not add up to the fault table" for some channels: `PAULI_CHANNEL_1` with a probability 0, chains of `ELSE_CORRELATED_ERROR`, and noise with a total
  probability above 1/2, if some of their outcomes do the same, or together are independent errors. They share the rate of their column now.
- A comparison from a file could say "0.34 times as much noise" where the first one said "0.33 times": the file has four digits, and the first one had more. Both have four now.

## 1.4.1

### Repaired

- Notebook agent on macOS and Linux: if you stopped it in the moment in which a short wait ran out, the cell could stay busy until the kernel was started again. `queue.SimpleQueue` of Python waits for ever
  then, and is not used here any more.
- `pip install "scalerqec[ldpc]"` takes version 2 of the package ldpc. Version 3 came out on 2026-12-27, and stimbposd cannot be imported with it: `decoding.bposd`, which is only there for comparisons,
  then said that stimbposd is not installed. The BP+OSD of ScaLERQEC itself never needed these packages.
- The line about an agent at work is there at once, also for agents other than Claude and Codex.

## 1.4.0

Circuits decide with `if` and `while` on their own measurement results.

### New

- A function with `@dynamic` runs pieces of a circuit and uses their results in Python's own `if` and `while`: to repeat a preparation until a check passes, to measure more after a flag, or to
  apply a gate that a decoder asks for in the middle of the circuit (`c.decode`). `logical_error_rate` and `diagnose` take it like a circuit: with exact sums for small ones, methods for rare failures, a second method as
  a check, and a page that shows the source, its decisions and the paths of the failures. The same can be written as a text in Stim's language with `IF` and `WHILE`, also for the command line and for AI agents
  (`scalerqec skill dynamic`). [docs/dynamic.md](docs/dynamic.md)
- A decoder for every path: ScaLERQEC finds the detectors of each path itself. `c.syndrome` takes results that are random or repeated, and `c.detector` refuses a sum that is not certain.
- `apply(circuit, waiting=...)` of the noise models: idle noise on the qubits of the other parts, if the circuit is only a part of a larger one.
- Two papers about adaptive error correction are measured again: [2208.05601](https://arxiv.org/abs/2208.05601) and [2305.00784](https://arxiv.org/abs/2305.00784).
- Chapter 15 of the course is about such circuits.

### Not yet

- T gates and leakage in a circuit that decides, and the methods `min_weight` and `sectors` for it.

## 1.3.0

Your own AI agent works in your Jupyter notebook.

### New

- **Ask** in the toolbar of JupyterLab and Notebook 7 opens a bar below the notebook. You type a wish in plain words, and your own Claude Code or Codex writes cells, runs them in your kernel, repairs what is wrong, and answers
  in a few sentences. In every other notebook `%load_ext scalerqec` and `%%ask` do the same inside a cell. You need `pip install "scalerqec[notebook]"` and one of these agents; it uses your own login, and ScaLERQEC sends nothing
  anywhere. The agent has the rights of your kernel: it asks before a cell that uses the network, starts programs or changes files, and with "ask before each cell" before all of them.
  Tested with Claude Code; Codex follows its documentation and is not tested yet. [docs/notebook_agent.md](docs/notebook_agent.md)
- A guide for agents that program in Python: `scalerqec skill notebook`.
- Chapter 14 of the course is a conversation with an agent.

- A comparison says so if ScaLERQEC chose another decoder for one of the designs, because then a part of the difference may come from the decoders.

### Changed

- The results of `sweep`, `threshold` and `what_if` print as their text also where a notebook shows no pages.

### Fixed

- The page of a comparison names a best design only if the difference is more than chance. Before, it printed one in large letters
  even where its first sentence said that the designs cannot be told apart.
- A circuit or an error model that ends within a tag, such as `H[a`, is refused at once by every function. Stim never returned
  from such a text and took all the memory.

## 1.2.0

ScaLER now chooses its method by itself, on a new sampling engine, for any noise that Stim can express. An audit of 1.1.0
found 158 bugs, many of which changed numbers; [the list](devlog/2026-12-23_audit.md) says what became of each.

**Please revalidate** results of 1.1.0 and earlier that used `SurfaceCode`, `SD6NoiseModel` or `SI1000NoiseModel`, and logical
error rates below about 1e-6 from `Scaler`. "Changed results" below says why.

### New

- `logical_error_rate(source, p=None, noise=None, ...)`: one call for every input. It tries plain Monte Carlo first, uses a method
  for rare events where that needs too many shots, and checks the result with a second method. The answer has a 95 % interval, the
  reason for the choice, and the checks. It keeps its time limit, also with a slow decoder of your own, says when its precision holds
  only under a condition, and refuses inputs that cannot work with one sentence. [docs/automatic.md](docs/automatic.md)
- A comparison with Stim and sinter on the same circuits, with the same decoder and the same cores: counting failures is 1.9 to 3.1 times faster on one core, and both find the same rates.
  [docs/speed.md](docs/speed.md#against-stim-and-sinter-together)
- `scalerqec.rare`: independent methods for logical error rates that are too small for simulation: stratified sampling, an unbiased
  ladder that deletes faults one by one, splitting, importance sampling, and shots built around the smallest failing sets of
  faults. `cross_check` runs several of them and compares. Their intervals were calibrated against exact values.
  [docs/rare_events.md](docs/rare_events.md)
- Large codes. A surface code of distance 17 takes up to a minute on one thread under uniform noise, SD6 and SI1000. With four
  processes distance 25 takes one to four minutes, distance 31 two, and the bicycle code [[144,12,12]] three to four. [docs/scale.md](docs/scale.md) says what works at which size.
- qLDPC codes: a BP+OSD decoder in the C++ engine, 16 shots at a time, which is the default where matching cannot work;
  `bicycle_code`, `hypergraph_product`, and `css_memory` for the check matrices of any CSS code. `BpOsd(..., schedule="parallel")` repeats
  numbers that were published for the parallel schedule.
- `Scaler` measures the strata below the "sweet spot" instead of extrapolating them. The S-curve that it draws begins where failures
  begin, its shape was learned from 61 circuits, and it has an interval. [docs/scurve.md](docs/scurve.md) says how far to trust it.
- `scalerqec.codes`: families of codes in one line each, with circuits: surface, planar, toric and color codes, bicycle codes, lifted products
  over any finite group (quasi-cyclic and mitten codes among them), hypergraph products, stability experiments, Floquet and
  subsystem codes from their layers of measurements. `memory(rounds, "XZ")` counts the X and Z failures of all logical qubits in one shot,
  and `decoding.SeparateXZ` decodes the two kinds of checks apart, as many papers do. [docs/codes.md](docs/codes.md)
- `scalerqec.schemes`: the checks of every CSS code can be measured with flags, verified cat states, superdense pairs of ancillas, or whole blocks
  (Steane and Knill error correction): `code.memory(rounds, scheme="flag")`, `code.stability(...)` and `Program(scheme="flag")`. A gadget of your own is a function that writes its
  circuit. The package proves with stabilizer flows that it measures the check and does nothing else, and finds all detectors. [docs/schemes.md](docs/schemes.md)
- Post-selection on more than numbers of detectors: on tags (`postselect="flag"`, and `"detectors"` for all of them), on functions of the detection events, and on the confidence of the decoder (`gap_below(10)`, the
  complementary gap, with matching and with BP+OSD). `answer.kept` is the share of the kept shots with a 95 % interval, at every noise scale.
- `Program`: logical operations on blocks of any CSS code, as a sequence of short commands: transversal gates, lattice surgery, measurements of logical products, injection, growth. Detectors and observables are
  found, and the finished circuit is checked: it must have the same stabilizer flows (up to signs, that is, up to Pauli operators) as the same program on perfect logical qubits. `distill` adds a factory (15-to-1, 20-to-4, or your own protocol, also in several levels: `distill` works inside `distill`),
  and `Program.cost` counts qubits and time steps. [docs/logical.md](docs/logical.md)
- `Program.surgery(..., region=code)` takes a joined code of your own, and refuses it unless it measures the product and nothing else.
- LogicQ runs: `LogicalParser().parse(text).program()` turns a text with logical gates on named blocks into such a program.
- `diagnose` says why a circuit fails: the share of every kind of noise, place and time step, the patterns of faults behind the failures, the smallest logical error, and what better hardware would give. `compare` tests two designs against each other. Both write
  interactive pages, which also work on a phone and with the keyboard; their map shows single qubits and pairs. A qubit, pair, round or step is named only if it clearly
  matters more than others like it. [docs/diagnosis.md](docs/diagnosis.md)
- Magic state cultivation: `cultivate(program, (3, 5))`, or your own protocol from `Program.check` (measures the logical operator of a T state), `Program.grow` (goes on with a larger code) and
  `Program.postselect`. The error rate is that of the circuit with its true T gates, not with S gates in their place. [docs/cultivation.md](docs/cultivation.md)
- `rare.exact` adds up all faults of a circuit in which detectors discard shots, and `rare.sectors` does it for circuits with T gates. Both are chosen by themselves. `S[T]` and `S_DAG[T]` in a Stim circuit are
  T gates, so noise models and Stim's diagrams work for circuits with T gates. What can only treat Clifford circuits refuses them.
- **A command line.** `scalerqec ler`, `diagnose`, `report`, `compare`, `sweep`, `threshold`, `check`, `circuit` and `codes`, also as `python -m scalerqec`. A source is a `.stim` or `.dem` file, or a code or
  a logical program as a short text such as `"surface_code(5)"`. `--json` prints objects with fixed fields, `--html` writes the interactive pages, and the exit codes are made for pipelines:
  `scalerqec ler my.stim --below 1e-6`. `--common-readout` reads all ancillas of a round at the same time, as SI1000 noise needs it.
- **For AI agents**: an MCP server (`scalerqec serve`, extra `mcp`) with the same functions as tools, and a skill (`scalerqec skill --install DIR`) that teaches the workflow, how to read the answers, and which
  mistakes to avoid. [docs/agents.md](docs/agents.md)
- `scalerqec check` finds common mistakes in a circuit: random detectors, missing noise, an unsuitable decoder, a smaller distance than that of the code. It names the faults of the smallest logical error,
  prints the `DETECTOR` lines that are missing, and names the ancillas whose gates have a bad order.
- `scalerqec compare` tests any number of designs, allows for their number in the test, and says so if nothing is proved.
- `scalerqec.expressions` reads codes, logical programs and noise models from texts, without ever running them as Python. `scalerqec.tasks` has all functions of the command line for Python programs: plain
  values in, dictionaries out.
- `tutorials/`: thirteen chapters with pictures that cover the package, and notebooks that reproduce published results. They open in Colab, and have
  exercises with answers. `python tutorials/store.py` runs them all. The old `Tutorial.ipynb` is the first chapter. [tutorials/README.md](tutorials/README.md)
- A documentation site with a guide, the tutorials, the reproductions and the reference of the interface. Every change is checked against it:
  a broken link or example fails the build.
- For contributors: [CONTRIBUTING.md](CONTRIBUTING.md) with the way from a clone to a pull request, a code of conduct, forms for
  issues, and `pre-commit` hooks. Format, lint rules and tests are the same on your computer and in the continuous integration.
- `reproductions/`: one script for each of 48 papers, which measures their published logical error rates again with the public interface, and a rule that decides
  whether the numbers agree. [docs/reproductions.md](docs/reproductions.md) has the table, and says how many other curves do not agree so far.
- `CustomNoiseModel`: any channel of Stim for each kind of operation. `apply(circuit, idle_qubits=...)` of every noise model limits the idle
  noise to some qubits. `threshold` finds, measures and fits a threshold, and says so if there is none. `same_experiment`
  decides whether two noisy circuits are the same for a decoder, whatever the numbers of the detectors and the choice of the logical
  operators, and `protects` whether a circuit of yours protects the code that it is
  meant for.
- `sweep` measures circuits, codes or logical programs over sizes and strengths of noise, and `sweep(target=1e-12)` names the size that reaches
  a rate. Points can be kept in a `file=`, which refuses those of another circuit, noise or decoder.
- Answers, diagnoses, comparisons, curves and thresholds have `save` and `load`, and can be compared with `==`. `scalerqec.__version__` exists.
- Packages for Linux (x86-64 and ARM), macOS (Apple silicon and Intel) and Windows, for Python 3.10 to 3.14. They are installed and tested on
  each of these systems before a release.
- `Scaler` takes the same inputs, noise models and decoders as `logical_error_rate`, and `workers`. `scaler.estimate` has the interval,
  the method and the checks. `calculate_LER_from_StabCode(code, noise_model)` takes a code.
- `LERProfile` has 95 % intervals (`curve(p).low` and `.high`) and works for any noise: `scale=` multiplies all its rates.
- `scalerqec.sampling`: `FaultModel` and `CompiledDetectorSampler` sample every noisy Clifford circuit that Stim accepts. A seed
  gives the same shots with any number of threads. On one core it draws shots 5 to 43 times faster than Stim built with AVX2 (median 16, 35 circuits), and with eight threads 8 to 43 times faster than eight such Stim processes. [Measurements](docs/speed.md)
- `scalerqec.leakage`: circuits with leakage and Clifford + T gates in the dialect of Clifft, for plain sampling and for the
  methods for rare events. [docs/leakage.md](docs/leakage.md)
- Noise models: `SD6NoiseModel`, `SI1000NoiseModel` and the new `EM3NoiseModel` follow the tables of arXiv:2108.10457 and work on
  every Stim circuit. `NoiseModel` has two more rates, `p_resonator_idle` and `p_after_meas`.
- Codes: `basis="X"` protects logical X, `separate_reset` gives resets a time step of their own, `add_stab(..., order=...)` sets the
  order of the gates, `to_qiskit()` exports the circuit. `circuit_distance` and `distance_bounds` measure how many faults a noisy
  circuit survives, also if matching cannot decode it.
- `LinearNoiseModel.sample_until_accuracy` gives a logical error rate, or a polynomial, with a certified error for any noise that
  is linear in p. Histories with few faults are judged one by one, so they cost no statistical error. A model accepts a
  `stim.Circuit`, its text or a path. Estimates have the new fields `unseen_failure_bound` and `reliable`.
- Post-selection, any number of observables, and any decoder (PyMatching, also with correlations, BP+OSD, those of
  sinter, your own) in all methods. A shot fails if one of its observables is predicted wrongly. Heralded erasures are decoded with
  the matching that uses the heralds. A decoder that does not always give the same answer for the same detectors is noticed, and then
  used with plain Monte Carlo only.
- `seed` in every sampling function of the package.
- `verified/`: Lean proofs of the inner loops of the sampler, of the law of its shots, and of a checker for compiled circuits. CI
  checks them. `verified/tools/certify.py` checks a circuit of yours: with the checker, with a second calculation of its fault table,
  and with a comparison of shots, bit for bit, with the functions in the theorems.

### Changed results

- `Scaler` reports the sum over measured strata. In 1.1.0 it filled the strata with few faults from a fitted curve. That gave rates
  that were 3 to 200 times too low at p <= 1e-4 (surface codes of distance 5 and 7), and at large distance they can also be too high.
- The default decoder is PyMatching if it suits the circuit, otherwise BP+OSD; 1.1.0 always took PyMatching. It cannot use all
  errors of color codes and of codes with flag qubits, and fails up to 30 times as often there: 0.065 instead of 0.0022 for the
  color code of distance 5 at p = 0.001. `decoder="pymatching"` still selects it, with a warning that says what it misses.
- `SurfaceCode(d)` has circuit distance d. In 1.1.0 the order of its gates reduced it to d/2, rounded up. `ShorCode` with the
  scheme "Standard" has distance 3 instead of 1. The scheme "Knill" has the distance of "Standard" for every code; it was 1, because
  nothing checked its encoded Bell pairs, and larger codes failed more often.
- `SD6NoiseModel` has idle noise. `SI1000NoiseModel` resets with 2p instead of p, and has idle and resonator noise. On the same
  circuit, logical error rates were 1.7 to 8 times too low. With `SurfaceCode(d)` the two errors partly cancelled: SI1000 at
  p = 0.001 went from 6.9e-3 to 2.5e-3 for d = 3, and from 1.3e-3 to 5.2e-4 for d = 5.
- `SIDNoiseModel` puts no error in front of a reset. No logical error rate changes, but the number N of fault
  places does, and with it the failure rate for a given number of faults.
- The noise model given to `calculate_LER_from_StabCode` is the one that is simulated, once, in every class.
- Memory experiments of `StabCode` have detectors in the first round and from the final data measurement.
- Monte Carlo runs that stop at logical error K, in shot N, give (K - 1) / (N - 1) instead of K / N, which is too large on average.
  `MIN_NUM_LE_EVENT` must be at least 3. `time_budget` and `samplebudget` are honoured by every method; the default is no time limit.
- f(n), the S-curve of `Scaler`, belongs to n fault events that the decoder or an observable can notice, not to w faulty places. A surface
  code notices about half of its faults, so n = 10 is about w = 20 of version 1.1.0. `Scaler` always returns a logical error rate. In 1.1.0
  it returned None if it had not found enough failures in time.
- `SymbolicLERcalc` is exact for every noise model; numbers for `NoiseModel`, SD6, SI1000, `REPEAT` and more than 32 faults were
  wrong. Its limit is now 22 observables plus detectors in use, not a number of faults.
- `HotspotAnalyzer` samples without bias, and a measurement error in an early round is no longer called a hook error.

### Compatibility

- The names and call signatures in the README of 1.1.0 work as before, with the exceptions under "Removed". Give the arguments of `Scaler` after
  `time_budget` by name: `model_type`, which stood in between, is gone.
- NumPy 2 and PyMatching 2.3 or newer are required. `tqdm` and OpenMP are not used any more, and Qiskit is optional
  (`pip install "scalerqec[qiskit]"`). BP+OSD needs no extra package now; `scalerqec[ldpc]` installs others to compare with.
- The first C++ core, `scalerqec.qepg`, is still there as a second implementation that the tests compare with the new engine. It
  runs in one thread. A gate has one fault site per qubit as it is written: `CZ`, `SWAP` and `S_DAG` are not split into other gates.
- Noise policy in all classes: the noise in a circuit is simulated as it is written; `pvalue` replaces it, and the output says so.
- What used to be ignored in silence is now an error that names the line or the reason: unknown instructions, noise that a method
  cannot treat, several observables where one is assumed, detectors that are random without noise, codes whose memory experiment is
  not protected, probabilities outside [0, 1], and errors that PyMatching would ignore because they flip more than two detectors.
- `StabCode` raises `ValueError` where it had assertions. `stabilizers` is a tuple, and the parity check matrix is [X|Z].
- Profiles of general noise store counts per class of histories: `GeneralNoiseProfile(keys, shots, failures)`. Files written by
  1.1.0 can still be read, pickled objects cannot.
- A polynomial of general noise knows for which p its data determine it (`covered`) and raises a `ValueError` elsewhere, unless you say
  `extrapolate=True`. The standard error of a certified estimate is nan if failures that were not seen could add more than a tenth.
  Without `max_weight`, weights above 100 are included when they are probable.
- `Scaler(error_rate=0)`, the default, now means the noise in the circuit. With `repeat=5`, the interval is that of the mean.
- `num_subspace`, `k_range` and `beta` have no effect any more, and say so with a `DeprecationWarning`. `profile_from_file`
  raises a `ValueError` with the reason if the time is too short.
- `ScalerLDPC` decodes with the BP+OSD of the package. With `max_bp_iters`, `bp_method`, `osd_method` or `osd_order` it takes stimbposd,
  as in 1.1.0. `from scalerqec.Stratified import ScalerLDPC` gives the class, and no longer the module.
- Circuit files may be UTF-8 or UTF-16.

### Removed

- `UniformizedSampler` and the modules `adaptive` and `uniformized`: `LinearNoiseModel.sample_until_accuracy` does their work with
  fewer shots. `sample_bernstein_profile`, `AccuracyControlledProfile` and `BernsteinProfile` are other names for it and its result.
- `scalerqec.QEC`: `ErrorType`, `IRType`, the unused instructions `IF_THEN`, `WHILE`, `REPEAT` and `REPEAT_UNTIL`, the module
  `magicQcompiler`, and in `magic` the classes for factories and the Qiskit simulation. `MGDDistillation.output(p)` computes 15-to-1
  distillation exactly instead.
- `DistanceAnalyzer` with `method="smt"`, which returned the declared distance.
- `CliffordCircuit.save_circuit_to_file`, `get_measIdx_to_parityIdx`, `set_noise_type`, `reset_noise_type`, `show_all_noise` and
  `get_noise_context`, and the examples in that class, `QEPGpython.sample_nonuniform_batch`, and the steps of
  `SymbolicLERcalc` as separate methods.
- `qepg`: `DynamicBitset`, `Sampler`, and the C++ classes behind `HotspotAnalyzer`.
- The choice between several S-curves: the package `Stratified/models` with `ModelType`, `ModelFactory` and `ScurveModelBase`, and in
  `Scaler` the argument `model_type` and the methods `set_model_type`, `compare_models` and `select_best_model`. There is one curve now,
  `scalerqec.Stratified.ScurveModel`, and no logical error rate depends on it. `Scaler.get_model()` still returns it.
- `Stratified/OptimalSampling.py`, which nothing used any more. The single steps of `Scaler` and its relatives, such as `fit_log_S_model` and `subspace_sampling`.
- The functions of the module `Stratified.ScurveModel` (the name is now the class of the curve) and `Stratified.fitting.r_squared`;
  `construct_stabilizers` of the small codes, which their constructors do; `test_commute`; the argument `binary_search_shots` of `ScalerLDPC`. The
  constructors of the instructions of the intermediate representation have changed, for example `ParityInstruction(dest, args)`.
  `qiskitIRCompiler.compile_IR_to_qiskit` takes the code instead of its text; `code.to_qiskit()` is shorter.
- Files that only served single studies: `benchmarksuits/`, `experiment_results/`, `example_results/`, old scripts in `benchmark/` and
  their reports in `docs/`, and the circuits of large distance in `stimprograms/`, which `scalerqec.codes` and Stim make in a moment.
  They are in the history of the repository.

## 1.1.0

- Profile a circuit and fixed decoder once, then evaluate or plot LER over an
  arbitrary p grid without resampling. Save and reload versioned JSON profiles
  with raw counts, provenance, and model-contribution diagnostics.
- Integrate the full binomial support in bounded memory; remove the primary
  Scaler's integer-rounded five-sigma truncation.
- Normalize Stim repeats and grouped operations in Scaler. Reject unsupported
  noise and observable configurations instead of silently changing their meaning.
- Make plots optional, clear state between runs, retain the selected fitted
  model, and reject absent fits instead of exporting default parameters.
- Correct SID injection for coalesced operations and use a decomposed detector
  error model for the default PyMatching decoder.
- Correct repeated-measurement parity propagation, Y-axis decompositions,
  measurement poststates, and composition of mixed Pauli channels.
- Replace Poisson approximations in native Monte Carlo with exact binomial
  sampling and geometric thinning. Correct probability-one behavior and validate
  native batch sizes, probabilities, strided arrays, and record references.
- Write multi-weight samples directly into NumPy buffers. Use portable SIMD
  defaults, with optional local AVX2 via SCALERQEC_NATIVE=1.
- Bundle required C++ and OpenMP runtime libraries in Windows release wheels.
- Add exact small-circuit, sampler, serialization, and native regression tests;
  enforce cross-platform tests and focused profile coverage in release CI.

### Compatibility and interpretation

The single-p API remains available and accepts omitted plot names. Scaler now
requires noiseless SID input and exactly one observable. It does not reuse a
profile for a decoder retuned at each p, and its extrapolation uncertainty is
not a statistical confidence interval. Correctness fixes can change numerical
results compared with 1.0.0. Historical estimates should be revalidated.
