# What is proved about the sampling engine

A logical error rate of 1e-12 cannot be checked by looking at it. So the parts of `scalerqec._engine` that draw random faults and
turn them into shots, where a small mistake would bias every result, are proved in [Lean 4](https://lean-lang.org), a program that
accepts a proof only if every step follows from the axioms of mathematics. This page says what the theorems state, what they
assume, and what is only tested. It is written for readers who know quantum error correction, but not Lean.

The theorems cover every shot of `Sampler`, which plain Monte Carlo uses, and the two functions of `EventSampler` from which the
methods for rare events (`scalerqec.rare`) get their faults and their shots. Two exceptions draw faults in their own way, which is
only tested: `sectors`, the method for T gates with post-selection, and the chains of faults of `min_weight`. Of all these methods,
the formulas are proved. The programs around them are tested.

## The main theorem

Take a noisy Clifford circuit. Quantum mechanics (state vectors, projective measurements, Born's rule), averaged over the random
faults, predicts how likely every combination of detector and observable values is. The engine returns many shots. Then for
*every* statement about all of these shots together, for example "the decoder fails in more than 17 of them", the probability that
it holds for the engine differs from the probability that it holds for as many independent runs of the noisy circuit by at most

    (error of the engine's tables) + (what this statement can notice of the random number generator).

The first term is known. For the rotated surface code with distance 5, 5 rounds and p = 0.001 it is 1.2e-10 for 1024 shots, and
below 1 % for a whole run of 3.8e13 shots. Next to the statistical error of such a run it does not matter.

These are the theorems `Sampler.quantum_to_code` and, for long shots, `LongSampler.quantum_to_code` in
[Engine.lean](prob/ScalerProb/Engine.lean). (As in Stim, the engine returns flips relative to a noiseless reference sample. The
theorems are about these flips XOR the reference sample.) They are about the C code that is compiled into the package: Lean prints
it into `QEPG/engine/scaler_kernel.h`. They hold under conditions, and not every condition is proved:

| Condition | Why it holds |
|---|---|
| The compiler (`compile.cpp`) knows what an X and a Z error flip at every noise location, and what every wrong result flips. | Proved for each circuit for which you run [the checker](#check-your-own-circuit). |
| It makes the right columns of these sets (XORs for Y errors, for the outcomes of channels and for `E`; equal columns merged; exclusive groups), with the right rates. | The formulas are proved. That `compile.cpp` evaluates them correctly, in double precision, is tested, and the same script calculates the table of your circuit a second time, without it. |
| `sampler.cpp` builds the tables and calls the C functions as the Lean files describe. | Tested: shots are compared bit for bit with the functions in the theorems, also for your circuit. |
| The C compiler translates the printed functions correctly. | Tested with the results that Lean calculates. |
| The random numbers are good. | Experience with xoshiro256++, and tests. |

## What is proved

The parts follow the way from a circuit to a result: circuit → what faults flip → rates → events → random words → C code → shots →
estimates. The files of the parts 1 and 5, and `Flows`, are in `core/ScalerCore`, which needs nothing but Lean; all others are in
`prob/ScalerProb`, which uses the library Mathlib. "Outputs" are the detectors and the observables.

| Claim | What it says in plain words | Theorem | File |
|---|---|---|---|
| **1. What faults flip** | | | |
| Table of gates | The engine knows each of the 46 gates only by what it does to X and Z errors. These rows, with their signs, are conjugation by the exact unitary matrix of the gate. | `table_unitary`, `table_correct` | `Gates` |
| One walk backwards is enough | For every Pauli error at every place in a circuit, and for every wrong measurement result, the backward pass finds exactly the outputs that flip if the error is moved forward through the circuit. | `flips_error`, `flips_flip` | `FrameBack` |
| Faults add up | Several faults flip the XOR of what each of them flips alone. So do the X and Z parts of an error on several qubits. | `flips_alone`, `flips_product` | `Frame` |
| Moving errors is quantum mechanics | A circuit with faults has the same probabilities as the circuit without them, except that some results are flipped, and the moved errors say which. This holds for every initial state, with measurements in the middle of the circuit, resets and feedback. | `branches_shifted`, `mean_faults` | `FrameQuantum` |
| Randomness without noise | The outputs of a noiseless circuit are uniformly distributed over one possible outcome XOR all combinations of its *gauge sets* (what the stabilizers of a freshly reset or measured qubit flip). With faults, what these flip is added. | `possible_outputs`, `weight_uniform`, `sampler_law` | `FrameSampler` |
| The checker | If the checker accepts the certificate of a circuit, then everything in it is right: what an X and a Z error flip at every noise location, what every wrong result flips, and the gauge sets. (The fault table that `compile.cpp` makes of these sets is not part of the certificate.) | `check_sound` | `Certificate` |
| **2. Noise** | | | |
| Random faults | The outputs of a noisy circuit are the XOR of three independent parts: what the random faults flip, a random subset of the gauge sets, and the noiseless reference sample. | `noisy_law` | `Circuit` |
| Rates of a channel | A noise channel with positive characters χ is the same as independent faults with the rates λ(b) = 2^(−k) Σ ln χ(a) (−1)^(a·b), if these are not negative. No other rates do it. `X_ERROR(p)`, `DEPOLARIZE1(p)` and `DEPOLARIZE2(p)` have the rates −½ ln(1 − 2p), −¼ ln(1 − 4p/3) and −(1/16) ln(1 − 16p/15). | `channel_rates`, `channel_rates_unique`, `flipProb_of_rate`, `depolarize1`, `depolarize2` | `Channel` |
| Other channels | They are the first event of an exclusive group, with the rates −ln q₀/(1 − q₀) · q(s). A set that is flipped with probability ½ whatever else happens is a coin. | `exclusive_channel`, `coin_channel` | `Circuit` |
| Merging | Faults that flip the same outputs can be replaced by one with the sum of their rates. | `noise_merge` | `Channel` |
| The fault table | All channels together: the outputs of the noisy circuit, according to quantum mechanics, have the law that `faults.hpp` gives to its fault table. | `circuit_law` | `Circuit` |
| **3. Events** | | | |
| Parity of a Poisson number | To flip a set with probability p is the same as to flip it N times, with N from a Poisson distribution. This is exact for every p < ½. One stream of events for a whole chunk of shots gives independent shots. | `events_noise`, `events_noise_chunk` | `Shots` |
| Exclusive groups | All groups can share the stream, if only the first event of each group in a shot counts. | `events_table` | `Groups` |
| Rearranging | The samplers sort the columns, distribute them over blocks and windows, and use a basis for the coins. This does not change the law. | `Sampler.noise_eq`, `LongSampler.noise_eq`, `EventSampler.noise_eq` | `Chunk`, `Window`, `Engine` |
| **4. Random words** | | | |
| Alias tables | Of all 2^64 random words, exactly the number that belongs to its integer weight leads to a given column in a given shot. So the shot is uniformly random and independent of the column. | `card_event`, `card_pick` | `Alias` |
| Error of the tables | The shots of a chunk, or of a whole run, differ from independent shots of the noise model by at most ε in total variation. ε is a sum over the tables that `epsilon.py` evaluates. | `chunk_law`, `run_law` | `Chunk` |
| **5. The C code** | | | |
| No undefined behaviour | All six functions in `scaler_kernel.h` come to an end and stay inside their arrays, if their arguments pass a check. | `runs_of_wellFormed` | `Spec` |
| They compute what they should | The result of each function is given by a few lines in `Model.lean`, for example "XOR the column of every event into the row of its shot". | `scatter_correct`, `draw_correct`, `sum_correct`, `dedupe_correct`, `apply_correct`, `weigh_correct` | `Spec` |
| Their arguments are valid | What `alias.hpp` and `sampler.cpp` check and compute before a call implies the conditions of these theorems. | `Table.of_alias_table`, `events_of_sum`, `dedupe_of_draw`, `apply_of_dedupe`, `weigh_toInt` | `RefineCalls` |
| **6. All together** | | | |
| One call of `scaler_scatter` | The C function does nothing undefined, and what it flips in a chunk of shots has the law of independent shots of the noise model, up to the error of its two tables and of the generator. | `scatter_code_law` | `Code` |
| A run of `Sampler` | The same for all calls in all chunks of a run, for whole rows and for the window that moves along long shots. | `run_code_law`, `LongSampler.run_code_law` | `Code`, `Window` |
| Shots with given numbers of events | `EventSampler` returns independent shots, whose events are independent draws from its table. The methods in `scalerqec.rare` draw their events with `sample`, and make shots of them with `render`; `sectors` and the chains of `min_weight` do not. | `sample_code`, `law_sample`, `render_code`, `law_render` | `EventSampler` |
| **From quantum mechanics to the C code** | The main theorem above. | `Sampler.quantum_to_code`, `LongSampler.quantum_to_code` | `Engine` |
| **7. Estimates** | | | |
| Strata | The logical error rate is Σ Pois(n; Λ) f(n), with f(n) the probability that a shot with n events fails, for every noise model and every decoder. Strata that are left out are missing by exactly their terms. | `EventSampler.quantum_to_strata`, `failureRate_eq_strata` | `Engine`, `Estimators` |
| Rounding | If every column is drawn with its probability up to a relative error r, then f(n) has at most the relative error (1 + r)^n − 1. | `EventSampler.failAt_table` | `EventSampler` |
| Stratified sampling | The estimator is unbiased, and its variance is Σ w(n)² f(n) (1 − f(n)) / m(n). | `stratified_mean`, `stratified_variance` | `Estimators` |
| Importance sampling | With the weight e^(Λ′ − Λ) ∏ λ/λ′ for every failing shot, the estimate is unbiased, whatever the other rates λ′ > 0 are. So it is if every shot comes from a law Qⱼ of its own, with the weight P(s) / Σ Qⱼ(s). | `importance_mean`, `importance_estimator`, `importance_general`, `importance_mixture`, `importance_laws` | `Estimators` |
| The ladder | Insert or delete random events in failing shots: f(n) a = f(n+1) b, where a and b are the probabilities that the shot still fails. A whole sweep of `rare/ladder.py`, from length top down to 0, gives unbiased estimates of all f(n)/f(top), although its shots depend on each other. | `ladder`, `ladder_weight_mean`, `ladder_weights`, `sweep_pass`, `Fair.mean_ratio`, `Fair.between` | `Estimators`, `Sweep` |
| **8. Codes** | | | |
| Lifted products | The X and Z checks that `codes.lifted_product(a, b)` builds commute, for all matrices a and b over the group algebra of every finite group. | `hx_mul_hz` | `Families` |
| Schedules | If the gates of all checks are mixed in any order, an ancilla measures its own check, times X (or Z) on the ancilla of every check of the other kind that comes first on an odd number of the qubits they share. So the condition that `css_memory` tests for a schedule is necessary and sufficient. | `x_check`, `z_check`, `first_or_first` | `Families` |
| **9. Post-selection and logical programs** | | | |
| Exact elimination | Add the faults one by one to a table over the open detectors, and drop a detector after its last fault. Then each number is exactly the probability that all dropped detectors are right and the open ones have this pattern. | `table_law`, `law_faults` | `Elimination` |
| Error rates after post-selection | Sums over the final table give the share of the shots that are kept, and the logical error rate among them, as quantum mechanics predicts them. This holds for every decoder and for every invertible choice of the rows. | `Plan.postselected`, `quantum_to_postselected` | `Elimination` |
| Flows compose | If A takes the operator P to Q, and B takes Q to R, up to signs that results give, then A followed by B takes P to R, up to all these results. The flows of X and Z give the flow of Y. | `Flow.comp`, `Flow.mul` | `Flows` |
| Flows of single operations | Gates, measurements, resets and feedback have the flows of the stabilizer formalism, with their signs. An operator that flows to results only has their XOR as its value, with probability 1. | `flow_gate1`, `flow_gate2`, `flow_measure`, `flow_result`, `flow_reset`, `flow_feedback`, `flow_elsewhere`, `Flow.probability` | `Flows` |

`prob/ScalerProb/Example.lean` applies the theorems to small examples, among them the main theorem to a qubit with `DEPOLARIZE1(p)`.
So their conditions can be met, and they are not about nothing.

## What is assumed

* **Random numbers.** The theorems compare with 64-bit words that are independent and uniform. No generator with 256 bits of state
  can give more than four such words. So the theorems have a term for what a statement about the shots can notice of the generator
  (`δ`, with the condition `good`). The engine uses xoshiro256++, seeded with SplitMix64. Its authors know of no
  statistical test that it fails. That is experience, not a proof.
* **From Lean to machine code.** The printer (`Print.lean`, about 90 lines) writes what the term says, and the C compiler and the
  processor do what the C standard says. The language of the terms (`MiniC.lean`) has only nine operators on unsigned
  integers, array accesses and counting loops.
* **The C++ code around the C functions** does what the structures in the Lean files describe (`Alias`, `Block`, `Sampler`,
  `EventSampler`, …). Their comments name the classes, members and functions that they stand for.
* **Definitions.** A theorem is worth as much as the definitions that it uses. Those of quantum mechanics are in
  `core/ScalerCore/CircuitQuantum.lean` (`branches`, `mean`), the law of a fault table in `prob/ScalerProb/Groups.lean`
  (`FaultTable.shot`), and the distance of two laws in `prob/ScalerProb/Law.lean` (`tv`). They are short.
* **Lean.** Its kernel, a small program that checks every proof, and its three axioms. No proof is left open (`sorry`) or trusts
  compiled code (`native_decide`): `#audit` lists the axioms of every main theorem, and is an error if there are others.

## What is only tested

| Not proved | Test in `tests/test_engine` |
|---|---|
| What is around the checker: `certify.py` writes the circuit and the claims, `CertificateParse.lean` reads them, and Lean's compiler makes a program of it | `test_certificate.py`: all instructions, compared with Stim and with state vectors; wrong and malformed certificates are refused |
| `compile.cpp` is right for circuits without a certificate | `test_certificate.py` lets the verified checker compare it with Stim and with Lean on random circuits that contain all instructions, `test_compile.py` with an independent program |
| The fault table that `compile.cpp` makes of the certified sets: its columns, rates, exclusive groups and coins (`Compiled` in the theorem `circuit_law`) | `test_compile.py`: the exact law of whole circuits and of single channels. `certify.py` calculates the table of your circuit a second time; `test_fault_table.py` tries it on tables with an error |
| The tables of `sampler.cpp`, its calls and its window | `test_pattern.py`: bit for bit the functions that the theorems are about. For small tables, Lean evaluates these functions itself (`evaluate.py`). For tables of all kinds, and for your circuit, a copy of them in Python does it (`pattern.py`). `test_sampler.py`: the exact law |
| `scalerqec.codes` builds the matrices and tests the schedules of `Families.lean` | `test_pattern.py`: Lean evaluates its own definitions for some codes, among them codes over groups that are not abelian and a wrong schedule. For every circuit, Stim checks that the detectors have certain values. |
| `rare/orders.py` and `rare/elimination.py` build a `Plan` of `Elimination.lean`, and `mixer.cpp` adds the numbers, in double precision | `tests/test_rare/test_elimination.py`: the law of all outcomes for random circuits with exclusive groups and coins, the other exact method, Stim, and published results |
| Logical programs: Stim finds the flows of the finished circuit, and `logical.py` compares them, without their signs, with those of the program on perfect qubits. So the two do the same up to Pauli operators | `tests/test_qec/test_programs.py`: programs against circuits written by hand, and wrong circuits, which must be refused |
| Printer and compilers | `test_kernels.py`: 240 inputs with the results that Lean calculates; the headers are what Lean prints |
| Random streams, threads, bits and bytes | `test_sampler.py`, `QEPG/tests/engine_tests.cpp` |
| The definitions of quantum mechanics | `test_certificate.py`: against a simulation with state vectors |
| Leakage, and circuits with T gates or rotations | `test_leakage.py`, `test_nearclifford.py`. These samplers call the same C functions, but their own rules are not modelled in Lean. |
| The methods for rare events: the Python code that puts events together and weighs shots, fair coins (a function of a random number per shot), f(n) at the top of the ladder, `splitting`, and the chains of faults that `walks.cpp` draws for `min_weight` | `tests/test_rare`, `test_walks.py`; the methods are also compared with exact results, with Monte Carlo and with each other |
| `sectors`, the method for T gates with post-selection: `sectors.cpp` and `rare/sectors.py`, with their own draws | `tests/test_rare/test_sectors.py`: against sums over all faults, direct simulation of the T gates, and published results |
| Decoders, confidence intervals, the choice of strata, and all other Python code | the tests of these modules |

Many of these tests were tried on programs that had been broken on purpose, to see whether they notice it.

Two more limits. The theorems about quantum mechanics exclude `OBSERVABLE_INCLUDE` with Pauli targets, which is not a measurement;
for such observables only the backward pass is proved. And the ladder assumes that every failing list of events still fails
after some insertion; `rare/ladder.py` looks for contradictions to it.

## How large the error is

`python verified/prob/epsilon.py circuit.stim` evaluates the bound for a circuit, with 60 digits:

| Circuit (p = 0.001) | Shots per chunk | ε of a chunk | Shots until 1 % | Error of a column |
|---|---|---|---|---|
| rotated surface code, d = 3, 3 rounds | 1024 | 1.81e-11 | 5.8e14 | 2.1e-12 |
| rotated surface code, d = 5, 5 rounds | 1024 | 1.22e-10 | 3.8e13 | 1.9e-11 |
| rotated surface code, d = 11, 11 rounds | 1024 | 1.85e-9 | 3.2e12 | 1.6e-10 |
| rotated surface code, d = 19, 19 rounds | 4096 | 3.41e-8 | 1.3e12 | 1.6e-8 |
| rotated surface code, d = 5, 1000 rounds | 1024 | 2.88e-8 | 1.5e11 | 5.0e-8 |

ε is the total variation distance: no statement about the shots of a chunk has a probability that differs by more than this from the
one for the noise model, if the random words are truly random. Under the same condition no test of a run with fewer shots than the
next number says, whatever it computes, could tell the engine from the noise model with an advantage of 1 %. The last number is the
largest relative error of the probability of a column in the table of `EventSampler`, from which the methods for rare events draw.
So a small f(n) is as exact as a large one: its relative error is at most about n times this number.

The bound does not contain two roundings. The rates are numbers in double precision, like the probabilities in your circuit. And the
weight of a shot in importance sampling has a relative error of at most 1.2e-10 per event, because the logarithms of its factors
are stored as multiples of 2^−32.

## Check your own circuit

    python verified/tools/certify.py circuit.stim

This checks the way from your circuit to the shots, in three steps:

1. *What faults flip.* The script writes a certificate: the circuit, as Stim's parser reads it, and all sets of outputs that
   `compile.cpp` has found for X errors, Z errors and wrong results. The verified checker accepts it only if every set is right.
2. *The fault table*, from which the samplers draw. The script calculates it a second time, from these sets and from the
   probabilities in the circuit, and compares every rate to 11 digits or more. This is not proved. But the second calculation shares
   no code with `compile.cpp` and goes another way, so both would have to make the same mistake.
3. *The samplers.* The script calculates two chunks of shots with `pattern.py`, a copy in Python of the functions that the theorems
   are about, and compares them bit for bit with those of `Sampler` and `EventSampler`.

For the rotated surface code with distance 11 and 11 rounds it prints after about 3 seconds:

    what faults flip: ok: 27257 lines (15333 noise locations, 1441 measurement results, 0 gauge sets)
    fault table: ok: 24483 columns with the rates of the noise
    samplers: ok: two chunks of 1024 shots are, bit for bit, those that the theorems are about

The circuit needs its noise: without noise there is nothing to check but the wrong results. Most circuits in `stimprograms` have
none, and pass if SI1000 noise is added to them (`scalerqec.SI1000NoiseModel(0.001).apply(circuit)`). Those of cultivation bring
their own noise, and pass with it. A circuit with T gates is refused, because the theorems do not cover it. The largest circuit that was
checked, with 2.7 million noise locations, took 3 minutes and 5 GB of memory. The third step, which is written in plain Python, is left
out for circuits of this size. The script needs Lean (see below), and builds the checker the first time. It cannot judge exclusive errors that are as
likely as those of `DEPOLARIZE1(0.9)`, and says so.

## Programs with their own proofs

[LogicalQ](../docs/language.md) is a language in which every program, every code and every [noise model](../docs/noise.md) has a specification, and ScaLERQEC writes a proof for each of them. The theorems behind these
proofs are in [`prob/LogicalQ`](prob/LogicalQ), and [LogicalQ.lean](prob/LogicalQ.lean) says which files people have to read. `python verified/prob/records.py` asks Lean about the programs of the documentation, and keeps its answers for people who
do not have Lean.

[Decoders](../docs/decoders.md) have a specification, too. Their library, `DecoderProof`, comes with the Python package, in
[`src/scalerqec/written/lean`](../src/scalerqec/written/lean). It needs nothing but Lean. `python verified/decoders/records.py` asks Lean about our decoders and keeps
its answers, in the same way.

[Logical error rates](../docs/certify.md) have proved lower and upper ends. Each is the last line of a derivation in one logic, whose rules are in `LerProof/Derives.lean`: from the noise of the circuit, and for an
upper end also from the triple about the program of the decoder. The last rule is Born's rule for the results of the circuit, in `LerProof/DerivesQuantum.lean`. The library is in [`src/scalerqec/certify/lean`](../src/scalerqec/certify/lean) and needs nothing but Lean, too.
`python verified/rates/records.py` asks Lean about the circuits in the guide. The [reference](../docs/certify_reference.md#the-theorems) says which definitions people have to read.

## Check the proofs

Install [Lean](https://lean-lang.org/install); it fetches the right version by itself.

    cd verified/core
    lake build                      # circuits and C code: a few minutes
    lake exe emit ../../QEPG/engine/scaler_kernel.h
    lake exe emit --gates ../../QEPG/engine/scaler_gates.h
    git diff --exit-code ../../QEPG/engine     # the headers are what Lean prints

    cd ../prob
    lake exe cache get              # Mathlib, compiled: 7 GB on the disk
    lake build                      # probabilities: some minutes, 3 GB of memory

    cd ../../src/scalerqec/written/lean
    lake build                      # decoders: about eight minutes

    cd ../../../..
    python -m pytest tests/test_engine tests/test_decoders     # with the package installed

`lake build` prints the axioms of all main theorems, and ends with an error if one proof is wrong. With Lean and the built projects,
the tests also run the checker, and let Lean evaluate the functions in the theorems. The job "Lean proofs" in
`.github/workflows/pr-validation.yml` does all of this for every pull request.

## Change a C function

Never edit `scaler_kernel.h`. Change the term in `core/ScalerCore/Kernel.lean`, repair the proofs in `Refine*.lean`, and print the
header as above. Then renew the test vectors:

    lake exe emit --vectors 40 | gzip -9 > ../../tests/test_engine/data/kernel_vectors.jsonl.gz

## How to read a theorem

    /-- **T3 for output bits.** XOR the columns of a Poisson stream of events into a row of bits: the row has the law of the noise
    model with independent faults of probability `(1 - exp (-2 rate c)) / 2`. -/
    theorem events_noise (rate : ι → ℝ≥0) (flips : ι → β → Bool) :
        (events rate).map (fun l b => xorList (fun c => flips c b) l) = noise (fun c => flipLaw (rate c)) flips := by …

Before the last colon stand the given objects and the conditions: here a rate for every column `c`, and `flips c b`, which says
whether column `c` flips bit `b`. After it stands the claim, here that two probability distributions are equal. After `:=` comes the
proof, which Lean has checked and nobody else needs to read. To judge a theorem, read its statement and the definitions in it.

| Symbol | Meaning |
|---|---|
| `PMF α` | a probability distribution on `α`; `P y` is the probability of `y`, `P.map f` the distribution of `f y` |
| `P.toOuterMeasure A` | the probability of the event `A` |
| `events rate` | N events, N from a Poisson distribution whose mean is the sum of the rates, each event with probability rate/sum |
| `noise p flips` | independent faults with the laws `p`, XORed: `flips c` are the outputs that fault `c` flips |
| `indep p`, `conv P Q` | independent components; the XOR of two independent bit strings |
| `tv P Q` | total variation distance: the largest difference of the probabilities of any event |
| `Fin n`, `ℝ≥0` | the numbers 0, …, n − 1; the real numbers ≥ 0 |
| `x ^^ y`, `xorAll`, `xorList` | XOR of two bits, of a family, over a list |
| `∃ t, f.exec ty s = some t` | the C function, called in the state `s`, does nothing undefined and ends in the state `t` |

A good order for the C code is `MiniC` (the language), `Kernel` (the functions), `Model` (what they compute), `Spec` (the
theorems); for circuits `Circuit`, `Frame`, `CircuitQuantum`, `Certificate`, `FrameSampler`; for probabilities the table in
`prob/ScalerProb.lean`, and at last `Engine`.
