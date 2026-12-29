# The fields of the JSON answers

Every command prints JSON with `--json`, and the MCP tools return the same objects. `format` names the kind of answer and ends with a number, which changes when a field gets
another meaning. New fields can come at any time, so ignore what you do not know. Paths are absolute. Rates are per shot if nothing else is said, and `null` means "not known"
or "does not apply".

Exit codes: **0** done. **1** the answer is no: `check` found a problem, or the measured interval is not below the number after `ler --below`. **2** the input is wrong. **3** too little time for a result.
In the cases 2 and 3 there is no answer on the standard output (except for a `threshold` that was stopped, which prints the points so far), but one sentence on the error output that says what to do, or with `--json`
`{"error": "...", "too_little_time": false}`. The MCP tools give the sentence as an error of the tool.

## `scalerqec ler`: "scalerqec ler 1"

| Field | Meaning |
|---|---|
| `ler`, `low`, `high` | the measured logical error rate and its 95 % interval. No proof, and no bounds |
| `rel_err` | the relative standard error |
| `trust` | "good", "rough" (`rel_err` above 0.3), "upper limit only" (no failure was seen: the rate is probably below `high`), or "check failed" |
| `event` | what `ler` is the probability of, as a formula and in words. Tell it together with the number |
| `per_round`, `per_round_per_observable` | the same for one round, and for one round and one observable. Only if the source is a code |
| `kept` | with post-selection: the part of the shots that is kept |
| `method`, `reason` | how it was found, and why in this way |
| `checks` | comparisons with other methods: `passed`, and `text` |
| `warnings` | sentences about this circuit |
| `experiment` | `source`, `rounds`, `common_readout`, `qubits` (all that have a gate, a reset or a measurement; some may be free while others are in use: `diagnose` also gives `qubits_at_once`), `detectors`, `observables`, `noise`, `decoder`, `decoder_reason`, `postselect` |
| `program` | for a circuit with `IF` and `WHILE`: `counts`, the means of what it counts, and `ends`: which part of the shots ended by `fail`, with a `wrong` observable, by `discard`, or at the `limit` of a loop. `detectors` and `observables` are null, because they depend on the path |
| `scales` | with `--scales`: `scale`, `ler`, `low`, `high` for each of them |
| `below` | with `--below`: `limit`, and `holds`: true if the measured interval is below it, false if it is above, or null if it is not decided |
| `seconds`, `seed` | the time that it took, and the start of the random numbers |

## `scalerqec diagnose`: "scalerqec diagnosis summary 1"

`ler`, `low`, `high`, `method`, `kept`, `checks`, `warnings`, `trust`, `event`, `experiment` and `seed` are as above, but `checks` are only texts; `experiment` also has `faults_per_shot`, how many faults a shot has on average, and for a circuit with `IF` and `WHILE` `decoding` (what was decoded) and
`paths` (how many different ones were seen among ordinary shots and among failing ones).

| Field | Meaning |
|---|---|
| `findings` | the summary in sentences |
| `power` | `value`, `error`: how fast the logical error rate grows with all noise |
| `budget` | for every kind of noise: `name`, `rate` (faults per shot), `power`, `error` (of the power), `share` (of the whole power), `in_cores` (part of the faults that are needed for the failures), `factor_if_halved` and `factor_if_doubled` (of the logical error rate) |
| `sizes` | how many faults a failure needs: size and part of the failures. None of these faults can be spared, but another set in the same shot can be smaller |
| `patterns` | kinds of failures: `share`, `size`, `kinds` (how many faults of each kind), `observables` (which are wrong in some of them), `distinct` (how many different ones were seen), `examples` with `share`, `faults` in words, their `lines` in the circuit, the `detectors` that fire, and the `observables` that are wrong |
| `steps`, `qubits`, `blocks` | the first rows of these sections: `name` or `id`, and the numbers as in `budget`. Qubits also have a place `x`, `y` and a `role` |
| `observables` | with several of them: in which part of the failures each is wrong |
| `selection` | with post-selection: d ln(kept) / d ln(rate) for every kind of noise |
| `lines`, `decisions`, `ways` | for a circuit with `IF` and `WHILE`, the first rows of these sections; `ends` and `mistakes` are complete |
| `sample` | `failures` (failing shots), `effective` (so many independent ones they are worth; below 100 all numbers here are rough), `method`, `cores` (how many were taken apart), `seconds` |
| `sections` | all sections of the file with their numbers of rows |
| `report`, `page` | the files that were written |

## `scalerqec report`

"scalerqec report 1": `section`, `about`, `total` (rows in this section), `first`, `rows`, `report`. Without `--section` it is the summary again. The rows of the sections
`budget`, `steps`, `qubits`, `blocks`, `patterns` are as above, `rounds` like `steps`, `couplers` like `blocks` (pairs of `qubits` with noise that hits both together, such as "3-7"), and

| Section | Fields of a row |
|---|---|
| `checks` | `id`, `role`, `x`, `y` of an ancilla; `order`: its data qubits in the order of the gates; `at`: their places; `power`, `error`, `share` |
| `cells` | `qubit`, `round`, `in_cores` |
| `detectors` | `id`, `coordinates`, `qubits`, `round`, `rate` (how often it fires), `in_failures` (how often in failing shots) |
| `observables` | `observable`, `wrong` |
| `sizes`, `selection`, `ends`, `mistakes` | `name`, `value` |
| `lines` | `name` (the number of the line), and the numbers as in `budget` |
| `decisions` | `name`, `text`, and pairs [all shots, failing shots]: `asked`, `yes` (how often in a shot), `some` (part of the shots with a yes), `turns` (parts of the shots that said yes 0, 1, 2, ... times); `ler` after a yes, or null if too few shots had one |
| `ways` | `answers`: a list of [line, 0 or 1]; `share` in all and in failing shots; `ler` |
| `smallest` | the faults of the smallest logical error that no detector notices: `text`, `kind`, `pauli`, `qubits`, `round`, `tick`, `line` of the circuit |

"scalerqec what if 1": `what_if` (the factors for the noise), `ler` with its 95 % interval `low`, `high` and its `rel_err`, `factor` (against now) with its own error `factor_rel_err`, `kept`, `reliable`, `report`. For a comparison, `designs` has these fields
for every variant with its `name`.

"scalerqec comparison summary 1", for the file of a comparison: `findings`, `changes`, `kinds` (of noise), `designs` with `name`, `ler`, `low`, `high`, `power` and `shares` (of the kinds
of noise), and `report`. With `--design NAME` everything above holds for this variant.

The files themselves are described in docs/diagnosis_reference.md of the repository. They are large, because they contain the sample: read them with `report`.

## `scalerqec compare`: "scalerqec compare 1"

| Field | Meaning |
|---|---|
| `verdict` | the answer in a sentence |
| `best`, `significant` | the name of the best variant and true, or null and false if the measurements do not tell |
| `candidates` | the variants that can still be the best, the one with the lowest estimate first |
| `per` | which rates were compared: "shot", "round" or "observable" (per round and observable) |
| `variants` | `name`, `compared` (the rate that was compared), and the fields of `ler`; `checks_passed` instead of `checks` |
| `pairs` | `better`, `worse` (by the estimate), `factor` between them with the interval `low`, `high` for all pairs together, `p_value`, `significant` |
| `notes` | what makes the comparison unfair or doubtful |
| `seed` | the start of the random numbers |
| `reasons` | with `--why`: what the diagnoses say about the difference, in sentences |
| `changes` | with `--why`: with `factor` times as much of this `noise` ("noise" is all of it), `best` becomes the best variant |
| `budgets` | with `--why`: `name`, `power`, and the `shares` of the kinds of noise |
| `report`, `page` | the files that were written |

## `scalerqec sweep` and `scalerqec threshold`: "scalerqec curves 1"

| Field | Meaning |
|---|---|
| `unit` | "round" or "shot": what the rates are for |
| `event` | as above, for all points |
| `findings` | the summary in sentences |
| `warnings` | the last of them: the decoder had no answer for some shots, or it is not proved. Always pass them on |
| `points` | `size`, `p`, `ler`, `low`, `high`, `method`, `shots`, `failures` (null if the method does not count them), `kept`, `doubts` (for how many shots the decoder had no answer or broke a promise; usually empty) |
| `target` | `sweep --target`: the logical error rate that was asked for |
| `trends` | for every `p`: the `factor` by which the rate falls if the size grows by 2, and its `error`; `start`, `slope` and their covariance `spread` of the line ln(LER) = start + slope * size; the `sizes` in it; `scatter`, the factor in `spread` for points that are no line; `without_smallest`, the same line without the smallest size |
| `needed` | `sweep --target`: for every `p` the `size` that reaches the target; `exact` and `error`, where the line meets the target; `extrapolated`; or the `reason` why no size can be named |
| `threshold` | null for `sweep`. Else `p` with its standard `error`; `nu`, the exponent of the scaling law, and its `curve`; `chi2` and `freedom`, how well the law fits; `without_smallest`, the threshold without the smallest size; or the `reason` why there is none |
| `version` | that of ScaLERQEC |
| `finished` | `threshold`: false if the time was over |
| `file`, `page`, `seed` | the file with the points, with which the same command goes on, and the page |

## `scalerqec check`: "scalerqec check 1"

| Field | Meaning |
|---|---|
| `ok`, `problems` | false if there are problems, which are sentences |
| `notes` | what you should know, but may be intended |
| `circuit` | as `experiment` above, with `measurements`, `time_steps` and `operations` (how many of each) |
| `noise` | `faults_per_shot`, and `kinds`: the same for each kind. Without the faults that this decoder never looks at, such as Z errors if a matching decoder predicts logical Z |
| `decoder` | `name`, `reason`, `warnings` |
| `distance` | `circuit`: the smallest number of faults that make a logical error, as [at least, at most]: a search has excluded fewer, and has found so many; `code`: the same for the errors of data qubits alone |
| `smallest_error` | such a set of faults, in words. Only if it can be found by matching |
| `hooks` | only if there are any: the faults of `smallest_error` on an `ancilla` that the gates after them take to several data qubits (`spreads_to`), and the `order` in which this ancilla meets its data qubits |
| `missing_detectors` | only if there are any: `DETECTOR` lines for the end of the circuit. These sums of outcomes are certain without noise, faults can flip them, and no detector compares them. They are a problem if fewer faults make a logical error without them, else a note |
| `code`, `same_as` | with `--code`: `right` and `reason`. With `--same-as`: `same` and `reason` |

## `scalerqec proved`

"scalerqec proved 1": `entries`, each with `kind`, `name`, `about`, `covers` (for which sizes and circuits it holds), `use` (the Python that gives it) and `status`, and `unknown`: the words that
no entry has. With `--name`: `entry`, which has the statement in `says`, too.

## `scalerqec circuit` and `scalerqec codes`

"scalerqec circuit 1": `source`, `rounds`, `common_readout`, `qubits`, `detectors`, `observables`, `file`, and `circuit`, its text if it is not longer than 6000 characters.

"scalerqec codes 1": `codes`, `circuits`, `program`, `noise` with `call` and `about` each, and `decoders`. "scalerqec code 1": `code`, `n`, `k`, `distance` as [at least, at
most], `x_checks`, `z_checks`, `largest_check` (qubits in it), `steps_with_gates`, and with `--matrices` `hx`, `hz` and `schedule`.

## Only from the MCP tools

`{"status": "running", "run": "3", "elapsed": 45, "next": "..."}` is the answer if a run takes longer than a call may take. `wait_for` with this number gives the result.
