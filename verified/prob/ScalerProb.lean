import ScalerProb.Audit

/-!
# The probability theorems behind the sampling engine

| File | Content |
|---|---|
| `Indep` | independent families |
| `Law` | independent draws, total variation distance |
| `Alias` | T4: exact outcome counts of the alias tables |
| `Poisson` | a Poisson stream of events splits into independent streams |
| `Xor`, `Channel` | characters; the rate formula for noise channels; coins |
| `Shots` | T3: a Poisson stream of events flips bits like independent faults, shot by shot |
| `Groups` | exclusive groups; the law of a fault table |
| `Circuit` | quantum mechanics of a noisy circuit, and why its fault table has the same law |
| `Estimators` | T6, T7: stratified and importance sampling, rounded tables, the ladder |
| `Sweep` | T7: a whole sweep of `rare/ladder.py` is unbiased; the condition for the lengths between two steps |
| `Words` | computations that read random words |
| `Runs` | how small errors add up over many chunks |
| `Tables` | the laws of the sampler's alias tables |
| `Scatter` | the law of one block of columns, `Model.scatter` |
| `Stages` | the other stages of `Sampler::chunk`: columns in groups, coins and constant flips |
| `Chunk` | the law of a chunk and of a run, and what the constructor of `Sampler` must do |
| `Code` | the printed C functions, in the order in which `Sampler::chunk` calls them |
| `Window` | the same for long shots, which `Sampler::chunk` fills through a sliding window |
| `EventSampler` | shots with prescribed numbers of events: their law, and the code |
| `Engine` | **the main theorems**: from quantum mechanics to the printed code |
| `Example` | the structures in these files can be filled in, and the main theorem applies to a small circuit |
| `Families` | the codes of `scalerqec.codes`: checks of lifted products commute for every finite group; the condition for a schedule |
| `Elimination` | exact logical error rates after post-selection |
| `Audit` | the axioms of every main theorem |

`pattern.py` compares the output of the compiled samplers, bit for bit, with the functions that the theorems about the code are about.
For this it has a copy of them in Python. `evaluate.py` does the same for small tables, with Lean itself (`Evaluate.lean`).
`epsilon.py` computes the error in the main theorem for the tables of a circuit.
-/
